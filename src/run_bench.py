import argparse
import csv
import os
import statistics as stats
import time
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spec_decode import (
    DEFAULT_LOCAL_CACHE_DIR,
    MODEL_PRESETS,
    RuntimeConfig,
    SamplingConfig,
    _resolve_cache_dir,
    _resolve_local_snapshot_path,
    _resolve_model_names,
    speculative_generate,
    two_level_speculative_generate,
)


PROMPT_PRESETS: Dict[str, List[Tuple[str, str]]] = {
    "default": [
        ("explain_sd", "Explain speculative decoding in simple terms:"),
    ],
    "thesis_small": [
        ("explain_sd", "Explain speculative decoding in simple terms:"),
        ("kv_cache", "What is KV cache and why does it matter for autoregressive decoding?"),
        ("sampling", "Compare greedy decoding, top-k sampling, and top-p sampling in one paragraph."),
        ("summary", "Write a short summary of why autoregressive generation is slow."),
    ],
}


def load_prompts(args) -> List[Tuple[str, str]]:
    if args.prompt_file:
        prompts = []
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                if "\t" in line:
                    prompt_id, prompt = line.split("\t", 1)
                else:
                    prompt_id = f"prompt_{idx+1}"
                    prompt = line
                prompts.append((prompt_id.strip(), prompt))
        return prompts

    if args.prompt_preset in PROMPT_PRESETS:
        return PROMPT_PRESETS[args.prompt_preset]

    return [("prompt_1", args.prompt)]


def build_runtime(args) -> RuntimeConfig:
    cache_dir = _resolve_cache_dir(args.cache_dir or None)

    return RuntimeConfig(
        local_files_only=args.local_files_only or cache_dir == DEFAULT_LOCAL_CACHE_DIR,
        cache_dir=cache_dir,
        adaptive_k=args.adaptive_k,
        adaptive_min_k=args.adaptive_min_k,
        adaptive_max_k=args.adaptive_max_k,
        adaptive_up_threshold=args.adaptive_up_threshold,
        adaptive_down_threshold=args.adaptive_down_threshold,
    )


def model_load_kwargs(runtime: RuntimeConfig) -> dict:
    kwargs = {}
    if runtime.cache_dir:
        kwargs["cache_dir"] = runtime.cache_dir
    if runtime.local_files_only:
        kwargs["local_files_only"] = True
    return kwargs


def resolve_tokenizer_source(model_name: str, runtime: RuntimeConfig) -> str:
    if runtime.local_files_only:
        return _resolve_local_snapshot_path(model_name, runtime.cache_dir) or model_name
    return model_name


def baseline_generate(
    model_name: str,
    prompt: str,
    max_new_tokens: int,
    device: str,
    sampling: SamplingConfig,
    runtime: RuntimeConfig,
    seed: int,
):
    common_kwargs = model_load_kwargs(runtime)
    model_source = resolve_tokenizer_source(model_name, runtime)
    tok = AutoTokenizer.from_pretrained(model_source, **common_kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_source, **common_kwargs).to(device).eval()
    inputs = tok(prompt, return_tensors="pt").to(device)

    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tok.eos_token_id,
    }
    if sampling.is_greedy:
        generate_kwargs["do_sample"] = False
    else:
        generate_kwargs["do_sample"] = True
        generate_kwargs["temperature"] = sampling.temperature
        if sampling.top_k and sampling.top_k > 0:
            generate_kwargs["top_k"] = sampling.top_k
        if sampling.top_p < 1.0:
            generate_kwargs["top_p"] = sampling.top_p

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        out = model.generate(**inputs, **generate_kwargs)
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()

    new_tokens = out.shape[1] - inputs["input_ids"].shape[1]
    elapsed = t1 - t0
    text = tok.decode(out[0], skip_special_tokens=True)
    return {
        "elapsed": elapsed,
        "new_tokens": int(new_tokens),
        "tokens_per_s": float(new_tokens / elapsed) if elapsed > 0 else 0.0,
        "text": text,
    }


def compare_outputs(reference_text: str, candidate_text: str, tokenizer) -> dict:
    ref_ids = tokenizer(reference_text, add_special_tokens=False)["input_ids"]
    cand_ids = tokenizer(candidate_text, add_special_tokens=False)["input_ids"]

    prefix_len = 0
    for ref_token, cand_token in zip(ref_ids, cand_ids):
        if ref_token != cand_token:
            break
        prefix_len += 1

    ref_set = set(ref_ids)
    cand_set = set(cand_ids)
    union = ref_set | cand_set
    jaccard = (len(ref_set & cand_set) / len(union)) if union else 1.0

    max_len = max(len(ref_ids), 1)
    return {
        "output_exact_match": 1 if reference_text == candidate_text else 0,
        "output_prefix_match_len": prefix_len,
        "output_prefix_match_ratio": prefix_len / max_len,
        "output_token_jaccard": jaccard,
    }


def write_csv(path: str, rows: list, fieldnames: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize(group_rows: list, keys_numeric: list):
    out = {"n": len(group_rows)}
    for key in keys_numeric:
        vals = []
        for row in group_rows:
            value = row.get(key, None)
            if value in (None, ""):
                continue
            try:
                vals.append(float(value))
            except ValueError:
                continue

        if not vals:
            out[f"{key}_mean"] = ""
            out[f"{key}_std"] = ""
        elif len(vals) == 1:
            out[f"{key}_mean"] = vals[0]
            out[f"{key}_std"] = 0.0
        else:
            out[f"{key}_mean"] = stats.mean(vals)
            out[f"{key}_std"] = stats.pstdev(vals)
    return out


def row_from_report(
    run_id: int,
    mode: str,
    draft: str,
    target: str,
    k,
    sampling: SamplingConfig,
    report: dict,
    runtime: RuntimeConfig,
    prompt_id: str,
    prompt: str,
    draft2: str = "",
    k2: str = "",
    compare_metrics: dict | None = None,
):
    compare_metrics = compare_metrics or {}
    return {
        "run_id": run_id,
        "prompt_id": prompt_id,
        "prompt_chars": len(prompt),
        "mode": mode,
        "draft": draft,
        "draft2": draft2,
        "target": target,
        "k": k,
        "k2": k2,
        "strategy": "greedy" if sampling.is_greedy else "sample",
        "temperature": sampling.temperature,
        "top_k": sampling.top_k,
        "top_p": sampling.top_p,
        "local_files_only": int(runtime.local_files_only),
        "adaptive_k": int(runtime.adaptive_k),
        "new_tokens": report.get("new_tokens", ""),
        "elapsed": report.get("elapsed", ""),
        "tokens_per_s": report.get("tokens_per_s", ""),
        "proposed_tokens": report.get("proposed_tokens", ""),
        "accepted_tokens": report.get("accepted_tokens", ""),
        "rejected_tokens": report.get("rejected_tokens", ""),
        "accept_rate": report.get("accept_rate", ""),
        "avg_accept_per_verify": report.get("avg_accept_per_verify", ""),
        "sample_match_rate": report.get("sample_match_rate", ""),
        "distribution_tv_mean": report.get("distribution_tv_mean", ""),
        "distribution_js_mean": report.get("distribution_js_mean", ""),
        "distribution_kl_mean": report.get("distribution_kl_mean", ""),
        "blocks_verified": report.get("blocks_verified", ""),
        "target_calls_total": report.get("target_calls_total", ""),
        "draft_calls_total": report.get("draft_calls_total", ""),
        "draft_time": report.get("draft_time", ""),
        "verify_time": report.get("verify_time", ""),
        "accept_time": report.get("accept_time", ""),
        "rebuild_time": report.get("rebuild_time", ""),
        "k_effective_mean": report.get("k_effective_mean", ""),
        "k_last": report.get("k_last", ""),
        "output_exact_match": compare_metrics.get("output_exact_match", ""),
        "output_prefix_match_len": compare_metrics.get("output_prefix_match_len", ""),
        "output_prefix_match_ratio": compare_metrics.get("output_prefix_match_ratio", ""),
        "output_token_jaccard": compare_metrics.get("output_token_jaccard", ""),
        "level1_proposed_tokens": report.get("level1_proposed_tokens", ""),
        "level1_accepted_tokens": report.get("level1_accepted_tokens", ""),
        "level1_blocks_verified": report.get("level1_blocks_verified", ""),
        "level1_draft_time": report.get("level1_draft_time", ""),
        "level1_verify_time": report.get("level1_verify_time", ""),
        "level1_rebuild_time": report.get("level1_rebuild_time", ""),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Explain speculative decoding in simple terms:")
    parser.add_argument("--prompt_preset", default="default")
    parser.add_argument("--prompt_file", default="")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--model_preset", choices=sorted(MODEL_PRESETS.keys()), default="smollm2")
    parser.add_argument("--baseline_target", default="")
    parser.add_argument("--draft", default="")
    parser.add_argument("--draft2", default="")
    parser.add_argument("--target", default="")
    parser.add_argument("--ks", default="4,8,16")
    parser.add_argument("--k2s", default="2,4")
    parser.add_argument("--strategy", choices=["greedy", "sample"], default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--cache_dir", default="")
    parser.add_argument("--adaptive_k", action="store_true")
    parser.add_argument("--adaptive_min_k", type=int, default=1)
    parser.add_argument("--adaptive_max_k", type=int, default=16)
    parser.add_argument("--adaptive_up_threshold", type=float, default=0.8)
    parser.add_argument("--adaptive_down_threshold", type=float, default=0.4)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.draft, _, args.target = _resolve_model_names(
        preset=args.model_preset,
        draft=args.draft or None,
        draft2=args.draft2 if args.draft2 else None,
        target=args.target or None,
    )
    if not args.draft2:
        args.draft2 = ""
    if not args.baseline_target:
        args.baseline_target = args.target
    prompts = load_prompts(args)
    sampling = SamplingConfig(
        strategy=args.strategy,
        temperature=0.0 if args.strategy == "greedy" else args.temperature,
        top_k=args.top_k if args.strategy != "greedy" else 0,
        top_p=args.top_p if args.strategy != "greedy" else 1.0,
    )
    runtime = build_runtime(args)
    tokenizer = AutoTokenizer.from_pretrained(resolve_tokenizer_source(args.target, runtime), **model_load_kwargs(runtime))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"device={device} torch={torch.__version__} strategy={args.strategy} prompts={len(prompts)}")

    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    k2s = [int(x.strip()) for x in args.k2s.split(",") if x.strip()]

    raw_rows = []
    run_id = 0

    baseline_mode = "baseline_greedy" if sampling.is_greedy else "baseline_sample"
    baseline_outputs = {}

    print("\n== Running baseline ==")
    for prompt_idx, (prompt_id, prompt_text) in enumerate(prompts):
        for i in range(args.warmup + args.repeats):
            seed = args.seed + prompt_idx * 1000 + i
            report = baseline_generate(
                model_name=args.baseline_target,
                prompt=prompt_text,
                max_new_tokens=args.max_new_tokens,
                device=device,
                sampling=sampling,
                runtime=runtime,
                seed=seed,
            )
            baseline_outputs[(prompt_id, i)] = report["text"]
            if i < args.warmup:
                continue
            run_id += 1
            raw_rows.append(
                row_from_report(
                    run_id,
                    baseline_mode,
                    "",
                    args.baseline_target,
                    "",
                    sampling,
                    report,
                    runtime,
                    prompt_id=prompt_id,
                    prompt=prompt_text,
                )
            )
            print(
                f"[{baseline_mode}] prompt={prompt_id} rep={i - args.warmup + 1}/{args.repeats} "
                f"tps={report['tokens_per_s']:.2f} time={report['elapsed']:.3f}s"
            )

    print("\n== Running single-level speculative ==")
    spec_mode = "spec_greedy" if sampling.is_greedy else "spec_sample"
    for prompt_idx, (prompt_id, prompt_text) in enumerate(prompts):
        for k in ks:
            for i in range(args.warmup + args.repeats):
                seed = args.seed + prompt_idx * 1000 + i
                text, report = speculative_generate(
                    prompt=prompt_text,
                    draft_name=args.draft,
                    target_name=args.target,
                    max_new_tokens=args.max_new_tokens,
                    k=k,
                    device=device,
                    sampling=sampling,
                    runtime=runtime,
                    seed=seed,
                )
                if i < args.warmup:
                    continue
                compare_metrics = compare_outputs(baseline_outputs[(prompt_id, i)], text, tokenizer)
                run_id += 1
                raw_rows.append(
                    row_from_report(
                        run_id,
                        spec_mode,
                        args.draft,
                        args.target,
                        k,
                        sampling,
                        report,
                        runtime,
                        prompt_id=prompt_id,
                        prompt=prompt_text,
                        compare_metrics=compare_metrics,
                    )
                )
                print(
                    f"[{spec_mode} prompt={prompt_id} k={k}] rep={i - args.warmup + 1}/{args.repeats} "
                    f"tps={report['tokens_per_s']:.2f} acc={report['accept_rate']*100:.2f}%"
                )

    if args.draft2:
        print("\n== Running two-level speculative ==")
        for prompt_idx, (prompt_id, prompt_text) in enumerate(prompts):
            for k in ks:
                for k2 in k2s:
                    for i in range(args.warmup + args.repeats):
                        seed = args.seed + prompt_idx * 1000 + i
                        text, report = two_level_speculative_generate(
                            prompt=prompt_text,
                            draft2_name=args.draft2,
                            draft1_name=args.draft,
                            target_name=args.target,
                            max_new_tokens=args.max_new_tokens,
                            k1=k,
                            k2=k2,
                            device=device,
                            sampling=sampling,
                            runtime=runtime,
                            seed=seed,
                        )
                        if i < args.warmup:
                            continue
                        compare_metrics = compare_outputs(baseline_outputs[(prompt_id, i)], text, tokenizer)
                        run_id += 1
                        raw_rows.append(
                            row_from_report(
                                run_id,
                                "spec_two_level",
                                args.draft,
                                args.target,
                                k,
                                sampling,
                                report,
                                runtime,
                                prompt_id=prompt_id,
                                prompt=prompt_text,
                                draft2=args.draft2,
                                k2=k2,
                                compare_metrics=compare_metrics,
                            )
                        )
                        print(
                            f"[spec_two_level prompt={prompt_id} k1={k} k2={k2}] "
                            f"rep={i - args.warmup + 1}/{args.repeats} "
                            f"tps={report['tokens_per_s']:.2f} acc={report['accept_rate']*100:.2f}%"
                        )

    raw_path = os.path.join(args.out_dir, "spec_bench_raw.csv")
    raw_fields = list(raw_rows[0].keys()) if raw_rows else []
    write_csv(raw_path, raw_rows, raw_fields)

    numeric_keys = [
        "prompt_chars",
        "new_tokens",
        "elapsed",
        "tokens_per_s",
        "proposed_tokens",
        "accepted_tokens",
        "rejected_tokens",
        "accept_rate",
        "avg_accept_per_verify",
        "sample_match_rate",
        "distribution_tv_mean",
        "distribution_js_mean",
        "distribution_kl_mean",
        "blocks_verified",
        "target_calls_total",
        "draft_calls_total",
        "draft_time",
        "verify_time",
        "accept_time",
        "rebuild_time",
        "k_effective_mean",
        "k_last",
        "output_exact_match",
        "output_prefix_match_len",
        "output_prefix_match_ratio",
        "output_token_jaccard",
        "level1_proposed_tokens",
        "level1_accepted_tokens",
        "level1_blocks_verified",
        "level1_draft_time",
        "level1_verify_time",
        "level1_rebuild_time",
    ]

    groups = {}
    overall_groups = {}
    for row in raw_rows:
        key = (
            row["prompt_id"],
            row["mode"],
            row["draft"],
            row["draft2"],
            row["target"],
            str(row["k"]),
            str(row["k2"]),
            row["strategy"],
            str(row["temperature"]),
            str(row["top_k"]),
            str(row["top_p"]),
        )
        groups.setdefault(key, []).append(row)

        overall_key = key[1:]
        overall_groups.setdefault(overall_key, []).append(row)

    summary_rows = []
    for key, rows in groups.items():
        prompt_id, mode, draft, draft2, target, k, k2, strategy, temperature, top_k, top_p = key
        summary_rows.append(
            {
                "prompt_id": prompt_id,
                "mode": mode,
                "draft": draft,
                "draft2": draft2,
                "target": target,
                "k": k,
                "k2": k2,
                "strategy": strategy,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "local_files_only": rows[0]["local_files_only"],
                "adaptive_k": rows[0]["adaptive_k"],
                **summarize(rows, numeric_keys),
            }
        )

    for key, rows in overall_groups.items():
        mode, draft, draft2, target, k, k2, strategy, temperature, top_k, top_p = key
        summary_rows.append(
            {
                "prompt_id": "ALL",
                "mode": mode,
                "draft": draft,
                "draft2": draft2,
                "target": target,
                "k": k,
                "k2": k2,
                "strategy": strategy,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "local_files_only": rows[0]["local_files_only"],
                "adaptive_k": rows[0]["adaptive_k"],
                **summarize(rows, numeric_keys),
            }
        )

    summary_path = os.path.join(args.out_dir, "spec_bench_summary.csv")
    summary_fields = list(summary_rows[0].keys()) if summary_rows else []
    write_csv(summary_path, summary_rows, summary_fields)

    print("\n== Done ==")
    print(f"Raw CSV:     {raw_path}")
    print(f"Summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
