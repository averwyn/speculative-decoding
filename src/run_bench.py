import argparse
import csv
import os
import time
import statistics as stats
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from spec_decode import speculative_greedy_generate


@torch.inference_mode()
def baseline_generate(model_name: str, prompt: str, max_new_tokens: int, device: str):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
    inputs = tok(prompt, return_tensors="pt").to(device)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()

    new_tokens = out.shape[1] - inputs["input_ids"].shape[1]
    elapsed = t1 - t0
    tps = (new_tokens / elapsed) if elapsed > 0 else 0.0
    return {"elapsed": elapsed, "new_tokens": int(new_tokens), "tokens_per_s": float(tps)}


def write_csv(path: str, rows: list, fieldnames: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(group_rows: list, keys_numeric: list):
    out = {"n": len(group_rows)}
    for k in keys_numeric:
        vals = []
        for r in group_rows:
            v = r.get(k, None)
            if v is None or v == "":
                continue
            try:
                vals.append(float(v))
            except ValueError:
                continue

        if len(vals) == 0:
            out[k + "_mean"] = ""
            out[k + "_std"] = ""
        elif len(vals) == 1:
            out[k + "_mean"] = vals[0]
            out[k + "_std"] = 0.0
        else:
            out[k + "_mean"] = stats.mean(vals)
            out[k + "_std"] = stats.pstdev(vals)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Explain speculative decoding in simple terms:")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--baseline_target", default="gpt2-medium")
    parser.add_argument("--draft", default="distilgpt2")
    parser.add_argument("--target", default="gpt2-medium")
    parser.add_argument("--ks", default="4,8,16")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  torch={torch.__version__}")

    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]

    raw_rows = []
    run_id = 0

    print("\n== Running baseline ==")
    for _ in range(args.warmup):
        _ = baseline_generate(args.baseline_target, args.prompt, args.max_new_tokens, device)

    for i in range(args.repeats):
        run_id += 1
        r = baseline_generate(args.baseline_target, args.prompt, args.max_new_tokens, device)
        raw_rows.append({
            "run_id": run_id,
            "mode": "baseline_generate",
            "draft": "",
            "target": args.baseline_target,
            "k": "",
            "new_tokens": r["new_tokens"],
            "elapsed": r["elapsed"],
            "tokens_per_s": r["tokens_per_s"],
            "proposed_tokens": "",
            "accepted_tokens": "",
            "accept_rate": "",
            "avg_accept_per_verify": "",
            "blocks_verified": "",
            "target_calls_total": "",
            "draft_calls_total": "",
        })
        print(f"[baseline] rep={i+1}/{args.repeats}  tps={r['tokens_per_s']:.2f}  time={r['elapsed']:.3f}s")

    print("\n== Running speculative ==")
    for k in ks:
        for _ in range(args.warmup):
            _t, _rep = speculative_greedy_generate(
                prompt=args.prompt,
                draft_name=args.draft,
                target_name=args.target,
                max_new_tokens=args.max_new_tokens,
                k=k,
                device=device,
            )

        for i in range(args.repeats):
            run_id += 1
            _t, rep = speculative_greedy_generate(
                prompt=args.prompt,
                draft_name=args.draft,
                target_name=args.target,
                max_new_tokens=args.max_new_tokens,
                k=k,
                device=device,
            )
            target_total = rep.get("target_prefill", 0) + rep.get("target_verify", 0) + rep.get("target_step", 0)
            draft_total = rep.get("draft_prefill", 0) + rep.get("draft_step", 0)

            raw_rows.append({
                "run_id": run_id,
                "mode": "spec_greedy",
                "draft": args.draft,
                "target": args.target,
                "k": k,
                "new_tokens": rep["new_tokens"],
                "elapsed": rep["elapsed"],
                "tokens_per_s": rep["tokens_per_s"],
                "proposed_tokens": rep.get("proposed_tokens", ""),
                "accepted_tokens": rep.get("accepted_tokens", ""),
                "accept_rate": rep.get("accept_rate", ""),
                "avg_accept_per_verify": rep.get("avg_accept_per_verify", ""),
                "blocks_verified": rep.get("blocks_verified", ""),
                "target_calls_total": target_total,
                "draft_calls_total": draft_total,
            })
            ar = rep.get("accept_rate", 0.0) * 100.0
            print(f"[spec k={k}] rep={i+1}/{args.repeats}  tps={rep['tokens_per_s']:.2f}  acc={ar:.2f}%  time={rep['elapsed']:.3f}s")

    raw_path = os.path.join(args.out_dir, "spec_bench_raw.csv")
    raw_fields = [
        "run_id", "mode", "draft", "target", "k",
        "new_tokens", "elapsed", "tokens_per_s",
        "proposed_tokens", "accepted_tokens", "accept_rate",
        "avg_accept_per_verify", "blocks_verified",
        "target_calls_total", "draft_calls_total",
    ]
    write_csv(raw_path, raw_rows, raw_fields)

    numeric_keys = ["tokens_per_s", "elapsed", "accept_rate", "avg_accept_per_verify", "target_calls_total", "draft_calls_total"]
    groups = {}
    for r in raw_rows:
        key = (r["mode"], r["draft"], r["target"], str(r["k"]))
        groups.setdefault(key, []).append(r)

    summary_rows = []
    for (mode, draft, target, k), rows in groups.items():
        s = summarize(rows, numeric_keys)
        summary_rows.append({"mode": mode, "draft": draft, "target": target, "k": k, **s})

    summary_path = os.path.join(args.out_dir, "spec_bench_summary.csv")
    summary_fields = ["mode", "draft", "target", "k", "n"] + \
        [f"{k}_mean" for k in numeric_keys] + [f"{k}_std" for k in numeric_keys]
    write_csv(summary_path, summary_rows, summary_fields)

    print("\n== Done ==")
    print(f"Raw CSV:     {raw_path}")
    print(f"Summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
