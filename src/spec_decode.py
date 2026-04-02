import argparse
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers.cache_utils import DynamicCache

    _HAS_DYNAMIC_CACHE = True
except Exception:
    DynamicCache = None
    _HAS_DYNAMIC_CACHE = False


MODEL_PRESETS = {
    "gpt2": {
        "draft": "distilgpt2",
        "draft2": "gpt2",
        "target": "gpt2-medium",
    },
    "smollm2": {
        "draft": "HuggingFaceTB/SmolLM2-135M",
        "draft2": "HuggingFaceTB/SmolLM2-360M",
        "target": "HuggingFaceTB/SmolLM2-1.7B",
    },
}

DEFAULT_LOCAL_CACHE_DIR = r"D:\hf_cache"


def _resolve_model_names(
    preset: str,
    draft: Optional[str] = None,
    draft2: Optional[str] = None,
    target: Optional[str] = None,
) -> Tuple[str, str, str]:
    defaults = MODEL_PRESETS.get(preset, MODEL_PRESETS["gpt2"])
    return (
        draft or defaults["draft"],
        draft2 if draft2 is not None else defaults["draft2"],
        target or defaults["target"],
    )


def _resolve_cache_dir(requested_cache_dir: Optional[str] = None) -> Optional[str]:
    if requested_cache_dir:
        return requested_cache_dir

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        hub_dir = os.path.join(hf_home, "hub")
        return hub_dir if os.path.isdir(hub_dir) else hf_home

    if os.path.isdir(DEFAULT_LOCAL_CACHE_DIR):
        return DEFAULT_LOCAL_CACHE_DIR

    return None


def _repo_id_to_cache_dir_name(repo_id: str) -> str:
    return f"models--{repo_id.replace('/', '--')}"


def _resolve_local_snapshot_path(name: str, cache_dir: Optional[str]) -> Optional[str]:
    if not cache_dir or os.path.isdir(name):
        return name if os.path.isdir(name) else None

    candidates = [cache_dir, os.path.join(cache_dir, "hub")]
    cache_leaf = _repo_id_to_cache_dir_name(name)
    for base_dir in candidates:
        model_cache_dir = os.path.join(base_dir, cache_leaf)
        snapshots_dir = os.path.join(model_cache_dir, "snapshots")
        if not os.path.isdir(snapshots_dir):
            continue
        snapshot_names = sorted(
            entry.name for entry in os.scandir(snapshots_dir) if entry.is_dir()
        )
        for snapshot_name in reversed(snapshot_names):
            snapshot_dir = os.path.join(snapshots_dir, snapshot_name)
            if os.path.isfile(os.path.join(snapshot_dir, "model.safetensors")) or os.path.isfile(
                os.path.join(snapshot_dir, "pytorch_model.bin")
            ):
                return snapshot_dir
            if os.path.isfile(os.path.join(snapshot_dir, "model.safetensors.index.json")):
                return snapshot_dir
            if os.path.isfile(os.path.join(snapshot_dir, "config.json")) and os.path.isfile(
                os.path.join(snapshot_dir, "tokenizer.json")
            ):
                return snapshot_dir
    return None


def _to_cache(past_key_values):
    if _HAS_DYNAMIC_CACHE and past_key_values is not None and not isinstance(past_key_values, DynamicCache):
        return DynamicCache.from_legacy_cache(past_key_values)
    return past_key_values


def _clone_cache_if_possible(cache):
    if cache is None:
        return None
    if hasattr(cache, "clone"):
        return cache.clone()
    if isinstance(cache, tuple):
        return tuple(_clone_cache_if_possible(x) for x in cache)
    if isinstance(cache, list):
        return [_clone_cache_if_possible(x) for x in cache]
    if torch.is_tensor(cache):
        return cache.clone()
    return cache


def _rebuild_cache(model, input_ids: torch.Tensor):
    out = model(input_ids=input_ids, use_cache=True)
    return _to_cache(out.past_key_values), out.logits


def _safe_ratio(num: float, den: float) -> float:
    if den <= 0.0:
        return 1.0 if num > 0.0 else 0.0
    return num / den


def _total_variation_distance(p: torch.Tensor, q: torch.Tensor) -> float:
    return float(0.5 * torch.abs(p - q).sum().item())


def _kl_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
    eps = 1e-12
    mask = p > eps
    if not torch.any(mask):
        return 0.0
    p_sel = p[mask]
    q_sel = q[mask].clamp_min(eps)
    return float((p_sel * (p_sel.log() - q_sel.log())).sum().item())


def _js_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
    m = 0.5 * (p + q)
    return 0.5 * _kl_divergence(p, m) + 0.5 * _kl_divergence(q, m)


@dataclass
class SamplingConfig:
    strategy: str = "greedy"
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0

    @property
    def is_greedy(self) -> bool:
        return self.strategy == "greedy" or self.temperature == 0.0


@dataclass
class RuntimeConfig:
    local_files_only: bool = False
    cache_dir: Optional[str] = None
    adaptive_k: bool = False
    adaptive_min_k: int = 1
    adaptive_max_k: int = 8
    adaptive_up_threshold: float = 0.8
    adaptive_down_threshold: float = 0.4


@dataclass
class ModelBundle:
    name: str
    tokenizer: object
    model: object
    device: str

    @classmethod
    def load(cls, name: str, tokenizer_name: Optional[str], device: str, runtime: Optional[RuntimeConfig] = None):
        runtime = runtime or RuntimeConfig()
        common_kwargs = {}
        if runtime.cache_dir:
            common_kwargs["cache_dir"] = runtime.cache_dir
        if runtime.local_files_only:
            common_kwargs["local_files_only"] = True

        tokenizer_source = tokenizer_name or name
        model_source = name
        if runtime.local_files_only:
            tokenizer_source = _resolve_local_snapshot_path(tokenizer_source, runtime.cache_dir) or tokenizer_source
            model_source = _resolve_local_snapshot_path(model_source, runtime.cache_dir) or model_source

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **common_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_source, **common_kwargs).to(device).eval()
        return cls(name=name, tokenizer=tokenizer, model=model, device=device)


def standardize_logits(logits: torch.Tensor, cfg: SamplingConfig) -> torch.Tensor:
    logits = logits.float()
    if cfg.temperature == 0.0 or cfg.strategy == "greedy":
        out = torch.full_like(logits, float("-inf"))
        out.scatter_(dim=-1, index=logits.argmax(dim=-1, keepdim=True), value=0.0)
        return torch.softmax(out, dim=-1)

    temperature = max(cfg.temperature, 1e-5)
    logits = logits / temperature

    if cfg.top_k and cfg.top_k > 0 and cfg.top_k < logits.shape[-1]:
        topk_vals, _ = torch.topk(logits, cfg.top_k, dim=-1)
        kth = topk_vals[..., -1, None]
        logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)

    if cfg.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > cfg.top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return probs


def sample_from_probs(probs: torch.Tensor, cfg: SamplingConfig) -> torch.Tensor:
    if cfg.is_greedy:
        return probs.argmax(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1)


def corrective_distribution(target_probs: torch.Tensor, draft_probs: torch.Tensor) -> torch.Tensor:
    corr = torch.clamp(target_probs - draft_probs, min=0.0)
    total = corr.sum(dim=-1, keepdim=True)
    zero_mask = total <= 1e-12
    if torch.any(zero_mask):
        corr = torch.where(zero_mask, target_probs, corr)
        total = corr.sum(dim=-1, keepdim=True)
    return corr / total.clamp_min(1e-12)


def _init_report_dict(levels: int = 1) -> Dict[str, float]:
    report = {
        "proposed_tokens": 0,
        "accepted_tokens": 0,
        "rejected_tokens": 0,
        "blocks_verified": 0,
        "target_prefill": 0,
        "target_verify": 0,
        "target_step": 0,
        "draft_prefill": 0,
        "draft_step": 0,
        "draft_time": 0.0,
        "verify_time": 0.0,
        "accept_time": 0.0,
        "rebuild_time": 0.0,
        "sample_match_rate_sum": 0.0,
        "sample_match_rate_count": 0,
        "distribution_tv_sum": 0.0,
        "distribution_js_sum": 0.0,
        "distribution_kl_sum": 0.0,
        "distribution_count": 0,
        "level_depth": levels,
    }
    if levels > 1:
        for idx in range(1, levels):
            report[f"level{idx}_proposed_tokens"] = 0
            report[f"level{idx}_accepted_tokens"] = 0
            report[f"level{idx}_blocks_verified"] = 0
            report[f"level{idx}_draft_time"] = 0.0
            report[f"level{idx}_verify_time"] = 0.0
            report[f"level{idx}_rebuild_time"] = 0.0
    return report


def _merge_numeric_stats(dst: Dict[str, float], src: Dict[str, float], prefix: Optional[str] = None):
    for key, value in src.items():
        if isinstance(value, (int, float)):
            out_key = f"{prefix}_{key}" if prefix else key
            dst[out_key] = dst.get(out_key, 0) + value


def _new_cpu_rng(seed: Optional[int]):
    if seed is None:
        return None
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    return rng


def _clone_bundle_state(state: Optional[Dict[str, object]]) -> Optional[Dict[str, object]]:
    if state is None:
        return None
    return {
        "target_past": _clone_cache_if_possible(state.get("target_past")),
        "draft_past": _clone_cache_if_possible(state.get("draft_past")),
        "draft_next_logits": state.get("draft_next_logits").clone() if torch.is_tensor(state.get("draft_next_logits")) else state.get("draft_next_logits"),
    }


@torch.inference_mode()
def _advance_two_model_state(
    draft_bundle: ModelBundle,
    target_bundle: ModelBundle,
    token: torch.Tensor,
    draft_past,
    target_past,
    input_dtype,
) -> Tuple[object, object, torch.Tensor, float]:
    token = token.to(device=target_bundle.device, dtype=input_dtype)
    elapsed = 0.0

    t0 = time.time()
    target_out = target_bundle.model(input_ids=token, past_key_values=target_past, use_cache=True)
    elapsed += time.time() - t0
    target_past = _to_cache(target_out.past_key_values)

    t0 = time.time()
    draft_out = draft_bundle.model(input_ids=token.to(device=draft_bundle.device, dtype=input_dtype), past_key_values=draft_past, use_cache=True)
    elapsed += time.time() - t0
    draft_past = _to_cache(draft_out.past_key_values)
    draft_next_logits = draft_out.logits[:, -1, :]
    return draft_past, target_past, draft_next_logits, elapsed


def _choose_next_k(current_k: int, accept_len: int, proposed_len: int, runtime: RuntimeConfig) -> int:
    if not runtime.adaptive_k or proposed_len <= 0:
        return current_k

    accept_rate = accept_len / proposed_len
    if accept_rate >= runtime.adaptive_up_threshold:
        return min(current_k + 1, runtime.adaptive_max_k)
    if accept_rate <= runtime.adaptive_down_threshold:
        return max(current_k - 1, runtime.adaptive_min_k)
    return current_k


@torch.inference_mode()
def _propose_block(
    prefix_ids: torch.Tensor,
    draft_bundle: ModelBundle,
    sampling: SamplingConfig,
    max_block_tokens: int,
    initial_logits: Optional[torch.Tensor] = None,
    draft_past=None,
) -> Tuple[List[int], List[torch.Tensor], List[object], object, torch.Tensor, Dict[str, float]]:
    stats = {"draft_step": 0, "draft_prefill": 0, "draft_time": 0.0}
    if max_block_tokens <= 0:
        return [], [], [], draft_past, initial_logits, stats

    if draft_past is None:
        t0 = time.time()
        out = draft_bundle.model(input_ids=prefix_ids, use_cache=True)
        stats["draft_time"] += time.time() - t0
        stats["draft_prefill"] += 1
        draft_past = _to_cache(out.past_key_values)
        logits = out.logits[:, -1, :]
    else:
        logits = initial_logits

    proposal_ids: List[int] = []
    proposal_dists: List[torch.Tensor] = []
    proposal_snapshots: List[object] = []

    for _ in range(max_block_tokens):
        probs = standardize_logits(logits, sampling)
        token = sample_from_probs(probs, sampling)
        proposal_ids.append(int(token.item()))
        proposal_dists.append(probs.squeeze(0).detach().cpu())
        t0 = time.time()
        step = draft_bundle.model(input_ids=token, past_key_values=draft_past, use_cache=True)
        stats["draft_time"] += time.time() - t0
        draft_past = _to_cache(step.past_key_values)
        logits = step.logits[:, -1, :]
        proposal_snapshots.append(_clone_cache_if_possible(draft_past))
        stats["draft_step"] += 1

    return proposal_ids, proposal_dists, proposal_snapshots, draft_past, logits, stats


@torch.inference_mode()
def _verify_block(
    proposal_ids: Sequence[int],
    proposal_dists: Sequence[torch.Tensor],
    target_bundle: ModelBundle,
    prefix_ids: torch.Tensor,
    sampling: SamplingConfig,
    target_past=None,
    rng: Optional[torch.Generator] = None,
) -> Tuple[List[int], List[torch.Tensor], int, torch.Tensor, object, Dict[str, float], bool]:
    device = target_bundle.device
    prop_tensor = torch.tensor([proposal_ids], device=device, dtype=prefix_ids.dtype)
    stats = {
        "target_prefill": 0,
        "target_verify": 0,
        "target_step": 0,
        "verify_time": 0.0,
        "accept_time": 0.0,
        "distribution_tv_sum": 0.0,
        "distribution_js_sum": 0.0,
        "distribution_kl_sum": 0.0,
        "distribution_count": 0,
        "sample_match_rate_sum": 0.0,
        "sample_match_rate_count": 0,
    }

    if target_past is None:
        t0 = time.time()
        out = target_bundle.model(input_ids=prefix_ids, use_cache=True)
        stats["verify_time"] += time.time() - t0
        stats["target_prefill"] += 1
        target_past = _to_cache(out.past_key_values)

    t0 = time.time()
    verify_out = target_bundle.model(input_ids=prop_tensor, past_key_values=target_past, use_cache=True)
    stats["verify_time"] += time.time() - t0
    stats["target_verify"] += 1
    verify_past = _to_cache(verify_out.past_key_values)
    verify_logits = verify_out.logits.squeeze(0)

    accepted: List[int] = []
    emitted_dists: List[torch.Tensor] = []
    reject_token: Optional[torch.Tensor] = None
    all_accepted = True

    for i, draft_token in enumerate(proposal_ids):
        t_probs = standardize_logits(verify_logits[i : i + 1, :], sampling).squeeze(0).detach().cpu()
        q_probs = proposal_dists[i]

        stats["distribution_tv_sum"] += _total_variation_distance(t_probs, q_probs)
        stats["distribution_js_sum"] += _js_divergence(t_probs, q_probs)
        stats["distribution_kl_sum"] += _kl_divergence(t_probs, q_probs)
        stats["distribution_count"] += 1

        t0 = time.time()
        if sampling.is_greedy:
            accept = int(torch.argmax(t_probs).item()) == draft_token
            stats["sample_match_rate_sum"] += 1.0 if accept else 0.0
            stats["sample_match_rate_count"] += 1
        else:
            p_x = float(t_probs[draft_token].item())
            q_x = float(q_probs[draft_token].item())
            accept_prob = min(1.0, _safe_ratio(p_x, q_x))
            draw = torch.rand(1, generator=rng).item() if rng is not None else torch.rand(1).item()
            accept = draw <= accept_prob
            stats["sample_match_rate_sum"] += accept_prob
            stats["sample_match_rate_count"] += 1
        stats["accept_time"] += time.time() - t0

        if accept:
            accepted.append(draft_token)
            emitted_dists.append(t_probs)
            continue

        all_accepted = False
        corr = corrective_distribution(t_probs.unsqueeze(0), q_probs.unsqueeze(0)).squeeze(0)
        emitted_dists.append(corr.detach().cpu())
        t0 = time.time()
        reject_token = sample_from_probs(corr.unsqueeze(0), sampling).squeeze(0)
        stats["accept_time"] += time.time() - t0
        break

    if all_accepted:
        final_probs = standardize_logits(verify_logits[-1:, :], sampling)
        emitted_dists.append(final_probs.squeeze(0).detach().cpu())
        t0 = time.time()
        reject_token = sample_from_probs(final_probs, sampling).squeeze(0)
        stats["accept_time"] += time.time() - t0
        return accepted, emitted_dists, len(proposal_ids), reject_token.view(1, 1), verify_past, stats, True

    return accepted, emitted_dists, len(accepted), reject_token.view(1, 1), None, stats, False


@torch.inference_mode()
def _generate_ids_with_bundles(
    prefix_ids: torch.Tensor,
    draft_bundle: ModelBundle,
    target_bundle: ModelBundle,
    max_new_tokens: int,
    k: int,
    sampling: SamplingConfig,
    runtime: Optional[RuntimeConfig] = None,
    seed: Optional[int] = None,
    return_output_dists: bool = False,
    initial_state: Optional[Dict[str, object]] = None,
) -> Tuple[List[int], Dict[str, float], Optional[List[torch.Tensor]], Dict[str, object]]:
    runtime = runtime or RuntimeConfig()
    report = _init_report_dict(levels=1)
    rng = _new_cpu_rng(seed)
    current_k = max(k, 1)
    report["k_effective_sum"] = 0.0
    report["k_effective_count"] = 0
    report["k_last"] = current_k

    input_ids = prefix_ids
    if initial_state is None:
        target_out = target_bundle.model(input_ids=input_ids, use_cache=True)
        report["target_prefill"] += 1
        target_past = _to_cache(target_out.past_key_values)

        draft_out = draft_bundle.model(input_ids=input_ids, use_cache=True)
        report["draft_prefill"] += 1
        draft_past = _to_cache(draft_out.past_key_values)
        draft_next_logits = draft_out.logits[:, -1, :]
    else:
        target_past = initial_state["target_past"]
        draft_past = initial_state["draft_past"]
        draft_next_logits = initial_state["draft_next_logits"]

    generated: List[int] = []
    output_dists: List[torch.Tensor] = []

    while len(generated) < max_new_tokens:
        draft_past_before_block = _clone_cache_if_possible(draft_past)
        proposal_len = min(current_k, max_new_tokens - len(generated))
        report["k_effective_sum"] += proposal_len
        report["k_effective_count"] += 1
        report["k_last"] = proposal_len
        proposal_ids, proposal_dists, proposal_snapshots, draft_past, draft_next_logits_after_block, draft_stats = _propose_block(
            prefix_ids=input_ids,
            draft_bundle=draft_bundle,
            sampling=sampling,
            max_block_tokens=proposal_len,
            initial_logits=draft_next_logits,
            draft_past=draft_past,
        )
        _merge_numeric_stats(report, draft_stats)
        report["proposed_tokens"] += len(proposal_ids)
        report["blocks_verified"] += 1

        accepted, emitted_dists, accept_len, final_token, accepted_target_past, verify_stats, all_accepted = _verify_block(
            proposal_ids=proposal_ids,
            proposal_dists=proposal_dists,
            target_bundle=target_bundle,
            prefix_ids=input_ids,
            sampling=sampling,
            target_past=target_past,
            rng=rng,
        )
        _merge_numeric_stats(report, verify_stats)
        report["accepted_tokens"] += accept_len
        report["rejected_tokens"] += len(proposal_ids) - accept_len

        if accepted:
            accepted_tensor = torch.tensor([accepted], device=target_bundle.device, dtype=input_ids.dtype)
            input_ids = torch.cat([input_ids, accepted_tensor], dim=1)
            generated.extend(accepted)

        generated.append(int(final_token.item()))
        output_dists.extend(emitted_dists)
        input_ids = torch.cat([input_ids, final_token.to(device=target_bundle.device, dtype=input_ids.dtype)], dim=1)

        rebuild0 = time.time()
        if all_accepted:
            target_past = accepted_target_past
            step_out = target_bundle.model(
                input_ids=final_token.to(device=target_bundle.device, dtype=input_ids.dtype),
                past_key_values=target_past,
                use_cache=True,
            )
            target_past = _to_cache(step_out.past_key_values)
            report["target_step"] += 1
        else:
            target_past, _ = _rebuild_cache(target_bundle.model, input_ids)
            report["target_step"] += 1

        if all_accepted:
            draft_step0 = time.time()
            draft_step_out = draft_bundle.model(
                input_ids=final_token.to(device=draft_bundle.device, dtype=input_ids.dtype),
                past_key_values=draft_past,
                use_cache=True,
            )
            report["draft_time"] += time.time() - draft_step0
            draft_past = _to_cache(draft_step_out.past_key_values)
            draft_next_logits = draft_step_out.logits[:, -1, :]
            report["draft_step"] += 1
        else:
            rollback_past = None
            if accept_len == 0:
                rollback_past = draft_past_before_block
            elif accept_len - 1 < len(proposal_snapshots):
                rollback_past = proposal_snapshots[accept_len - 1]

            if rollback_past is not None:
                draft_step0 = time.time()
                draft_step_out = draft_bundle.model(
                    input_ids=final_token.to(device=draft_bundle.device, dtype=input_ids.dtype),
                    past_key_values=rollback_past,
                    use_cache=True,
                )
                report["draft_time"] += time.time() - draft_step0
                draft_past = _to_cache(draft_step_out.past_key_values)
                draft_next_logits = draft_step_out.logits[:, -1, :]
                report["draft_step"] += 1
            else:
                draft_past, draft_logits = _rebuild_cache(draft_bundle.model, input_ids)
                draft_next_logits = draft_logits[:, -1, :]
                report["draft_step"] += 1

        report["rebuild_time"] += time.time() - rebuild0
        current_k = _choose_next_k(current_k, accept_len, len(proposal_ids), runtime)

    if return_output_dists:
        return (
            generated[:max_new_tokens],
            report,
            output_dists[:max_new_tokens],
            {"target_past": target_past, "draft_past": draft_past, "draft_next_logits": draft_next_logits},
        )
    return (
        generated[:max_new_tokens],
        report,
        None,
        {"target_past": target_past, "draft_past": draft_past, "draft_next_logits": draft_next_logits},
    )


def _finalize_report(report: Dict[str, float], elapsed: float, new_tokens: int) -> Dict[str, float]:
    proposed = report.get("proposed_tokens", 0)
    accepted = report.get("accepted_tokens", 0)
    blocks = report.get("blocks_verified", 0)
    report["elapsed"] = elapsed
    report["new_tokens"] = new_tokens
    report["tokens_per_s"] = (new_tokens / elapsed) if elapsed > 0 else 0.0
    report["accept_rate"] = (accepted / proposed) if proposed > 0 else 0.0
    report["avg_accept_per_verify"] = (accepted / blocks) if blocks > 0 else 0.0
    report["sample_match_rate"] = (
        report["sample_match_rate_sum"] / report["sample_match_rate_count"]
        if report["sample_match_rate_count"] > 0
        else 0.0
    )
    report["distribution_tv_mean"] = (
        report["distribution_tv_sum"] / report["distribution_count"]
        if report["distribution_count"] > 0
        else 0.0
    )
    report["distribution_js_mean"] = (
        report["distribution_js_sum"] / report["distribution_count"]
        if report["distribution_count"] > 0
        else 0.0
    )
    report["distribution_kl_mean"] = (
        report["distribution_kl_sum"] / report["distribution_count"]
        if report["distribution_count"] > 0
        else 0.0
    )
    report["target_calls_total"] = report.get("target_prefill", 0) + report.get("target_verify", 0) + report.get("target_step", 0)
    report["draft_calls_total"] = report.get("draft_prefill", 0) + report.get("draft_step", 0)
    report["k_effective_mean"] = (
        report["k_effective_sum"] / report["k_effective_count"]
        if report.get("k_effective_count", 0) > 0
        else 0.0
    )
    return report


@torch.inference_mode()
def speculative_generate(
    prompt: str,
    draft_name: str = "distilgpt2",
    target_name: str = "gpt2-medium",
    max_new_tokens: int = 128,
    k: int = 8,
    device: str = "cuda",
    sampling: Optional[SamplingConfig] = None,
    runtime: Optional[RuntimeConfig] = None,
    tokenizer_name: Optional[str] = None,
    seed: Optional[int] = None,
):
    sampling = sampling or SamplingConfig()
    runtime = runtime or RuntimeConfig()
    target_bundle = ModelBundle.load(target_name, tokenizer_name or target_name, device, runtime=runtime)
    draft_bundle = ModelBundle.load(draft_name, tokenizer_name or target_name, device, runtime=runtime)

    inputs = target_bundle.tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    generated, report, _, _ = _generate_ids_with_bundles(
        prefix_ids=input_ids,
        draft_bundle=draft_bundle,
        target_bundle=target_bundle,
        max_new_tokens=max_new_tokens,
        k=k,
        sampling=sampling,
        runtime=runtime,
        seed=seed,
    )

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    full = torch.cat(
        [inputs["input_ids"], torch.tensor([generated], device=device, dtype=input_ids.dtype)],
        dim=1,
    )
    text = target_bundle.tokenizer.decode(full[0], skip_special_tokens=True)
    return text, _finalize_report(report, elapsed, len(generated))


@torch.inference_mode()
def two_level_speculative_generate(
    prompt: str,
    draft2_name: str,
    draft1_name: str,
    target_name: str,
    max_new_tokens: int = 128,
    k1: int = 8,
    k2: int = 4,
    device: str = "cuda",
    sampling: Optional[SamplingConfig] = None,
    runtime: Optional[RuntimeConfig] = None,
    tokenizer_name: Optional[str] = None,
    seed: Optional[int] = None,
):
    sampling = sampling or SamplingConfig()
    runtime = runtime or RuntimeConfig()
    target_bundle = ModelBundle.load(target_name, tokenizer_name or target_name, device, runtime=runtime)
    draft1_bundle = ModelBundle.load(draft1_name, tokenizer_name or target_name, device, runtime=runtime)
    draft2_bundle = ModelBundle.load(draft2_name, tokenizer_name or target_name, device, runtime=runtime)

    inputs = target_bundle.tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    report = _init_report_dict(levels=2)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    target_out = target_bundle.model(input_ids=input_ids, use_cache=True)
    report["target_prefill"] += 1
    target_past = _to_cache(target_out.past_key_values)

    generated: List[int] = []
    prefix_ids = input_ids
    rng = _new_cpu_rng(seed)
    level1_state = None

    while len(generated) < max_new_tokens:
        level1_state_before = _clone_bundle_state(level1_state)
        level1_ids, inner_report, level1_dists, level1_state_after = _generate_ids_with_bundles(
            prefix_ids=prefix_ids,
            draft_bundle=draft2_bundle,
            target_bundle=draft1_bundle,
            max_new_tokens=min(k1, max_new_tokens - len(generated)),
            k=k2,
            sampling=sampling,
            runtime=runtime,
            seed=seed,
            return_output_dists=True,
            initial_state=level1_state,
        )

        proposed_len = len(level1_ids)
        report["level1_proposed_tokens"] += proposed_len
        report["level1_accepted_tokens"] += int(inner_report.get("accepted_tokens", 0))
        report["level1_blocks_verified"] += int(inner_report.get("blocks_verified", 0))
        report["level1_draft_time"] += float(inner_report.get("draft_time", 0.0))
        report["level1_verify_time"] += float(inner_report.get("verify_time", 0.0))
        report["level1_rebuild_time"] += float(inner_report.get("rebuild_time", 0.0))

        proposal_ids = level1_ids
        proposal_dists = level1_dists or []
        report["proposed_tokens"] += len(proposal_ids)
        report["blocks_verified"] += 1

        accepted, _, accept_len, final_token, accepted_target_past, verify_stats, all_accepted = _verify_block(
            proposal_ids=proposal_ids,
            proposal_dists=proposal_dists,
            target_bundle=target_bundle,
            prefix_ids=prefix_ids,
            sampling=sampling,
            target_past=target_past,
            rng=rng,
        )
        _merge_numeric_stats(report, verify_stats)
        report["accepted_tokens"] += accept_len
        report["rejected_tokens"] += len(proposal_ids) - accept_len

        if accepted:
            generated.extend(accepted)
            accepted_tensor = torch.tensor([accepted], device=device, dtype=prefix_ids.dtype)
            prefix_ids = torch.cat([prefix_ids, accepted_tensor], dim=1)

        generated.append(int(final_token.item()))
        prefix_ids = torch.cat([prefix_ids, final_token.to(device=device, dtype=prefix_ids.dtype)], dim=1)

        rebuild0 = time.time()
        if all_accepted:
            target_past = accepted_target_past
            step_out = target_bundle.model(
                input_ids=final_token.to(device=device, dtype=prefix_ids.dtype),
                past_key_values=target_past,
                use_cache=True,
            )
            target_past = _to_cache(step_out.past_key_values)
            report["target_step"] += 1
        else:
            target_past, _ = _rebuild_cache(target_bundle.model, prefix_ids)
            report["target_step"] += 1
        report["rebuild_time"] += time.time() - rebuild0

        if len(generated) >= max_new_tokens:
            generated = generated[:max_new_tokens]
            break

        if accept_len == 0 and level1_state_before is not None:
            draft_past_lvl1, target_past_lvl1, draft_next_logits_lvl1, step_elapsed = _advance_two_model_state(
                draft_bundle=draft2_bundle,
                target_bundle=draft1_bundle,
                token=final_token,
                draft_past=level1_state_before["draft_past"],
                target_past=level1_state_before["target_past"],
                input_dtype=prefix_ids.dtype,
            )
            report["level1_rebuild_time"] += step_elapsed
            level1_state = {
                "target_past": target_past_lvl1,
                "draft_past": draft_past_lvl1,
                "draft_next_logits": draft_next_logits_lvl1,
            }
        elif accept_len == len(level1_ids):
            draft_past_lvl1, target_past_lvl1, draft_next_logits_lvl1, step_elapsed = _advance_two_model_state(
                draft_bundle=draft2_bundle,
                target_bundle=draft1_bundle,
                token=final_token,
                draft_past=level1_state_after["draft_past"],
                target_past=level1_state_after["target_past"],
                input_dtype=prefix_ids.dtype,
            )
            report["level1_rebuild_time"] += step_elapsed
            level1_state = {
                "target_past": target_past_lvl1,
                "draft_past": draft_past_lvl1,
                "draft_next_logits": draft_next_logits_lvl1,
            }
        else:
            level1_state = None

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    full = torch.cat(
        [inputs["input_ids"], torch.tensor([generated], device=device, dtype=prefix_ids.dtype)],
        dim=1,
    )
    text = target_bundle.tokenizer.decode(full[0], skip_special_tokens=True)
    return text, _finalize_report(report, elapsed, len(generated))


def speculative_greedy_generate(
    prompt: str,
    draft_name: str = "distilgpt2",
    target_name: str = "gpt2-medium",
    max_new_tokens: int = 128,
    k: int = 8,
    device: str = "cuda",
):
    return speculative_generate(
        prompt=prompt,
        draft_name=draft_name,
        target_name=target_name,
        max_new_tokens=max_new_tokens,
        k=k,
        device=device,
        sampling=SamplingConfig(strategy="greedy", temperature=0.0),
    )


def _sampling_from_args(args) -> SamplingConfig:
    if args.strategy == "greedy":
        return SamplingConfig(strategy="greedy", temperature=0.0, top_k=0, top_p=1.0)
    return SamplingConfig(
        strategy="sample",
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )


def _runtime_from_args(args) -> RuntimeConfig:
    cache_dir = _resolve_cache_dir(args.cache_dir or None)
    return RuntimeConfig(
        local_files_only=args.local_files_only or cache_dir == DEFAULT_LOCAL_CACHE_DIR,
        cache_dir=cache_dir,
        adaptive_k=args.adaptive_k,
        adaptive_min_k=args.adaptive_min_k,
        adaptive_max_k=max(args.adaptive_max_k, args.k if hasattr(args, "k") else 1),
        adaptive_up_threshold=args.adaptive_up_threshold,
        adaptive_down_threshold=args.adaptive_down_threshold,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_preset", choices=sorted(MODEL_PRESETS.keys()), default="smollm2")
    parser.add_argument("--draft", default="")
    parser.add_argument("--draft2", default="")
    parser.add_argument("--target", default="")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--k2", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--prompt", default="Explain speculative decoding in simple terms:")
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
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.draft, args.draft2, args.target = _resolve_model_names(
        preset=args.model_preset,
        draft=args.draft or None,
        draft2=args.draft2,
        target=args.target or None,
    )
    sampling = _sampling_from_args(args)
    runtime = _runtime_from_args(args)

    if args.draft2:
        text, r = two_level_speculative_generate(
            prompt=args.prompt,
            draft2_name=args.draft2,
            draft1_name=args.draft,
            target_name=args.target,
            max_new_tokens=args.max_new_tokens,
            k1=args.k,
            k2=args.k2,
            device=device,
            sampling=sampling,
            runtime=runtime,
            seed=args.seed,
        )
        mode = "spec_two_level"
    else:
        text, r = speculative_generate(
            prompt=args.prompt,
            draft_name=args.draft,
            target_name=args.target,
            max_new_tokens=args.max_new_tokens,
            k=args.k,
            device=device,
            sampling=sampling,
            runtime=runtime,
            seed=args.seed,
        )
        mode = "spec_greedy" if sampling.is_greedy else "spec_sample"

    print(text)
    print(
        f"\nmode={mode} draft={args.draft} draft2={args.draft2 or '-'} "
        f"target={args.target} k={args.k} k2={args.k2} device={device}"
    )
    print(f"new_tokens={r['new_tokens']} time={r['elapsed']:.3f}s tokens/s={r['tokens_per_s']:.2f}")

    print("\n[stats]")
    for key in [
        "proposed_tokens",
        "accepted_tokens",
        "rejected_tokens",
        "accept_rate",
        "avg_accept_per_verify",
        "sample_match_rate",
        "distribution_tv_mean",
        "distribution_js_mean",
        "distribution_kl_mean",
        "target_calls_total",
        "draft_calls_total",
        "draft_time",
        "verify_time",
        "accept_time",
        "rebuild_time",
    ]:
        value = r.get(key, None)
        if value is None:
            continue
        if isinstance(value, float):
            print(f"{key}={value:.6f}")
        else:
            print(f"{key}={value}")


if __name__ == "__main__":
    main()
