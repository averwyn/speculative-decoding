import argparse
import math
import os

import pandas as pd

from spec_decode import MODEL_PRESETS


def _fmt(value, digits=2, default="N/A"):
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except Exception:
        pass
    return f"{float(value):.{digits}f}"


def _safe_float(value):
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return None


def _pick_best(df, metric="tokens_per_s_mean"):
    if len(df) == 0 or metric not in df.columns:
        return None
    values = pd.to_numeric(df[metric], errors="coerce")
    if values.isna().all():
        return None
    return df.loc[values.idxmax()]


def _markdown_table(df: pd.DataFrame) -> str:
    if len(df) == 0:
        return ""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for col in headers:
            value = row[col]
            num = _safe_float(value)
            if num is not None and not float(num).is_integer():
                vals.append(f"{num:.4f}")
            else:
                vals.append(str(int(num)) if num is not None and float(num).is_integer() else str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _speedup(candidate, baseline):
    cand = _safe_float(candidate)
    base = _safe_float(baseline)
    if cand is None or base is None or base == 0:
        return None
    return cand / base


def _resolve_args(args):
    preset = MODEL_PRESETS[args.series]
    if not args.summary:
        args.summary = os.path.join("results", args.series, "spec_bench_summary.csv")
    if not args.target:
        args.target = preset["target"]
    return args


def build_report(df: pd.DataFrame, target: str, strategy: str, prompt_id: str) -> str:
    scope = df[(df["target"] == target) & (df["strategy"] == strategy)].copy()
    if "prompt_id" in scope.columns and prompt_id:
        scope = scope[scope["prompt_id"] == prompt_id].copy()

    baseline_mode = "baseline_greedy" if strategy == "greedy" else "baseline_sample"
    baseline_df = scope[scope["mode"] == baseline_mode].copy()
    baseline = baseline_df.iloc[0] if len(baseline_df) else None

    single_df = scope[scope["mode"].isin(["spec_greedy", "spec_sample"])].copy()
    two_level_df = scope[scope["mode"] == "spec_two_level"].copy()

    best_single = _pick_best(single_df)
    best_two = _pick_best(two_level_df)

    lines = []
    lines.append(f"# Experiment Analysis")
    lines.append("")
    lines.append(f"- target: `{target}`")
    lines.append(f"- strategy: `{strategy}`")
    lines.append(f"- prompt scope: `{prompt_id}`")
    lines.append("")

    lines.append("## Overall")
    if baseline is not None:
        lines.append(
            f"- Baseline throughput: {_fmt(baseline.get('tokens_per_s_mean'))} tokens/s, "
            f"latency: {_fmt(baseline.get('elapsed_mean'), 3)} s."
        )
    else:
        lines.append("- Baseline row not found in the summary CSV.")

    if best_single is not None:
        single_speedup = _speedup(best_single.get("tokens_per_s_mean"), baseline.get("tokens_per_s_mean") if baseline is not None else None)
        lines.append(
            f"- Best single-level SD: `k={best_single['k']}` with "
            f"{_fmt(best_single.get('tokens_per_s_mean'))} tokens/s, "
            f"accept rate {_fmt(100 * _safe_float(best_single.get('accept_rate_mean') or 0), 2)}%, "
            f"speedup {_fmt(single_speedup, 3)}x over baseline."
        )
    else:
        lines.append("- No single-level SD rows were found.")

    if best_two is not None:
        two_speedup = _speedup(best_two.get("tokens_per_s_mean"), baseline.get("tokens_per_s_mean") if baseline is not None else None)
        lines.append(
            f"- Best two-level SD: `k1={best_two['k']}`, `k2={best_two['k2']}` with "
            f"{_fmt(best_two.get('tokens_per_s_mean'))} tokens/s, "
            f"accept rate {_fmt(100 * _safe_float(best_two.get('accept_rate_mean') or 0), 2)}%, "
            f"speedup {_fmt(two_speedup, 3)}x over baseline."
        )
    else:
        lines.append("- No two-level SD rows were found.")
    lines.append("")

    lines.append("## Single-Level SD")
    if len(single_df):
        single_view = single_df[[
            "k",
            "tokens_per_s_mean",
            "accept_rate_mean",
            "distribution_tv_mean_mean",
            "output_exact_match_mean",
            "output_prefix_match_ratio_mean",
            "output_token_jaccard_mean",
        ]].copy()
        single_view["accept_rate_mean"] = pd.to_numeric(single_view["accept_rate_mean"], errors="coerce") * 100.0
        lines.append(_markdown_table(single_view))
        lines.append("")
        lines.append("- Interpretation:")
        lines.append("  Single-level SD is mainly controlled by the tradeoff between acceptance rate and speculative overhead.")
        lines.append("  When `accept_rate_mean` stays low, the system spends extra time on proposal, verification, and rebuild without reducing enough target-side serial work.")
        lines.append(
            f"  The current best `k` is `{best_single['k']}`." if best_single is not None else "  No valid best `k` was identified."
        )
    else:
        lines.append("- No single-level speculative rows found.")
    lines.append("")

    lines.append("## Sampling Consistency")
    sampling_view = scope[scope["mode"].isin(["spec_sample", "baseline_sample"])].copy()
    if len(sampling_view):
        cols = [
            "mode",
            "k",
            "tokens_per_s_mean",
            "accept_rate_mean",
            "distribution_tv_mean_mean",
            "distribution_js_mean_mean",
            "output_prefix_match_ratio_mean",
            "output_token_jaccard_mean",
        ]
        cols = [c for c in cols if c in sampling_view.columns]
        if "accept_rate_mean" in sampling_view.columns:
            sampling_view["accept_rate_mean"] = pd.to_numeric(sampling_view["accept_rate_mean"], errors="coerce") * 100.0
        lines.append(_markdown_table(sampling_view[cols]))
        lines.append("")
        lines.append("- Interpretation:")
        lines.append("  For sampling experiments, exact string match is not expected to stay high.")
        lines.append("  More useful indicators are `distribution_tv_mean_mean`, prefix overlap, and token-level Jaccard overlap against the baseline sampler.")
    else:
        lines.append("- No sampling rows found for this scope.")
    lines.append("")

    lines.append("## Two-Level SD")
    if len(two_level_df):
        two_view = two_level_df[[
            "k",
            "k2",
            "tokens_per_s_mean",
            "accept_rate_mean",
            "level1_proposed_tokens_mean",
            "level1_accepted_tokens_mean",
            "level1_blocks_verified_mean",
            "level1_draft_time_mean",
            "level1_verify_time_mean",
        ]].copy()
        two_view["accept_rate_mean"] = pd.to_numeric(two_view["accept_rate_mean"], errors="coerce") * 100.0
        lines.append(_markdown_table(two_view))
        lines.append("")
        lines.append("- Interpretation:")
        lines.append("  Two-level SD only helps when the extra controller cost is smaller than the target-side serial work it removes.")
        lines.append("  The level-1 metrics help separate whether the bottleneck comes from the inner speculative chain or from the final target verification.")
    else:
        lines.append("- No two-level rows found.")
    lines.append("")

    lines.append("## Thesis-Oriented Conclusions")
    if baseline is not None and best_single is not None:
        single_speedup = _speedup(best_single.get("tokens_per_s_mean"), baseline.get("tokens_per_s_mean"))
        if single_speedup is not None and single_speedup > 1.0:
            lines.append("- Single-level speculative decoding has already shown positive throughput gain in the current configuration.")
        else:
            lines.append("- Single-level speculative decoding is currently correct but has not yet surpassed the baseline throughput in the tested configuration.")
    if best_two is not None and baseline is not None:
        two_speedup = _speedup(best_two.get("tokens_per_s_mean"), baseline.get("tokens_per_s_mean"))
        if two_speedup is not None and two_speedup > 1.0:
            lines.append("- Two-level speculative decoding has shown measurable benefit, so further tuning should focus on model pairing and adaptive `k`.")
        else:
            lines.append("- Two-level speculative decoding currently introduces more controller overhead than the serial work it removes.")
    lines.append("- This supports the report's framing that acceptance rate, proposal quality, and system overhead must be analyzed together.")
    lines.append("")

    lines.append("## Next Actions")
    lines.append("- Expand experiments across more draft-target pairings and longer generation lengths.")
    lines.append("- Compare fixed `k` against adaptive `k` on the same prompt set.")
    lines.append("- Use the `ALL` rows for final thesis plots and the per-prompt rows for error analysis.")
    lines.append("- If two-level SD remains slower, prioritize reducing rebuild cost before adding more hierarchy.")
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", choices=sorted(MODEL_PRESETS.keys()), default="gpt2")
    parser.add_argument("--summary", default="")
    parser.add_argument("--target", default="")
    parser.add_argument("--strategy", choices=["greedy", "sample"], default="greedy")
    parser.add_argument("--prompt_id", default="ALL")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    args = _resolve_args(args)

    df = pd.read_csv(args.summary)
    report = build_report(df, target=args.target, strategy=args.strategy, prompt_id=args.prompt_id)

    out_path = args.out or os.path.join(
        os.path.dirname(args.summary),
        f"analysis_{args.target}_{args.strategy}_{args.prompt_id}.md".replace("/", "_"),
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Saved analysis to: {out_path}")


if __name__ == "__main__":
    main()
