import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

from spec_decode import MODEL_PRESETS


def _mode_label(row):
    if row["mode"] == "spec_two_level":
        return f"2L k1={row['k']} k2={row['k2']}"
    if str(row["k"]) not in ("", "nan"):
        return f"{row['mode']} k={row['k']}"
    return row["mode"]


def _resolve_args(args):
    preset = MODEL_PRESETS[args.series]
    if not args.summary:
        args.summary = os.path.join("results", args.series, "spec_bench_summary.csv")
    if not args.out_dir:
        args.out_dir = os.path.join("results", args.series)
    if not args.target:
        args.target = preset["target"]
    if not args.draft:
        args.draft = preset["draft"]
    if args.draft2 is None:
        args.draft2 = preset["draft2"]
    return args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", choices=sorted(MODEL_PRESETS.keys()), default="gpt2")
    ap.add_argument("--summary", default="")
    ap.add_argument("--target", default="")
    ap.add_argument("--draft", default="")
    ap.add_argument("--draft2", default=None)
    ap.add_argument("--strategy", choices=["greedy", "sample"], default="greedy")
    ap.add_argument("--prompt_id", default="ALL")
    ap.add_argument("--out_dir", default="")
    args = ap.parse_args()
    args = _resolve_args(args)

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.summary)
    df = df[(df["target"] == args.target) & (df["strategy"] == args.strategy)].copy()
    if "prompt_id" in df.columns and args.prompt_id:
        df = df[df["prompt_id"] == args.prompt_id].copy()

    base = df[df["mode"].isin(["baseline_greedy", "baseline_sample"])].copy()
    baseline_mean = float(base["tokens_per_s_mean"].iloc[0]) if len(base) else None

    spec = df[(df["draft"] == args.draft) & (df["mode"].isin(["spec_greedy", "spec_sample"]))].copy()
    spec["k"] = pd.to_numeric(spec["k"], errors="coerce")
    spec = spec.sort_values("k")

    plt.figure()
    if len(spec):
        plt.errorbar(spec["k"], spec["tokens_per_s_mean"], yerr=spec["tokens_per_s_std"], fmt="o-", capsize=4, label="single-level")
    if baseline_mean is not None:
        plt.axhline(baseline_mean, linestyle="--", label="baseline")
    plt.xlabel("k")
    plt.ylabel("Throughput (tokens/s)")
    plt.title(f"Throughput vs k ({args.strategy})")
    handles, labels = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"throughput_vs_k_{args.strategy}.png"), dpi=200)
    plt.close()

    plt.figure()
    if len(spec):
        plt.errorbar(spec["k"], spec["accept_rate_mean"] * 100, yerr=spec["accept_rate_std"] * 100, fmt="o-", capsize=4)
    plt.xlabel("k")
    plt.ylabel("Accept rate (%)")
    plt.title(f"Accept rate vs k ({args.strategy})")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"accept_rate_vs_k_{args.strategy}.png"), dpi=200)
    plt.close()

    plt.figure()
    if len(spec):
        plt.errorbar(spec["k"], spec["distribution_tv_mean_mean"], yerr=spec["distribution_tv_mean_std"], fmt="o-", capsize=4)
    plt.xlabel("k")
    plt.ylabel("Mean TV distance")
    plt.title(f"Draft-target distribution gap vs k ({args.strategy})")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"distribution_tv_vs_k_{args.strategy}.png"), dpi=200)
    plt.close()

    two_level = df[(df["mode"] == "spec_two_level") & (df["draft"] == args.draft)].copy()
    if args.draft2:
        two_level = two_level[two_level["draft2"] == args.draft2]
    if len(two_level):
        two_level["label"] = two_level.apply(_mode_label, axis=1)
        two_level = two_level.sort_values(["k", "k2"])

        plt.figure(figsize=(10, 4))
        plt.bar(two_level["label"], two_level["tokens_per_s_mean"])
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("Throughput (tokens/s)")
        plt.title(f"Two-level throughput ({args.strategy})")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"two_level_throughput_{args.strategy}.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.bar(two_level["label"], two_level["accept_rate_mean"] * 100)
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("Accept rate (%)")
        plt.title(f"Two-level accept rate ({args.strategy})")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"two_level_accept_rate_{args.strategy}.png"), dpi=200)
        plt.close()

    print("Saved plots to:", args.out_dir)


if __name__ == "__main__":
    main()
