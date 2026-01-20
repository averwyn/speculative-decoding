import argparse
import pandas as pd
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/spec_bench_summary.csv")
    ap.add_argument("--target", default="gpt2-medium")
    ap.add_argument("--draft", default="distilgpt2")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    df = pd.read_csv(args.summary)

    base = df[(df["mode"] == "baseline_generate") & (df["target"] == args.target)]
    baseline_mean = float(base["tokens_per_s_mean"].iloc[0]) if len(base) else None

    spec = df[(df["mode"] == "spec_greedy") & (df["target"] == args.target) & (df["draft"] == args.draft)].copy()
    spec["k"] = pd.to_numeric(spec["k"], errors="coerce")
    spec = spec.sort_values("k")

    plt.figure()
    plt.errorbar(spec["k"], spec["tokens_per_s_mean"], yerr=spec["tokens_per_s_std"], fmt="o-", capsize=4)
    if baseline_mean is not None:
        plt.axhline(baseline_mean, linestyle="--")
    plt.xlabel("k (draft block size)")
    plt.ylabel("Throughput (tokens/s)")
    plt.title(f"Speculative decoding throughput vs k (target={args.target}, draft={args.draft})")
    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/throughput_vs_k.png", dpi=200)
    plt.close()

    plt.figure()
    plt.errorbar(spec["k"], spec["accept_rate_mean"] * 100, yerr=spec["accept_rate_std"] * 100, fmt="o-", capsize=4)
    plt.xlabel("k (draft block size)")
    plt.ylabel("Accept rate (%)")
    plt.title(f"Accept rate vs k (target={args.target}, draft={args.draft})")
    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/accept_rate_vs_k.png", dpi=200)
    plt.close()

    plt.figure()
    plt.errorbar(spec["k"], spec["target_calls_total_mean"], yerr=spec["target_calls_total_std"], fmt="o-", capsize=4)
    plt.xlabel("k (draft block size)")
    plt.ylabel("Target model calls (mean)")
    plt.title(f"Target calls vs k (target={args.target}, draft={args.draft})")
    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/target_calls_vs_k.png", dpi=200)
    plt.close()

    print("Saved plots to:", args.out_dir)


if __name__ == "__main__":
    main()
