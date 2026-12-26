# Experiment Analysis

- target: `gpt2`
- strategy: `greedy`
- prompt scope: `ALL`

## Overall
- Baseline throughput: 42.13 tokens/s, latency: 0.166 s.
- Best single-level SD: `k=2.0` with 19.67 tokens/s, accept rate 20.00%, speedup 0.467x over baseline.
- No two-level SD rows were found.

## Single-Level SD
| k | tokens_per_s_mean | accept_rate_mean | distribution_tv_mean_mean | output_exact_match_mean | output_prefix_match_ratio_mean | output_token_jaccard_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 19.6720 | 20 | 0.7500 | 0 | 0.8218 | 0.8897 |

- Interpretation:
  Single-level SD is mainly controlled by the tradeoff between acceptance rate and speculative overhead.
  When `accept_rate_mean` stays low, the system spends extra time on proposal, verification, and rebuild without reducing enough target-side serial work.
  The current best `k` is `2.0`.

## Sampling Consistency
- No sampling rows found for this scope.

## Two-Level SD
- No two-level rows found.

## Thesis-Oriented Conclusions
- Single-level speculative decoding is currently correct but has not yet surpassed the baseline throughput in the tested configuration.
- This supports the report's framing that acceptance rate, proposal quality, and system overhead must be analyzed together.

## Next Actions
- Expand experiments across more draft-target pairings and longer generation lengths.
- Compare fixed `k` against adaptive `k` on the same prompt set.
- Use the `ALL` rows for final thesis plots and the per-prompt rows for error analysis.
- If two-level SD remains slower, prioritize reducing rebuild cost before adding more hierarchy.
