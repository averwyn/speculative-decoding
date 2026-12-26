# Experiment Analysis

- target: `HuggingFaceTB/SmolLM2-1.7B`
- strategy: `greedy`
- prompt scope: `ALL`

## Overall
- Baseline throughput: 10.37 tokens/s, latency: 1.543 s.
- Best single-level SD: `k=4.0` with 1.59 tokens/s, accept rate 1.85%, speedup 0.153x over baseline.
- Best two-level SD: `k1=4.0`, `k2=2.0` with 0.81 tokens/s, accept rate 9.52%, speedup 0.078x over baseline.

## Single-Level SD
| k | tokens_per_s_mean | accept_rate_mean | distribution_tv_mean_mean | output_exact_match_mean | output_prefix_match_ratio_mean | output_token_jaccard_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 1.5898 | 1.8519 | 0.9375 | 0 | 0.3478 | 0.5652 |
| 8 | 1.4751 | 3.8961 | 0.8125 | 0 | 0.3478 | 0.4545 |

- Interpretation:
  Single-level SD is mainly controlled by the tradeoff between acceptance rate and speculative overhead.
  When `accept_rate_mean` stays low, the system spends extra time on proposal, verification, and rebuild without reducing enough target-side serial work.
  The current best `k` is `4.0`.

## Sampling Consistency
- No sampling rows found for this scope.

## Two-Level SD
| k | k2 | tokens_per_s_mean | accept_rate_mean | level1_proposed_tokens_mean | level1_accepted_tokens_mean | level1_blocks_verified_mean | level1_draft_time_mean | level1_verify_time_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 2 | 0.8097 | 9.5238 | 42 | 4 | 38 | 8.4515 | 3.1439 |
| 4 | 4 | 0.6888 | 6.5217 | 46 | 7 | 41 | 10.9471 | 3.3643 |
| 8 | 2 | 0.4326 | 5.4054 | 74 | 4 | 70 | 17.9713 | 6.5567 |
| 8 | 4 | 0.3802 | 3.8462 | 78 | 7 | 71 | 23.5147 | 5.7931 |

- Interpretation:
  Two-level SD only helps when the extra controller cost is smaller than the target-side serial work it removes.
  The level-1 metrics help separate whether the bottleneck comes from the inner speculative chain or from the final target verification.

## Thesis-Oriented Conclusions
- Single-level speculative decoding is currently correct but has not yet surpassed the baseline throughput in the tested configuration.
- Two-level speculative decoding currently introduces more controller overhead than the serial work it removes.
- This supports the report's framing that acceptance rate, proposal quality, and system overhead must be analyzed together.

## Next Actions
- Expand experiments across more draft-target pairings and longer generation lengths.
- Compare fixed `k` against adaptive `k` on the same prompt set.
- Use the `ALL` rows for final thesis plots and the per-prompt rows for error analysis.
- If two-level SD remains slower, prioritize reducing rebuild cost before adding more hierarchy.
