# Experiment Analysis

- target: `HuggingFaceTB/SmolLM2-1.7B`
- strategy: `sample`
- prompt scope: `ALL`

## Overall
- Baseline throughput: 10.91 tokens/s, latency: 1.467 s.
- Best single-level SD: `k=4.0` with 2.82 tokens/s, accept rate 12.50%, speedup 0.258x over baseline.
- Best two-level SD: `k1=4.0`, `k2=2.0` with 0.79 tokens/s, accept rate 4.00%, speedup 0.072x over baseline.

## Single-Level SD
| k | tokens_per_s_mean | accept_rate_mean | distribution_tv_mean_mean | output_exact_match_mean | output_prefix_match_ratio_mean | output_token_jaccard_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 2.8181 | 12.5000 | 0.7462 | 0 | 0.3043 | 0.2692 |
| 8 | 1.5794 | 1.0870 | 0.8512 | 0 | 0.3043 | 0.3333 |

- Interpretation:
  Single-level SD is mainly controlled by the tradeoff between acceptance rate and speculative overhead.
  When `accept_rate_mean` stays low, the system spends extra time on proposal, verification, and rebuild without reducing enough target-side serial work.
  The current best `k` is `4.0`.

## Sampling Consistency
| mode | k | tokens_per_s_mean | accept_rate_mean | distribution_tv_mean_mean | distribution_js_mean_mean | output_prefix_match_ratio_mean | output_token_jaccard_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_sample | nan | 10.9062 | nan | nan | nan | nan | nan |
| spec_sample | 4 | 2.8181 | 12.5000 | 0.7462 | 0.4722 | 0.3043 | 0.2692 |
| spec_sample | 8 | 1.5794 | 1.0870 | 0.8512 | 0.5645 | 0.3043 | 0.3333 |

- Interpretation:
  For sampling experiments, exact string match is not expected to stay high.
  More useful indicators are `distribution_tv_mean_mean`, prefix overlap, and token-level Jaccard overlap against the baseline sampler.

## Two-Level SD
| k | k2 | tokens_per_s_mean | accept_rate_mean | level1_proposed_tokens_mean | level1_accepted_tokens_mean | level1_blocks_verified_mean | level1_draft_time_mean | level1_verify_time_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 2 | 0.7891 | 4 | 50 | 8 | 42 | 8.3228 | 3.0068 |
| 4 | 4 | 0.5450 | 0 | 58 | 0 | 58 | 14.2044 | 4.1017 |
| 8 | 2 | 0.7230 | 16.0714 | 56 | 6 | 51 | 10.5694 | 3.5247 |
| 8 | 4 | 0.7056 | 14.8148 | 54 | 14 | 42 | 12.6848 | 2.8844 |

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
