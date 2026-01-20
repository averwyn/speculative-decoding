# GraduationThesisProject (NLP / Speculative Decoding)

This project contains:
- src/baseline_generate.py: baseline greedy generation throughput
- src/bench.py: token-by-token micro-benchmark (prefill/ttft/tpot)
- src/spec_decode.py: speculative decoding (greedy) with stats + CLI args
- src/run_bench.py: run repeated experiments and export CSV (raw + summary)
- src/make_plots.py: plot throughput/accept_rate/target_calls vs k from summary CSV

Recommended:
- Use conda env `torch` (Python 3.10)
- Set HF_HOME to D:\hf_cache to avoid filling C drive
- Optional: set HF_ENDPOINT to https://hf-mirror.com for faster downloads in some regions
