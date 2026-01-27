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

VSCode:
- Ensure the selected Python interpreter is the same environment where `torch` and `transformers` are installed.

How to run:
- Baseline + speculative benchmark:
  - `python src\run_bench.py`
  - Example with custom models:
    - `python src\run_bench.py --draft distilgpt2 --target gpt2-medium --baseline_target gpt2-medium --ks 4,8,16`
  - Output CSVs are written to `results\spec_bench_raw.csv` and `results\spec_bench_summary.csv`

For automated assistants:
- See `AGENTS.md` for repository-specific instructions.
