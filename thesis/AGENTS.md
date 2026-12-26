# AGENTS.md

Instructions for automated assistants working in this repository.

Scope:
- This file is for tool/agent behavior. Human-facing docs live in `README.md`.
- Keep edits minimal and aligned with existing project intent.

Project summary:
- Topic: NLP / Speculative Decoding experiments.
- Key scripts live in `src\`.

Environment:
- Recommended: conda env `torch` (Python 3.10).
- Packages required: `torch`, `transformers`.
- Optional: set `HF_HOME=D:\hf_cache` to avoid filling C drive.
- Optional: set `HF_ENDPOINT=https://hf-mirror.com` for faster downloads in some regions.

Entry points:
- Run benchmark (baseline + speculative): `python src\run_bench.py`
- Generate plots from summary CSV: `python src\make_plots.py`

Outputs:
- Benchmark results are written to `results\spec_bench_raw.csv` and `results\spec_bench_summary.csv`.

Working rules:
- Prefer `rg` for file searches.
- Use `apply_patch` for single-file edits; avoid large rewrites.
- Do not run destructive commands unless explicitly asked.
- If a command requires network or elevated permissions, request approval.

VSCode:
- Ensure the selected Python interpreter matches the environment where `torch` and `transformers` are installed.
