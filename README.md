# speculative-decoding-linux

This repository is the Linux / WSL branch of the speculative decoding experiments.

It is intentionally separated from the original Windows repository so the Linux environment, scripts, and benchmark results can evolve independently.

## Scope

This repository keeps:

- the experiment code used on Linux / WSL
- Linux-compatible runtime defaults
- Linux benchmark results for the Pythia model family
- a minimal smoke-test result for verifying the Linux environment

This repository does not try to preserve the original Windows-only result layout.

## Environment

Recommended environment:

- Ubuntu on WSL or native Linux
- Python 3.10+
- NVIDIA GPU with CUDA available in PyTorch

Create the environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Check CUDA from the virtual environment:

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
PY
```

## Hugging Face Cache

If models are already cached locally, reuse the cache and stay offline:

```bash
export HF_HOME=$HOME/.cache/huggingface
python run_bench.py \
  --model_pair pythia_31m_1.4b \
  --prompt_preset analysis \
  --warmup 1 \
  --repeats 3 \
  --cache_dir $HOME/.cache/huggingface/hub \
  --local_files_only \
  --out_dir results/Pythia/pythia_31m_1.4b_linux
```

If you are reusing a Windows cache from WSL, a typical source path is:

```bash
/mnt/d/hf_cache/hub
```

## Supported Pythia Presets

- `pythia_14m_1.4b`
- `pythia_31m_1.4b`
- `pythia_70m_1.4b`
- `pythia_160m_1.4b`
- `pythia_410m_1.4b`

Each preset uses `EleutherAI/pythia-1.4b` as the target model.

## Run Commands

Run a full benchmark for one model pair:

```bash
python run_bench.py \
  --model_pair pythia_14m_1.4b \
  --prompt_preset analysis \
  --warmup 1 \
  --repeats 3 \
  --cache_dir $HOME/.cache/huggingface/hub \
  --local_files_only \
  --out_dir results/Pythia/pythia_14m_1.4b_linux
```

Run a minimal Linux smoke test:

```bash
python run_bench.py \
  --model_pair pythia_14m_1.4b \
  --prompt "Explain speculative decoding briefly." \
  --strategies greedy \
  --ks 1 \
  --warmup 0 \
  --repeats 1 \
  --max_new_tokens 1 \
  --cache_dir $HOME/.cache/huggingface/hub \
  --local_files_only \
  --out_dir results/smoke_pythia_linux
```

## Result Layout

Linux result directories currently kept in this repository:

- `results/Pythia/pythia_14m_1.4b_linux`
- `results/Pythia/pythia_31m_1.4b_linux`
- `results/Pythia/pythia_70m_1.4b_linux`
- `results/Pythia/pythia_160m_1.4b_linux`
- `results/smoke_pythia_linux`

Each benchmark directory contains:

- `bench_raw.csv`: one row per run
- `bench_summary.csv`: aggregated mean/std by configuration

## Current Linux Observation

From the Linux runs kept here:

- `pythia-31m -> pythia-1.4b` is the best overall draft-target pair among the tested small drafts
- `pythia-70m` does not improve over `31m`, which suggests the extra draft cost is not offset by better acceptance
- `pythia-14m / 31m / 70m` have very similar draft single-step decode latency on this machine
- `greedy` remains the strongest strategy in these experiments

## Notes

- The code measures `draft_decode_step_time` and `target_decode_step_time` separately before the main benchmark loop for each prompt.
- Small draft models can fall into a latency plateau on GPU, so parameter count does not translate linearly into single-step speed.
- If you want stable comparisons, avoid running multiple long benchmarks at the same time on the same GPU.
