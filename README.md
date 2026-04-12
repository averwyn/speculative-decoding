# speculative-decoding-linux

这是 speculative decoding 实验的 Linux / WSL 专用仓库。

它与原来的 Windows 仓库分离维护，用来单独保存 Linux 环境下的代码、运行方式和实验结果，避免互相覆盖。

## 仓库范围

这个仓库保留：

- Linux / WSL 下使用的实验代码
- Linux 兼容的运行配置
- Pythia 系列在 Linux 下跑出的 benchmark 结果
- 一个最小 smoke test 结果，用来验证 Linux 环境可正常运行

这个仓库不再保留原来的 Windows 结果布局，也不再混放 Qwen / GPT-2 的历史结果。

## 环境要求

推荐环境：

- WSL 下的 Ubuntu，或原生 Linux
- Python 3.10 及以上
- 可被 PyTorch 正常识别的 NVIDIA GPU

创建虚拟环境并安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

在虚拟环境中检查 CUDA：

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
PY
```

## Hugging Face 缓存

如果模型已经缓存到本地，建议直接离线复用：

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

如果你是在 WSL 中复用 Windows 缓存，常见路径是：

```bash
/mnt/d/hf_cache/hub
```

## 支持的 Pythia 预设

- `pythia_14m_1.4b`
- `pythia_31m_1.4b`
- `pythia_70m_1.4b`
- `pythia_160m_1.4b`
- `pythia_410m_1.4b`

这些预设统一使用 `EleutherAI/pythia-1.4b` 作为目标模型。

## 运行方式

运行单组完整 benchmark：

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

运行最小 Linux smoke test：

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

## 当前保留的结果目录

这个仓库目前只保留以下 Linux 结果：

- `results/Pythia/pythia_14m_1.4b_linux`
- `results/Pythia/pythia_31m_1.4b_linux`
- `results/Pythia/pythia_70m_1.4b_linux`
- `results/Pythia/pythia_160m_1.4b_linux`
- `results/smoke_pythia_linux`

每个 benchmark 目录中包含：

- `bench_raw.csv`：逐次运行的原始结果
- `bench_summary.csv`：按配置聚合后的均值与标准差

## 当前 Linux 观察

根据目前保留的 Linux 结果：

- `pythia-31m -> pythia-1.4b` 是当前几组小草稿模型里整体最优的配对
- `pythia-70m` 没有继续优于 `31m`，说明更大的 draft 成本没有换来足够高的接受率收益
- `pythia-14m / 31m / 70m` 在当前机器上的 draft 单步 decode latency 非常接近
- `greedy` 仍然是表现最稳定的策略

## 说明

- 代码会在每个 prompt 开始前单独测量 `draft_decode_step_time` 和 `target_decode_step_time`
- 小模型在 GPU 上容易落入“单步延迟平台区”，因此参数量不会线性映射为单步速度差异
- 如果要比较不同模型的稳定结果，不建议在同一张 GPU 上并行跑多组长 benchmark
