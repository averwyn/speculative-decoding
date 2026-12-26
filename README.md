# speculative-decoding

**基于自回归大模型的多层级异构推测解码优化**

小模型先生成一段候选 token，大模型并行验证这些候选。一次能接受多少个 token，才足以抵消生成草稿和更新缓存的开销？本项目用 PyTorch 和 Transformers 比较推测解码与普通自回归生成，记录端到端吞吐量、接受率和各阶段耗时。

| 实验 | 运行指南 | 数据 |
| --- | --- | --- |
| 单级推测解码 · Pythia、GPT-2、Qwen2.5 | [选择模型与运行基准](docs/single-level.md) · [代码](run_bench.py) | [论文对应批次、首轮和 Linux 实验](results/README.md) |
| 两级原型 · GPT-2、SmolLM2 | [两级验证与自适应候选长度](thesis/README.md) · [代码](thesis/src/run_bench.py) | [原型短测](thesis/results/README.md) |

## 实验结果

论文第 4 章固定目标模型为 Pythia 1.4B，比较四种草稿模型。**70M 的平均吞吐量最高，31M 最接近同组基线。** 四条提示词汇总后，四组的最佳推测解码吞吐量都低于各自的手写自回归基线。

| 草稿模型与汇总数据 | 最佳候选长度 `k` | 手写基线 (tokens/s) | 推测解码 (tokens/s) | 相对同组基线 |
| --- | ---: | ---: | ---: | ---: |
| [14M](results/Pythia/rerun_pythia_14m_1.4b_new_metrics_v2/bench_summary.csv) | 4 | 28.40 | 22.68 | 0.80× |
| [31M](results/Pythia/rerun_pythia_31m_1.4b_new_metrics_v2/bench_summary.csv) | 6 | 33.86 | 32.60 | 0.96× |
| [70M](results/Pythia/rerun_pythia_70m_1.4b_new_metrics_v2/bench_summary.csv) | 6 | 38.15 | 32.80 | 0.86× |
| [160M](results/Pythia/rerun_pythia_160m_1.4b_new_metrics_v2/bench_summary.csv) | 4 | 38.38 | 28.35 | 0.74× |

每组最高吞吐量均出现在贪心解码下。每个配置在 4 条提示词上各运行 3 次，每次最多生成 128 个 token。四组手写基线的平均吞吐量为 34.70 tokens/s。速度比按同组基线计算。

**单条提示词上可以观察到加速。** 用 31M 草稿模型、`k=8` 回答 `draft_target_interaction` 时，吞吐量从 36.91 升到 53.96 tokens/s（1.46×）。同一配置在全部提示词上为 31.72 tokens/s（0.94×）。[查看分提示词对照和采样结果](results/README.md) · [运行 Pythia 对照实验](docs/single-level.md#运行完整对照)

论文第 4.7 节讨论了多层级扩展的条件。仓库中的两级原型只保留了短测，每个配置运行一次，贪心输出与基线未完全一致。其结果单独列在[原型实验记录](thesis/results/README.md)中。

## 快速开始

从仓库根目录运行以下命令。建议使用 Python 3.12。Windows 和 WSL 共享目录时分别创建虚拟环境。

**Windows · PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / WSL · Bash**

```bash
python3 -m venv .venv-linux
source .venv-linux/bin/activate
```

**安装依赖（两个平台通用）**

[requirements.txt](requirements.txt) 没有限定版本。下面的命令沿用论文的三个推理库版本，避免新版 Transformers 的 KV 缓存裁剪接口变化导致运行中断。

```shell
python -m pip install -r requirements.txt "transformers==5.7.0" "tokenizers==0.22.2" "accelerate==1.13.0"
```

### 跑一次单级解码

用 DistilGPT2 为 GPT-2 提出候选。下面的命令生成 16 个 token，分别运行 Hugging Face 基线、手写基线和单级推测解码各一次。

```shell
python run_bench.py --model_pair distilgpt2_gpt2 --prompt_preset default --strategies greedy --ks 4 --max_new_tokens 16 --warmup 0 --repeats 1 --out_dir runs/single
```

打开 `runs/single/bench_raw.csv` 查看三次运行的 `tokens_per_s`。`bench_summary.csv` 还包含每条提示词和全部提示词的汇总。单次短测只用于检查流程。

### 加入第二个草稿模型

让 DistilGPT2 先提议，GPT-2 初验，GPT-2 Medium 终验。显式传入 `--draft2` 才会运行两级实验。

```shell
python thesis/src/run_bench.py --model_preset gpt2 --draft gpt2 --draft2 distilgpt2 --strategy greedy --ks 4 --k2s 2 --max_new_tokens 16 --warmup 0 --repeats 1 --out_dir runs/two-level
```

对照 `runs/two-level/spec_bench_raw.csv` 中的 `baseline_greedy`、`spec_greedy` 和 `spec_two_level`。这套原型与根目录脚本的目标模型、验证逻辑和 CSV 字段不同，请在同一批次内比较。

> 两套入口都优先使用 CUDA，也可用 CPU。本地没有模型时需先联网下载。已有缓存时可追加 `--local_files_only` 和 `--cache_dir`，例如在 WSL 中使用 `--cache_dir /mnt/d/hf_cache/hub`。原型选中 `D:\hf_cache` 时会[自动离线](thesis/README.md#模型缓存)。每次重跑请换一个 `--out_dir`，同名 CSV 会被覆盖。

## 研究材料

[论文早期草稿](Thesis%20draft.md) · [结构报告](thesis/结构报告.md) · [分析报告](thesis/分析报告.md) · [早期分析性报告（PDF）](thesis/分析性报告.pdf)

这些材料记录了不同阶段的设计和实验。核对论文结果时，请使用上表链接的 `new_metrics_v2` 批次。
