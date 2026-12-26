# 两级推测解码原型

[项目首页](../README.md) · [原型实验记录](results/README.md) · [单级 Pythia 实验](../docs/single-level.md)

这里保留毕业设计早期的 GPT-2 和 SmolLM2 实现。最小的模型提出候选，中间模型先验证并补足一段草稿，最后由目标模型验证。可以在同一批提示词上比较目标模型单独生成、单级推测解码和两级推测解码。

> **结果限制**　已保存的 8 条贪心推测解码记录均未与各自基线完全匹配。这个原型适合检查验证流程和开销。论文第 4 章的主要对照实验使用[根目录的单级实现](../spec_decode.py)。

## 运行对照实验

以下命令都在仓库根目录执行，环境安装见[快速开始](../README.md#快速开始)。[run_bench.py](src/run_bench.py) 默认运行基线和单级解码。显式传入 `--draft2` 后，脚本会追加两级实验。

| 模型系列 | 提出候选 `--draft2` | 初验 `--draft` | 终验 `--target` |
| --- | --- | --- | --- |
| GPT-2 | `distilgpt2` | `gpt2` | `gpt2-medium` |
| SmolLM2 | `HuggingFaceTB/SmolLM2-135M` | `HuggingFaceTB/SmolLM2-360M` | `HuggingFaceTB/SmolLM2-1.7B` |

表中按历史 CSV 的角色排列模型。[预设](src/spec_decode.py#L19)中的两个草稿模型顺序与历史数据相反，因此下列命令显式指定了两者。单级对照只用 `--draft` 向 `--target` 提议候选，基线默认与终验使用同一个目标模型。

### GPT-2 贪心解码

```shell
python thesis/src/run_bench.py --model_preset gpt2 --draft gpt2 --draft2 distilgpt2 --strategy greedy --ks 4 --k2s 2 --max_new_tokens 16 --warmup 0 --repeats 1 --out_dir runs/two-level
```

### SmolLM2 采样

```shell
python thesis/src/run_bench.py --model_preset smollm2 --draft HuggingFaceTB/SmolLM2-360M --draft2 HuggingFaceTB/SmolLM2-135M --strategy sample --temperature 0.8 --top_k 50 --top_p 0.9 --ks 4,8 --k2s 2,4 --max_new_tokens 16 --warmup 0 --repeats 1 --out_dir runs/smollm2-sample
```

- `--ks` 指定每次交给最终目标模型的最大候选长度。`--k2s` 指定内层小模型每轮提议的长度。两级实验会运行两张列表的所有组合。
- `--adaptive_k` 根据上一轮接受率调整候选长度。默认接受率至少为 0.8 时加一，至多为 0.4 时减一，范围为 1 至 16。两级流程在[内层生成](src/spec_decode.py#L748)中调整，外层上限仍由 `--ks` 指定。
- `--prompt_preset default` 只有一条提示词。`--prompt_preset thesis_small` 包含四条。`--prompt_file` 优先级最高，接受 UTF-8 文件，每行一条提示词，可在行首加 ID 和制表符。
- 只需查看一次生成文本时，可直接运行 [spec_decode.py](src/spec_decode.py)。使用单值参数 `--k` 和 `--k2`，省略批量测试的 `--warmup`、`--repeats` 和 `--out_dir`。

## 查看结果

`spec_bench_raw.csv` 每行对应一次正式运行。`spec_bench_summary.csv` 同时列出每条提示词和整体 `ALL` 的统计值。重跑时请换一个输出目录，保留上一批数据。

| 关注点 | 字段 |
| --- | --- |
| 端到端速度 | `new_tokens`、`elapsed`（秒）、`tokens_per_s` |
| 验证效果 | `accept_rate`、`avg_accept_per_verify`、`blocks_verified` |
| 两级开销 | `level1_*` 记录内层生成、验证和状态恢复的统计。外层观察 `verify_time` 和 `rebuild_time`。两级模式的 `draft_time` 不含内层提议耗时 |
| 分布差异 | `distribution_tv_mean`、`distribution_js_mean`、`distribution_kl_mean` 分别描述总变差距离、JS 散度和 KL 散度 |
| 输出一致性 | `output_exact_match` 比较完整文本。前缀匹配长度、前缀比例和 token 集合的 Jaccard 相似度也包含输入提示词，不能直接当成续写部分的匹配率 |

为上面的 GPT-2 短测[绘图](src/make_plots.py)并[生成分析](src/analyze_results.py)时，明确指定刚刚得到的汇总文件和对应的模型角色。

```shell
python thesis/src/make_plots.py --series gpt2 --draft gpt2 --draft2 distilgpt2 --strategy greedy --summary runs/two-level/spec_bench_summary.csv --out_dir runs/two-level/plots
python thesis/src/analyze_results.py --series gpt2 --strategy greedy --summary runs/two-level/spec_bench_summary.csv --out runs/two-level/analysis.md
```

### 如何排查贪心输出差异

首先检查[输出比较函数](src/run_bench.py#L140)和[原型验证位置](src/spec_decode.py#L431)。原型用 `verify_logits[i]` 检验第 `i` 个候选，该位置已读入当前候选。作为对照，[根目录的实现](../spec_decode.py#L245-L248)用前缀末尾的预测检验首个候选，之后用前一位置的预测检验当前候选。复用原型前应先逐 token 核对贪心输出，再比较速度。采样策略还需单独验证输出分布。

## 模型缓存

[缓存查找函数](src/spec_decode.py#L49)依次检查 `--cache_dir`、`HF_HOME`（优先使用已有的 `hub` 子目录）和已有的 `D:\hf_cache`，最后交给模型库处理。

- 选中的路径恰好是 `D:\hf_cache` 时，原型会自动开启离线模式。首次下载可指定其他目录，例如 `--cache_dir D:\hf_cache\hub`，并省略 `--local_files_only`。
- WSL 复用已有模型时可追加 `--cache_dir /mnt/d/hf_cache/hub --local_files_only`。
- [bench.py](src/bench.py) 和 [baseline_generate.py](src/baseline_generate.py) 是早期离线脚本，固定读取 `D:\hf_cache`。跨平台实验请使用上面的 `run_bench.py`。

## 阶段报告

[结构报告](结构报告.md) · [分析报告](分析报告.md) · [分析性报告（PDF）](分析性报告.pdf)
