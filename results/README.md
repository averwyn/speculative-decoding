# 单级实验结果

[首页](../README.md) · [命令和指标定义](../docs/single-level.md) · [两级原型数据](../thesis/results/README.md)

## 论文第 4 章对应数据

四组 `rerun_pythia_*_new_metrics_v2` 记录的模型、提示词、采样参数、吞吐量和单步延迟比与论文第 4 章相符。下表从各组 `bench_summary.csv` 的 `prompt_id=ALL` 行读取。目标模型均为 Pythia 1.4B，吞吐量单位均为 tokens/s。

论文记录的实验环境为 Windows 10、RTX 3060 Laptop GPU 和 Python 3.12.6，推理库版本见[安装步骤](../README.md#快速开始)。每组使用 4 条提示词，每个配置在每条提示词上预热 1 次、正式运行 3 次，最多生成 128 个 token。每个 `ALL` 汇总值包含 12 次运行，不能再与分提示词行相加。

复核首页速度比时，先选择 `prompt_id=ALL` 和 `strategy=greedy`。分母取 `mode=baseline` 且 `baseline_impl=manual` 的 `tokens_per_s_mean`，分子取 `mode=speculative` 下该列的最大值。两个模式都有 `baseline_impl=manual` 的记录，筛选时需要同时指定 `mode`。

### 解码方式与草稿模型

每种策略分别在 `k = 1, 2, 4, 6, 8` 中按平均吞吐量选择最佳候选长度。括号内是该配置的 `k`，与 Top-k 采样阈值 50 含义不同。Top-p 阈值为 0.9，采样温度为 1.0。

| 草稿模型与 CSV | 贪心解码 | Top-k 采样 | Top-p 采样 | 草稿单步耗时 (ms) | 草稿 / 目标单步延迟比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [14M](Pythia/rerun_pythia_14m_1.4b_new_metrics_v2/bench_summary.csv) | 22.68 (4) | 15.01 (2) | 15.38 (2) | 11.47 | 0.267 |
| [31M](Pythia/rerun_pythia_31m_1.4b_new_metrics_v2/bench_summary.csv) | 32.60 (6) | 20.63 (2) | 21.34 (2) | 10.06 | 0.279 |
| [70M](Pythia/rerun_pythia_70m_1.4b_new_metrics_v2/bench_summary.csv) | 32.80 (6) | 21.42 (2) | 22.35 (2) | 8.95 | 0.278 |
| [160M](Pythia/rerun_pythia_160m_1.4b_new_metrics_v2/bench_summary.csv) | 28.35 (4) | 19.88 (2) | 20.78 (2) | 16.89 | 0.524 |

每组最高吞吐量均出现在贪心解码下。160M 在最佳配置下的接受率为 63.28%，高于 31M 的 44.96%，但它生成候选的单步耗时也更长，最终吞吐量更低。延迟比取各次单步延迟比的均值。

### 同一配置在不同提示词上的表现

固定贪心解码和 `k=8`，用 31M 向 1.4B 提议候选。速度比为推测解码吞吐量除以相同批次、相同提示词范围的手写基线吞吐量。

| 提示词范围 | n | 手写基线 | 推测解码 | 速度比 |
| --- | ---: | ---: | ---: | ---: |
| `draft_target_interaction` | 3 | 36.91 | 53.96 | 1.46× |
| 全部四条 `ALL` | 12 | 33.86 | 31.72 | 0.94× |

同一组合在机制说明这条提示词上能加速，汇总后仍低于基线。改为 `k=6` 时，整体吞吐量升至 32.60。继续增加到 `k=8`，草稿耗时占比从 40.33% 上升到 47.37%，吞吐量随之回落。[逐次记录](Pythia/rerun_pythia_31m_1.4b_new_metrics_v2/bench_raw.csv) · [汇总](Pythia/rerun_pythia_31m_1.4b_new_metrics_v2/bench_summary.csv)

## 其他批次

下表保留首轮 Windows 和 Linux 的结果，方便追溯历史实验。每个单元格中的两项分别是 **手写贪心基线 → 最佳贪心推测解码**，括号内是最佳 `k`。各批次单独计时，不能直接把跨批次差异归因于操作系统。

| 草稿模型 | Windows 首轮 | Linux |
| --- | ---: | ---: |
| 14M | [35.24 → 28.67 (4)](Pythia/pythia_14m_1.4b/bench_summary.csv) | [53.18 → 41.39 (6)](Pythia/pythia_14m_1.4b_linux/bench_summary.csv) |
| 31M | [33.99 → 31.66 (6)](Pythia/pythia_31m_1.4b/bench_summary.csv) | [55.47 → 48.39 (4)](Pythia/pythia_31m_1.4b_linux/bench_summary.csv) |
| 70M | [35.28 → 29.94 (6)](Pythia/pythia_70m_1.4b/bench_summary.csv) | [57.17 → 46.79 (4)](Pythia/pythia_70m_1.4b_linux/bench_summary.csv) |
| 160M | [34.81 → 26.44 (4)](Pythia/pythia_160m_1.4b/bench_summary.csv) | [52.76 → 38.53 (6)](Pythia/pythia_160m_1.4b_linux/bench_summary.csv) |

- [Qwen2.5](Qwen2.5/qwen_main/) 和 [GPT-2](Gpt2/) 是其他模型系列的对照。根目录 GPT-2 数据与 [毕业设计的 GPT-2 数据](../thesis/results/gpt2/) 使用不同程序和统计字段。
- [Pythia](Pythia/) 中不含 `new_metrics_v2` 的 `rerun_*` 目录保留早期复测。分析单步延迟前，先确认文件含有 `draft_decode_step_time` 和 `target_decode_step_time`。
- [Linux 最小测试](smoke_pythia_linux/) 与各 `smoke_*` 目录用于检查运行流程或单个指标。`smoke_strict_pythia_*` 只测试了 32 个 token、一次重复。
- [已有图表](plots/) 按原文件保存。核对具体数值时应使用对应批次的 CSV。

### 草稿量化短测

Windows、RTX 3060 Laptop GPU，160M → 1.4B，贪心解码，`k=4`，生成 32 个 token，每个配置仅运行一次。该组没有观察到量化带来的加速。

| 草稿权重 | 吞吐量 (tokens/s) | 草稿单步耗时 (ms) |
| --- | ---: | ---: |
| [未量化](smoke_quant_pythia_160m_1.4b_none/bench_summary.csv) | 20.29 | 16.98 |
| [8 bit](smoke_quant_pythia_160m_1.4b_8bit/bench_summary.csv) | 7.75 | 55.26 |
| [4 bit](smoke_quant_pythia_160m_1.4b_4bit/bench_summary.csv) | 12.64 | 31.57 |
