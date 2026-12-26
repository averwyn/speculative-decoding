# GPT-2 与 SmolLM2 原型实验记录

[原型运行指南](../README.md) · [单级 Pythia 结果](../../results/README.md) · [项目首页](../../README.md)

三个批次都只用了 `explain_sd` 一条提示词，每次生成 16 个 token，每个配置仅运行一次。以下列出三个批次共有的配置，方便在同一行内比较。单级用 `k=4`，两级用 `k=4`、`k2=2`，速度单位为 tokens/s。

| 目标模型 | 策略 | 自回归基线 | 单级 | 两级 | 原始记录与汇总 |
| --- | --- | ---: | ---: | ---: | --- |
| GPT-2 Medium | 贪心 | 16.83 | 6.24 | 4.98 | [逐次](gpt2/spec_bench_raw.csv) · [汇总](gpt2/spec_bench_summary.csv) |
| SmolLM2 1.7B | 贪心 | 10.37 | 1.59 | 0.81 | [逐次](smollm2/spec_bench_raw.csv) · [汇总](smollm2/spec_bench_summary.csv) |
| SmolLM2 1.7B | 采样 | 10.91 | 2.82 | 0.79 | [逐次](smollm2_sample/spec_bench_raw.csv) · [汇总](smollm2_sample/spec_bench_summary.csv) |

在这些短测中，两级解码的吞吐量均低于单级和自回归基线。SmolLM2 两组还记录了 `k=8` 和 `k2=4` 等配置。采样批次同时使用 `temperature=0.8`、`top_k=50` 和 `top_p=0.9`，与主实验中独立比较 Top-k 和 Top-p 的设置不同。

## 输出核对

GPT-2 的 2 条和 SmolLM2 的 6 条贪心推测解码记录均为 `output_exact_match=0`。这些数据表明输出与对应基线存在差异。仅凭速度和接受率，无法认定原型保持了目标模型的贪心输出。[查看验证逻辑和排查方法](../README.md#如何排查贪心输出差异)

采样模式下，单次输出不同无法判定两种方法的概率分布是否一致。CSV 中的分布距离衡量候选验证时两个模型的预测差异。

## 逐批分析

- [GPT-2 贪心](gpt2/analysis_gpt2_greedy_ALL.md) · [图表目录](gpt2/)
- [SmolLM2 贪心](smollm2/analysis_HuggingFaceTB_SmolLM2-1.7B_greedy_ALL.md) · [图表目录](smollm2/)
- [SmolLM2 采样](smollm2_sample/analysis_HuggingFaceTB_SmolLM2-1.7B_sample_ALL.md) · [图表目录](smollm2_sample/)

图表按原批次保留。GPT-2 目录中另有采样图，现存 CSV 只含贪心记录，因此上表未列出 GPT-2 采样数据。
