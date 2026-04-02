# 毕业设计项目说明

本项目用于实现和评估自回归大模型推理中的推测解码方法，当前已经覆盖：

- 单级模块化 `greedy` speculative decoding
- 支持 `temperature / top-k / top-p` 的采样版 speculative decoding
- 两级多层级异构 speculative decoding
- 多 prompt 实验、CSV 汇总、绘图和自动分析报告

项目定位不是“现成高性能推理框架”，而是“适合毕业设计写作与实验分析的可解释原型系统”。

## 1. 项目结构

核心文件如下：

- `src/baseline_generate.py`
  目标模型的基础生成示例
- `src/bench.py`
  token-by-token 微基准测试，关注 `prefill / ttft / tpot`
- `src/spec_decode.py`
  推测解码核心实现与命令行入口
- `src/run_bench.py`
  批量实验脚本，输出原始结果与汇总结果
- `src/make_plots.py`
  从 summary CSV 生成图表
- `src/analyze_results.py`
  从 summary CSV 自动生成实验分析 markdown
- `results/spec_bench_raw.csv`
  原始逐次运行结果
- `results/spec_bench_summary.csv`
  聚合后的实验汇总结果

## 2. 环境要求

推荐环境：

- Conda 环境：`torch`
- Python：建议 3.10

主要依赖：

- `torch`
- `transformers`
- `pandas`
- `matplotlib`

推荐缓存目录：

- `HF_HOME=D:\hf_cache`

可选镜像：

- `HF_ENDPOINT=https://hf-mirror.com`

如果模型已经下载到本地，建议实验时加上：

- `--local_files_only`

这样可以避免运行时再去访问 Hugging Face。

## 3. 当前已实现功能

### 3.1 解码算法

- 单级 `greedy` speculative decoding
- 单级采样版 speculative decoding
- 两级异构 speculative decoding
- 自适应 speculative 长度控制 `--adaptive_k`

### 3.2 两级实现优化

两级路径已经做过几轮工程优化，包括：

- 去掉外层对 `draft1` proposal 分布的重复 replay
- 当整段 proposal 被接受时，跳过 draft 全量 rebuild
- 为 reject 分支保留 proposal 过程中间 cache 快照
- 在部分安全场景下复用 level-1 persistent state

### 3.3 实验指标

当前系统会记录：

- 吞吐 `tokens_per_s`
- 总耗时 `elapsed`
- 接受率 `accept_rate`
- 每次 verify 平均接受 token 数 `avg_accept_per_verify`
- `draft / target` 调用次数
- `draft_time / verify_time / accept_time / rebuild_time`
- 分布差异指标 `TV / JS / KL`
- 两级统计
  - `level1_proposed_tokens`
  - `level1_accepted_tokens`
  - `level1_blocks_verified`
  - `level1_draft_time`
  - `level1_verify_time`
  - `level1_rebuild_time`
- 与 baseline 的输出一致性指标
  - `output_exact_match`
  - `output_prefix_match_len`
  - `output_prefix_match_ratio`
  - `output_token_jaccard`

## 4. 各模块详细使用说明

## 4.1 `src/baseline_generate.py`

作用：

- 快速验证目标模型基础生成是否正常
- 适合作为最简单的功能检查

运行方式：

```powershell
D:\MiniConda\envs\torch\python.exe src\baseline_generate.py
```

适用场景：

- 检查环境和模型是否可用
- 不需要复杂统计，只想先看模型是否能生成文本

## 4.2 `src/bench.py`

作用：

- 做 token 级别微基准测试
- 观察 `prefill`、`ttft`、`decode_total`、`tpot`

运行方式：

```powershell
D:\MiniConda\envs\torch\python.exe src\bench.py
```

适用场景：

- 分析“为什么 autoregressive 解码慢”
- 在论文里解释 prefill 和 decode 阶段差异

输出重点：

- `prefill(s)`
- `ttft(s)`
- `decode_total(s)`
- `tpot(ms/token)`
- `tokens/s`

## 4.3 `src/spec_decode.py`

作用：

- 项目最核心的解码入口
- 支持单级 greedy、采样版、两级 SD

### 4.3.1 单级 Greedy SD

使用命令：

```powershell
D:\MiniConda\envs\torch\python.exe src\spec_decode.py `
  --draft distilgpt2 `
  --target gpt2-medium `
  --k 4 `
  --max_new_tokens 32 `
  --prompt "Explain speculative decoding in simple terms:" `
  --local_files_only
```

关键参数：

- `--draft`
  草稿模型
- `--target`
  目标模型
- `--k`
  单次 speculative proposal 的长度
- `--max_new_tokens`
  最大生成长度
- `--prompt`
  输入 prompt
- `--local_files_only`
  只使用本地缓存模型

适用场景：

- 验证单级 SD 是否正确
- 观察接受率、分布差异和吞吐变化

### 4.3.2 采样版 SD

使用命令：

```powershell
D:\MiniConda\envs\torch\python.exe src\spec_decode.py `
  --draft gpt2 `
  --target gpt2-medium `
  --k 4 `
  --strategy sample `
  --temperature 0.8 `
  --top_k 50 `
  --top_p 0.9 `
  --max_new_tokens 32 `
  --prompt "Explain speculative decoding in simple terms:" `
  --local_files_only
```

采样相关参数：

- `--strategy sample`
  启用采样模式
- `--temperature`
  温度
- `--top_k`
  top-k 截断
- `--top_p`
  nucleus sampling 阈值

适用场景：

- 实现分析报告中“支持 top-k / top-p 的采样版 SD”
- 比较采样条件下的分布一致性和输出接近度

### 4.3.3 两级 SD

使用命令：

```powershell
D:\MiniConda\envs\torch\python.exe src\spec_decode.py `
  --draft gpt2 `
  --draft2 distilgpt2 `
  --target gpt2-medium `
  --k 4 `
  --k2 2 `
  --max_new_tokens 32 `
  --prompt "Explain speculative decoding in simple terms:" `
  --local_files_only
```

两级参数：

- `--draft`
  第一层 draft
- `--draft2`
  第二层更小的 draft
- `--k`
  外层 proposal 长度
- `--k2`
  内层 proposal 长度

适用场景：

- 实现分析报告中的“两级多层级异构 SD”
- 观察内层链路和外层链路各自的时间开销

### 4.3.4 自适应 k

使用命令：

```powershell
D:\MiniConda\envs\torch\python.exe src\spec_decode.py `
  --draft gpt2 `
  --target gpt2-medium `
  --k 4 `
  --adaptive_k `
  --adaptive_min_k 1 `
  --adaptive_max_k 8 `
  --adaptive_up_threshold 0.8 `
  --adaptive_down_threshold 0.4 `
  --local_files_only
```

意义：

- 当接受率较高时增大 `k`
- 当接受率较低时减小 `k`
- 便于做固定 `k` 与动态 `k` 的对比实验

## 4.4 `src/run_bench.py`

作用：

- 批量运行 baseline、单级 SD、两级 SD
- 输出 raw CSV 和 summary CSV
- 支持多 prompt 实验

### 4.4.1 单 prompt 基础实验

```powershell
D:\MiniConda\envs\torch\python.exe src\run_bench.py `
  --baseline_target gpt2-medium `
  --draft gpt2 `
  --target gpt2-medium `
  --ks 4,8 `
  --repeats 3 `
  --warmup 1 `
  --max_new_tokens 64 `
  --prompt "Explain speculative decoding in simple terms:" `
  --local_files_only
```

### 4.4.2 两级实验

```powershell
D:\MiniConda\envs\torch\python.exe src\run_bench.py `
  --baseline_target gpt2-medium `
  --draft gpt2 `
  --draft2 distilgpt2 `
  --target gpt2-medium `
  --ks 4,8 `
  --k2s 2,4 `
  --repeats 3 `
  --warmup 1 `
  --max_new_tokens 64 `
  --prompt "Explain speculative decoding in simple terms:" `
  --local_files_only
```

### 4.4.3 采样实验

```powershell
D:\MiniConda\envs\torch\python.exe src\run_bench.py `
  --baseline_target gpt2-medium `
  --draft gpt2 `
  --target gpt2-medium `
  --ks 4,8 `
  --repeats 3 `
  --warmup 1 `
  --max_new_tokens 64 `
  --prompt "Explain speculative decoding in simple terms:" `
  --strategy sample `
  --temperature 0.8 `
  --top_p 0.9 `
  --local_files_only
```

### 4.4.4 多 Prompt 实验

预设 prompt：

```powershell
D:\MiniConda\envs\torch\python.exe src\run_bench.py `
  --baseline_target gpt2 `
  --draft distilgpt2 `
  --target gpt2 `
  --ks 2 `
  --prompt_preset thesis_small `
  --repeats 3 `
  --warmup 1 `
  --local_files_only
```

自定义 prompt 文件：

```powershell
D:\MiniConda\envs\torch\python.exe src\run_bench.py `
  --baseline_target gpt2 `
  --draft distilgpt2 `
  --target gpt2 `
  --ks 2 `
  --prompt_file prompts.txt `
  --repeats 3 `
  --warmup 1 `
  --local_files_only
```

`prompts.txt` 格式支持：

- 每行一个 prompt
- 或 `prompt_id<TAB>prompt内容`

输出说明：

- `results/spec_bench_raw.csv`
  每次运行一行
- `results/spec_bench_summary.csv`
  聚合结果
- `prompt_id=ALL`
  表示所有 prompt 聚合后的结果，适合画图和论文表格

## 4.5 `src/make_plots.py`

作用：

- 从 `spec_bench_summary.csv` 生成图表

Greedy：

```powershell
D:\MiniConda\envs\torch\python.exe src\make_plots.py `
  --strategy greedy `
  --target gpt2-medium `
  --draft gpt2 `
  --prompt_id ALL
```

Sampling：

```powershell
D:\MiniConda\envs\torch\python.exe src\make_plots.py `
  --strategy sample `
  --target gpt2-medium `
  --draft gpt2 `
  --prompt_id ALL
```

常见图包括：

- `throughput_vs_k_*.png`
- `accept_rate_vs_k_*.png`
- `distribution_tv_vs_k_*.png`
- `two_level_throughput_*.png`
- `two_level_accept_rate_*.png`

## 4.6 `src/analyze_results.py`

作用：

- 从 summary CSV 自动生成实验分析文档
- 适合作为论文实验章节初稿的基础材料

使用命令：

```powershell
D:\MiniConda\envs\torch\python.exe src\analyze_results.py `
  --summary results\spec_bench_summary.csv `
  --target gpt2-medium `
  --strategy greedy `
  --prompt_id ALL
```

输出文件示例：

- `results/analysis_gpt2_greedy_ALL.md`

文档内容包括：

- 总体结论
- 单级 SD 结果表
- 采样一致性分析
- 两级 SD 结果表
- 面向论文的结论与下一步建议

## 5. 推荐实验流程

如果你要完整复现一轮实验，推荐顺序如下：

1. 先跑 `baseline_generate.py` 或 `bench.py`
   目的：确认模型和环境都正常
2. 再跑 `spec_decode.py`
   目的：确认单个配置功能正确
3. 再跑 `run_bench.py`
   目的：批量导出 raw 和 summary
4. 再跑 `make_plots.py`
   目的：生成图表
5. 最后跑 `analyze_results.py`
   目的：自动生成实验分析文档

## 6. 当前实验观察

在当前小规模 GPT-2 系列实验中，已经观察到：

- 单级 SD 功能正确，但很多模型配对下接受率偏低
- 采样版 SD 功能正确，且可以输出分布差异与一致性指标
- 两级 SD 已经能够稳定运行，并记录 level-1 的详细统计
- 两级实现经过多轮优化后，重复 replay 和部分全量 rebuild 已被削减
- 但在小模型和低接受率条件下，系统开销仍可能掩盖吞吐收益

这说明当前代码库非常适合作为毕业设计中的：

- 正确性验证平台
- 实验分析平台
- 消融实验平台

## 7. 两级优化总结

两级实现已经做过以下工程优化：

- 去掉外层对 `draft1` proposal 分布的重复 replay
- 当整段 proposal 被接受时，跳过 draft 全量 rebuild
- 为 reject 分支保留 proposal 中间 cache 快照
- 在安全场景下复用 level-1 persistent state

当前结论：

- 实现已经是模块化、可解释、可测量的版本
- `level1_draft_time / level1_verify_time / level1_rebuild_time` 已能帮助定位瓶颈
- 当前瓶颈更多来自接受率不足和框架开销，而不是代码逻辑错误

## 8. 使用建议

- 如果只验证功能，优先用短 prompt、短输出长度
- 如果做论文实验，建议至少 `repeats=3`
- 如果只比较趋势，优先看 `summary.csv` 中 `prompt_id=ALL`
- 如果要分析异常样本，回到单个 `prompt_id` 看 per-prompt 行
- 如果模型已经下载，优先加 `--local_files_only`

## 9. 项目定位总结

当前项目最适合被理解为：

- 一个正确的推测解码原型系统
- 一个支持毕业设计实验和分析的研究型代码库
- 一个可以继续扩展到更多模型配对、更多层级和更复杂指标的基础框架

## 10. SmolLM2 推荐配置

如果本地已经在 `D:\hf_cache` 下载好以下模型：

- `HuggingFaceTB/SmolLM2-135M`
- `HuggingFaceTB/SmolLM2-360M`
- `HuggingFaceTB/SmolLM2-1.7B`

那么做推测解码实验时，通常比 `gpt2` 系列更适合的配对是：

- 单级 speculative decoding：`SmolLM2-360M -> SmolLM2-1.7B`
- 两级 speculative decoding：`SmolLM2-135M -> SmolLM2-360M -> SmolLM2-1.7B`

原因是这三个模型来自同一系列，tokenizer、分布和模型风格更一致，通常更容易获得更合理的 acceptance rate。

单级运行示例：

```powershell
D:\MiniConda\envs\torch\python.exe src\spec_decode.py `
  --cache_dir D:\hf_cache `
  --local_files_only `
  --draft HuggingFaceTB/SmolLM2-360M `
  --target HuggingFaceTB/SmolLM2-1.7B `
  --k 8 `
  --max_new_tokens 32 `
  --prompt "Explain speculative decoding in simple terms:"
```

两级运行示例：

```powershell
D:\MiniConda\envs\torch\python.exe src\spec_decode.py `
  --cache_dir D:\hf_cache `
  --local_files_only `
  --draft2 HuggingFaceTB/SmolLM2-135M `
  --draft HuggingFaceTB/SmolLM2-360M `
  --target HuggingFaceTB/SmolLM2-1.7B `
  --k 8 `
  --k2 4 `
  --max_new_tokens 32 `
  --prompt "Explain speculative decoding in simple terms:"
```

批量 benchmark 示例：

```powershell
D:\MiniConda\envs\torch\python.exe src\run_bench.py `
  --cache_dir D:\hf_cache `
  --local_files_only `
  --baseline_target HuggingFaceTB/SmolLM2-1.7B `
  --draft HuggingFaceTB/SmolLM2-360M `
  --draft2 HuggingFaceTB/SmolLM2-135M `
  --target HuggingFaceTB/SmolLM2-1.7B `
  --ks 4,8,16 `
  --k2s 2,4 `
  --repeats 3 `
  --warmup 1
```
