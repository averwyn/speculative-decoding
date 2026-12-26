# 单级推测解码

[仓库首页](../README.md) · [历史结果](../results/README.md) · [两级原型](../thesis/README.md)

以下命令均从仓库根目录运行。先按首页安装依赖。根目录脚本共用 [common.py](../common.py) 中的模型预设、缓存查找和分词器检查。

## 选模型

| `--model_pair` | 草稿模型 | 目标模型 |
| --- | --- | --- |
| `qwen_main`（默认配对） | `Qwen/Qwen2.5-0.5B` | `Qwen/Qwen2.5-1.5B` |
| `distilgpt2_gpt2` | `distilgpt2` | `gpt2` |
| `gpt2_gpt2_medium` | `gpt2` | `gpt2-medium` |
| `pythia_14m_1.4b` | `EleutherAI/pythia-14m` | `EleutherAI/pythia-1.4b` |
| `pythia_31m_1.4b` | `EleutherAI/pythia-31m` | `EleutherAI/pythia-1.4b` |
| `pythia_70m_1.4b` | `EleutherAI/pythia-70m` | `EleutherAI/pythia-1.4b` |
| `pythia_160m_1.4b` | `EleutherAI/pythia-160m` | `EleutherAI/pythia-1.4b` |
| `pythia_410m_1.4b` | `EleutherAI/pythia-410m` | `EleutherAI/pythia-1.4b` |

两个模型共用目标模型的分词器。需要显式指定模型时，省略 `--model_pair`，改用 `--draft distilgpt2 --target gpt2`。指定预设会覆盖手动填写的模型名。410M 是可选预设，未列入已保存的四组 Pythia 对照。

## 选择入口

### 只运行目标模型

[baseline_generate.py](../baseline_generate.py) 中的 `hf` 调用 Transformers 的 `generate()`，`manual` 逐 token 调用目标模型。比较吞吐量时请注明基线实现。

```shell
python baseline_generate.py --model_pair distilgpt2_gpt2 --impl hf --max_new_tokens 16
python baseline_generate.py --model_pair distilgpt2_gpt2 --impl manual --max_new_tokens 16
```

### 改变每轮候选长度

[run_experiment.py](../run_experiment.py) 在同一条提示词上依次运行多个 `k`，输出 `single_level_speculative_results.csv`。它只运行推测解码。

```shell
python run_experiment.py --model_pair pythia_31m_1.4b --strategy greedy --ks 2,4,6,8 --out_dir runs/pythia-sweep
```

### 运行完整对照

[run_bench.py](../run_bench.py) 会在同一批提示词上运行基线和推测解码。每个配置先预热 1 次，再保留 3 次测量。每条提示词最多生成 128 个 token。

```shell
python run_bench.py --model_pair pythia_31m_1.4b --prompt_preset analysis --strategies greedy,top_k,top_p --ks 1,2,4,6,8 --max_new_tokens 128 --warmup 1 --repeats 3 --out_dir runs/pythia-31m
```

- 复现四组 Pythia 配置时，将 `--model_pair` 中的 `31m` 依次换成 `14m`、`70m` 和 `160m`，并相应修改输出目录。每组会留下 252 条正式运行记录，包含两种基线和五种候选长度在三种解码策略下的结果。
- `--baseline_impls hf,manual` 是默认基线组合。只比较手写基线时可传 `--baseline_impls manual`。
- `--prompt_preset analysis` 包括概念解释、采样策略对比、草稿与目标模型交互、低接受率原因四条提示词。完整文本见 [PROMPT_PRESETS](../run_bench.py#L27-L37)。
- 自定义输入按 `--prompt_file`、`--prompt_preset`、`--prompt` 的顺序选择。UTF-8 文件每行可写一条提示词，或用制表符分隔 ID 和正文。
- `--draft_quantization 8bit` 或 `4bit` 只量化草稿模型，需 CUDA 和额外安装的 `bitsandbytes`。默认值为 `none`。
- 比较模型时在同一块 GPU 上依次运行，并为每个批次指定独立的 `--out_dir`。同步记录设备、依赖版本和命令，CSV 不包含所有运行条件。

### 从现有 CSV 绘图

[make_plots.py](../make_plots.py) 可直接读取仓库里的汇总文件，无需下载模型。`--prompt_id ALL` 查看总体结果，也可改为某个提示词 ID。

```shell
python make_plots.py --summary results/Pythia/rerun_pythia_31m_1.4b_new_metrics_v2/bench_summary.csv --prompt_id ALL --out_dir runs/plots
```

默认生成吞吐量、接受率及基线吞吐量图。跨模型的 `--plot_*` 选项另需 `--synced_root` 下以 `_synced` 结尾的子目录，普通结果目录请用 `--summary`。

## 缓存与离线运行

1. `--cache_dir` 优先。Windows 可指定 `D:\hf_cache`，WSL 复用同一份缓存时通常指定 `/mnt/d/hf_cache/hub`。
2. 未显式指定时先查看 `HF_HOME`，优先取已有的 `hub` 子目录。若未设置 `HF_HOME`，再检查 `HUGGINGFACE_HUB_CACHE` 指向的已有目录。
3. Windows 接着检查 `D:\hf_cache`。两个平台随后依次查找 `~/.cache/huggingface/hub` 和 `~/.cache/huggingface`。找不到时交由模型库处理。

首次下载时省略 `--local_files_only`。离线运行需本地已有两个模型和目标分词器。用下面的命令检查 PyTorch 识别到的设备。

```shell
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 阅读结果

`bench_raw.csv` 每行是一次运行。`bench_summary.csv` 分别按提示词和 `ALL` 汇总，`n` 是参与该行计算的运行次数。`*_mean` 和 `*_std` 分别为均值和总体标准差。`ALL` 已包含各提示词的原始记录，不能与分提示词行再次平均。

| 要检查的量 | 对应字段及读法 |
| --- | --- |
| 配置是否一致 | 对齐 `prompt_id`、`mode`、`baseline_impl`、`draft_model`、`target_model`、`strategy`、`candidate_length_k`、`top_k`、`top_p`、`temperature` |
| 工作量 | `prompt_chars` 是输入字符数，`generated_tokens` 是实际生成的 token 数 |
| 端到端速度 | `tokens_per_s = generated_tokens / total_generation_time`。耗时单位为秒。汇总记录的是逐次吞吐量的平均值 |
| 草稿接受率 | `acceptance_rate = accepted_tokens / proposed_tokens`。`top1_match_rate` 记录与目标模型首选 token 的匹配情况 |
| 一轮能接受多少 | `avg_accepted_prefix_length` 表示每轮验证接受的连续前缀长度。`verify_rounds` 统计验证轮数，`rejection_events` 统计发生拒绝的轮数 |
| 草稿成本 | `accepted_tokens_per_draft_second = accepted_tokens / draft_time` |
| 时间花在哪里 | `draft_time`、`verify_time`、`rebuild_time` 分别测量草稿提议、目标验证、状态恢复与推进。对应的 `*_time_ratio` 以总生成耗时为分母 |
| 模型单步延迟 | `draft_target_latency_ratio = draft_decode_step_time / target_decode_step_time`。当前脚本在每条提示词开始前单独测量已有 KV 缓存上的单 token 解码耗时 |

[解码实现](../spec_decode.py) 逐轮验证候选。贪心路径直接取最大值，top-k 路径在截断后的候选集内归一化。发生拒绝时将 KV 缓存裁剪到已接受前缀，再用纠正 token 推进状态。达到生成长度上限后无需为下一轮准备缓存。

历史 CSV 的字段随版本变化。早期延迟比缺少单步实测字段，不能直接与新口径混用。`output_exact_match`、`output_prefix_match_len` 和 `output_prefix_match_ratio` 只在部分历史文件和毕业设计原型中保留。详见[批次说明](../results/README.md)。
