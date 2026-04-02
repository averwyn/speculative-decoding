## Results Layout

- `results/gpt2/`
  Current GPT-2 family experiment outputs, including CSV summaries, analysis notes, and plots.
- `results/smollm2/`
  Recommended location for SmolLM2 experiment outputs.

Suggested usage:

```powershell
D:\MiniConda\envs\torch\python.exe src\run_bench.py --out_dir results\gpt2
D:\MiniConda\envs\torch\python.exe src\run_bench.py --out_dir results\smollm2
```

Likewise, use the matching `--summary` and `--out_dir` paths for `make_plots.py` and `analyze_results.py`.
