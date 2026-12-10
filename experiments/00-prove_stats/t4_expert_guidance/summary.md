# Evolve T4 expert-guidance statistics

本文件由 `experiments/00-prove_stats/expert_guidance_stats.py` 于本次仓库整理时重新生成，不是补充包中缺失的原始统计输出。输入为本地保留的 guided DeepSeek-v4-pro run；完整机器可读结果见 `stats.json`。

Run: `experiments/02-design/LLM_expert_loop/sessions/deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify`; completed generations: 0–19.

E means a direct human-tag mutation. The ordinary group excludes initialization and consistency-only mutations. p/r require finite cost strictly below the reference parent; q/s use the stored learnability verdict.

| Metric | E successes/attempts | Ordinary successes/attempts | Difference |
|---|---:|---:|---:|
| p | 18/92 (19.57%) | 5/47 (10.64%) | +8.93 pp |
| r | 11/96 (11.46%) | 9/42 (21.43%) | -9.97 pp |
| q | 79/91 (86.81%) | 32/46 (69.57%) | +17.25 pp |
| s (= q) | 79/91 (86.81%) | 32/46 (69.57%) | +17.25 pp |

Actual expert selection share (mu_E); mu_0 and delta_mu are not recoverable from this run.

| Branch | Expert calls / all direct calls | mu_E |
|---|---:|---:|
| P | 92/152 | 60.53% |
| D-only | 96/153 | 62.75% |

Data notes:
- P extraction failures counted as p failures: 2; D extraction failures: 0.
- D outcomes recovered from evolve.log after individual files were overwritten: 10.
- P history blocks without matching surviving individual files: 4.
- Later incomplete direct calls excluded: 15.
- These are descriptive within-run contrasts, not causal estimates; expert tags also modify prompts.
