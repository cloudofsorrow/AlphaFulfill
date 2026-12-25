# 12 月补充实验归档

## 算法运行

- **Astra 主干 + DeepSeek V4 Pro 专家。** 保存 g000–g019 的逐代训练统计、三个审核点的意见与回执、最终个体 #513 的代码和评估。[运行报告](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/sessions/astra-deepseek-001/RESULTS.md) · [逐代训练统计](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/runs/astra-deepseek-001/generation_history.json) · [审核记录](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/sessions/astra-deepseek-001/rounds)
- **Codex Minimal g10 存档。** 保存提示、任务、独立评估环境、33 个候选的逐实例评估和最终策略。任务用业务情境表达在线效率要求，未设置每单耗时门槛。原版 g07 的候选快照随逐代曲线附存，供图中 Codex 轨迹重放。[Minimal 工作区](../../01-capability/E-autonomous-agent-baseline/codex-context-minimal-001)

## 测试结果

| 实验 | 发布内容 |
| --- | --- |
| 历史补充主表（High 78／Max 260） | [历史表](E1_main_table/tables/main_table_appended_78_260.md) · [逐轨迹 CSV](E1_main_table/raw/main_table_appended_seed_results.csv) · [评估与校验代码](E1_main_table/replay) |
| 新版运营主表与四档补充主表（High 120／Max 600） | [运营主表 CSV](E1_main_table/tables/main_table.csv) · [四档补充主表](E1_main_table/tables/main_table_appended.md) · [运营逐轨迹 CSV](E1_main_table/raw/scale120_600_operating_seed_results.csv) · [补充逐轨迹 CSV](E1_main_table/raw/scale120_600_supplement_seed_results.csv) · [复现说明](E1_main_table/replay/SCALE_120_600.md) |
| Basic／High／Max 种群压力测试 | [节点汇总](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/scale-5x10-population/node_summary.csv) · [逐轨迹 CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/scale-5x10-population/tests.csv) · [评估脚本](../../02-design/LLM_expert_loop/complexity_stress_population.py) |
| 五维单因素压力测试 | [最终合图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/one-factor-5x10-v2/cost_and_runtime.svg) · [档位汇总](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/one-factor-5x10-v2/scenario_summary.csv) · [逐轨迹 CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/one-factor-5x10-v2/tests.csv) · [评估](../../02-design/LLM_expert_loop/complexity_one_factor.py) · [在线计时](../../02-design/LLM_expert_loop/measure_one_factor_dispatch.py) |
| 主干 API 用量 | [分阶段汇总](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/generator_usage_summary.csv) · [逐代 CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/generator_usage_by_generation.csv) · [逐调用用量](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/generator_usage_calls.jsonl) · [汇总脚本](../../02-design/LLM_expert_loop/summarize_expert_generator_usage.py) |
| 主表 Basic 逐代全种群复测（Codex 原版 g07 存档） | [最终两线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-main-table/population_regret_reciprocal_experts.svg) · [最终四线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-main-table/population_regret_four_runs.svg) · [逐代最优](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-main-table/generation_best_regret.csv) · [个体审核](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-main-table/candidate_regret_audit.csv) · [逐 seed CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-main-table/seed_results.csv) |
| 真实地理场景 | [三套全规模实例与人口、经纬度数据](../../../static/data/real_fulfillment_instances) · [地理来源附表](../../../static/data/real_fulfillment_instances/four_fulfillment_instances.md) |

种群压力测试的 CSV 含 13,350 条成员记录，对应 10,350 个不同的策略、实例和 seed 组合。逐代曲线对每代已归档的所有个体使用相同的 Basic 实例和 10 个到货 seeds。600 个成员有完整结果，3 个历史 Human 线成员回放失败。每代点是按测试集选出的最低 Regret，主表各行是固定策略的结果。五维压力测试的运行时间是每次在线 Dispatch 调用的平均毫秒数。

API 日志摘录保留供应商返回的 token 字段、成功状态和重试计数。推理 token 是输出 token 的子项。缺失用量的调用仍计入调用数。历史协议保留了记录时的文件路径和哈希。

## Codex 续跑与规模回放

续跑采用 `patience=3`。完成 g15 后，从 g16 开始累计连续未改进批次。Minimal 在 g22 停止，保存 54 个候选，按训练成本选出 g19。原版在 g29 停止，保存 63 个候选，按训练成本选出 g26。所有训练使用各自原有的 Basic 20 实例、seed 111 和候选级 600 秒评估上限。

- Minimal 从 g10 起续跑，g20–g22 连续未改进。[任务、逐候选记录与最终策略](../../01-capability/E-autonomous-agent-baseline/codex-context-minimal-patience3-001) · [最终报告](../../01-capability/E-autonomous-agent-baseline/codex-context-minimal-patience3-001/final/REPORT.md)
- 原版从 g07 起续跑，g27–g29 连续未改进。[任务、逐候选记录与最终策略](../../01-capability/E-autonomous-agent-baseline/codex-original-patience3-001) · [最终报告](../../01-capability/E-autonomous-agent-baseline/codex-original-patience3-001/final/REPORT.md)

每档用 5 个测试实例与同一组 10 个配对到货 seeds。当代点取完整候选的最低平均 `Cost / DLP`，图中 Codex 横轴从 0 开始，对应第一批 g01。其余三条线分别为 Astra 主干 + DeepSeek 专家、DeepSeek 主干 + Astra High 专家和 DeepSeek 主干 + Human 专家。

| Codex 轨迹 | 测试集 | 最终图与逐条证据 | Codex 测试最低点 | 末代均值 |
| --- | --- | --- | --- | ---: |
| Minimal 至 g22 | Basic | [四线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/basic/population_regret_four_runs.svg) · [两线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/basic/population_regret_reciprocal_experts.svg) · [逐代 CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/basic/generation_best_regret.csv) · [逐 seed CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/basic/seed_results.csv) | g18 · 1.002947 | 1.002971 |
| Minimal 至 g22 | High · 120 组合 | [四线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/high/population_regret_four_runs.svg) · [两线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/high/population_regret_reciprocal_experts.svg) · [逐代 CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/high/generation_best_regret.csv) · [逐 seed CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/high/seed_results.csv) | g15 · 1.005300 | 1.005361 |
| Minimal 至 g22 | Max · 600 组合 | [四线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/max/population_regret_four_runs.svg) · [两线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/max/population_regret_reciprocal_experts.svg) · [逐代 CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/max/generation_best_regret.csv) · [逐 seed CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/max/seed_results.csv) | g08 · 1.009033 | 1.009926 |
| 原版至 g29 | Basic | [四线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-original-codex/population_regret_four_runs.svg) · [逐代 CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-original-codex/generation_best_regret.csv) · [逐 seed CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-original-codex/seed_results.csv) | g22 · 1.002706 | 1.002757 |

Minimal 每档均有 2,700 条完整 Codex 测试轨迹。原版在 Basic 有 3,150 条，其中 g01–g07 的 1,000 条与此前发布的同面板记录逐条一致。其余三条线在 Basic、High、Max 各有 3、3、6 个种群成员未通过回放，记录在各档的 `candidate_regret_audit.csv`。测试最低点用来展示轨迹，训练阶段提交的策略按训练分数选出。

[High／Max 实例目录](../../../static/data/instances/scale-5x10)保留两版实例。原名指向 120／600 组合的新面板，`_old` 目录保存 78／260 组合的历史输入及原始文件哈希。重建时沿原采样序列扩充订单目录，保留城市、仓库、SKU 数、距离、运费和需求区权重，按原库存规则重算库存数量。两版补充主表均沿用原版 Codex g07、Minimal g10 的策略快照。

回放代码见 [Minimal 三档回放](../../02-design/LLM_expert_loop/replay_expanded_populations.py)、[原版 Basic 回放](../../02-design/LLM_expert_loop/replay_original_codex_basic.py)和[最终绘图脚本](../../02-design/LLM_expert_loop/plot_population_main_table.py)。在仓库根目录用同一 Python 环境运行时，可用 `--output` 写入新目录，例如：

```bash
loop=experiments/02-design/LLM_expert_loop
python "$loop/replay_original_codex_basic.py" --output /tmp/alphafill-original-basic
python "$loop/replay_expanded_populations.py" basic --output /tmp/alphafill-minimal-replay
```

## 校验

在仓库根目录用仓库的 Python 环境执行以下命令。绘图输出目录可任意指定。

```bash
python experiments/results/v7_679_paper/E1_main_table/replay/publish_table.py --verify-archive
python -m pytest -q experiments/02-design/LLM_expert_loop/reverse_astra_deepseek-001/tests/test_experiment.py
python experiments/02-design/LLM_expert_loop/plot_population_main_table.py --output /tmp/alphafill-population-figures
python experiments/02-design/LLM_expert_loop/summarize_expert_generator_usage.py \
  --calls experiments/02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/generator_usage_calls.jsonl \
  --output /tmp/alphafill-token-audit
```

本次在干净的暂存区副本中进行了以下校验。

- Astra 离线契约和小规模进化集成测试通过 9 项。
- 补充主表的 2,400 条记录中有 2,150 条完整轨迹，覆盖 200 组配对到货流。逐条复核 DLP 比值、每单在线时间及主表的全部数值。重放 Minimal 的 Basic 081、seed 147 得到成本 106670.216176、8,979 单，与发布记录一致。
- 校验逐代图的 227 份策略代码哈希、603 个成员和 30,000 条完整轨迹。按原始数据重绘的图与发布版的文字和几何位置一致。
- 校验种群压力测试的 69 份策略代码、五维压力测试的 1,800 条在线计时记录，以及三套真实场景的尺寸、来源哈希和新旧成本格式加载。
- 用逐调用用量重算四条轨迹，分阶段和逐代用量与归档数值一致。

补充主表的回放使用 [run_benchmark.py](E1_main_table/replay/run_benchmark.py)。用 `--help` 查看 DLP、Agent 和基线各组运行方式。设置 `ALPHAFULFILL_SUPPLEMENT_WORK_DIR` 可指定输出目录，`publish_table.py --publish` 在该目录汇总。全量回放的墙钟时间取决于硬件、并行度和 COPT 配置。
