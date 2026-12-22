# 12 月补充实验归档

## 算法运行

- **Astra 主干 + DeepSeek V4 Pro 专家。** 保存 g000–g019 的逐代训练统计、三个审核点的意见与回执、最终个体 #513 的代码和评估。[运行报告](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/sessions/astra-deepseek-001/RESULTS.md) · [逐代训练统计](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/runs/astra-deepseek-001/generation_history.json) · [审核记录](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/sessions/astra-deepseek-001/rounds)
- **Codex Minimal。** 保存提示、任务、独立评估环境、33 个候选的逐实例评估和最终策略。任务用业务情境表达在线效率要求，未设置每单耗时门槛。原版 g07 的候选快照随逐代曲线附存，供图中 Codex 轨迹重放。[Minimal 工作区](../../01-capability/E-autonomous-agent-baseline/codex-context-minimal-001)

## 测试结果

| 实验 | 发布内容 |
| --- | --- |
| 补充主表 | [主表](E1_main_table/tables/main_table_appended.md) · [逐轨迹 CSV](E1_main_table/raw/main_table_appended_seed_results.csv) · [评估与校验代码](E1_main_table/replay) |
| Basic／High／Max 种群压力测试 | [节点汇总](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/scale-5x10-population/node_summary.csv) · [逐轨迹 CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/scale-5x10-population/tests.csv) · [评估脚本](../../02-design/LLM_expert_loop/complexity_stress_population.py) |
| 五维单因素压力测试 | [最终合图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/one-factor-5x10-v2/cost_and_runtime.svg) · [档位汇总](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/one-factor-5x10-v2/scenario_summary.csv) · [逐轨迹 CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/one-factor-5x10-v2/tests.csv) · [评估](../../02-design/LLM_expert_loop/complexity_one_factor.py) · [在线计时](../../02-design/LLM_expert_loop/measure_one_factor_dispatch.py) |
| 主干 API 用量 | [分阶段汇总](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/generator_usage_summary.csv) · [逐代 CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/generator_usage_by_generation.csv) · [逐调用用量](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/generator_usage_calls.jsonl) · [汇总脚本](../../02-design/LLM_expert_loop/summarize_expert_generator_usage.py) |
| 主表 Basic 逐代全种群复测 | [最终两线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-main-table/population_regret_reciprocal_experts.svg) · [最终四线图](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-main-table/population_regret_four_runs.svg) · [逐代最优](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-main-table/generation_best_regret.csv) · [个体审核](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-main-table/candidate_regret_audit.csv) · [逐 seed CSV](../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-main-table/seed_results.csv) |
| 真实地理场景 | [三套全规模实例与人口、经纬度数据](../../../static/data/real_fulfillment_instances) · [地理来源附表](../../../static/data/real_fulfillment_instances/four_fulfillment_instances.md) |

种群压力测试的 CSV 含 13,350 条成员记录，对应 10,350 个不同的策略、实例和 seed 组合。逐代曲线对每代已归档的所有个体使用相同的 Basic 实例和 10 个到货 seeds。600 个成员有完整结果，3 个历史 Human 线成员回放失败。每代点是按测试集选出的最低 Regret，主表各行是固定策略的结果。五维压力测试的运行时间是每次在线 Dispatch 调用的平均毫秒数。

API 日志摘录保留供应商返回的 token 字段、成功状态和重试计数。推理 token 是输出 token 的子项。缺失用量的调用仍计入调用数。历史协议保留了记录时的文件路径和哈希。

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
