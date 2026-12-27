# 实验来源与归档核对

本目录由运行、策略与图表三个入口组成。GitHub 上的图和表可以追溯到逐条数值、评估协议、候选代码及相应的生成或提交记录。

2026-12-28 新增的恢复点、缓存、原始回放、正式图表与还原工具见 restore_20261228/README.md。以下关于未含 checkpoint 的说明仅指旧版压缩件。

## 运行证据

- [Astra 主干＋DeepSeek 专家](astra-deepseek-001)保存 g000–g019 的主线、996 次生成调用的现存元数据、候选原件、事件日志和专家审核资料。
- [历史 DeepSeek 主干＋Human 专家](deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify)保存终代原始摘要、候选原件、生成记录及 Human 审核材料。#679 和 #435 都来自这条轨迹。
- [原版共享分叉清单](../../../02-design/LLM_expert_loop/analysis/human_branch_tree_with_evolution/branches.json)列出 Human、三条 Astra High 专家分叉、三条附带 Human insight 的分叉和三条无专家对照。每条轨迹的归档使用原运行目录名。
- [Astra g005 无专家短对照](astra-deepseek-g005-noexpert-patience2)保留对照的独立运行记录和继承候选。[计划和测试原始数据](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/ablations/g005-astra-noexpert-patience2)
- 四个 `deepseek-astra-formal-001*` 目录补存此前的正式专家流程和定向降本分叉。[归档范围](export_plan.json)

每个目录的 `candidate_index.csv` 列出现存候选编号、生成代、父代、训练成本、P/D 文件哈希和有记录的源码调用 ID。`run_summary.json` 记录最终种群、逐代统计、API 数和现存 checkpoint 提交索引。`archive_index.json` 列出每个压缩件的成员、原文件与归档内容的 SHA-256 和脱敏次数。

`records*.tar.gz` 中有运行配置、输入快照、候选 P/D 源码与原始评估、提取后代码、checker 记录、事件以及专家工作包。专家工作包位于压缩件内的 `expert_session/`。候选的单次详情在 `individuals/<编号>/`。`model_calls*.tar.gz` 中有现存的生成 prompt、最终响应、用量、预留和传输事件。可用 `tar -tzf` 查看成员，再在同一新目录按文件名顺序逐卷解压。重复文件使用压缩件内的硬链接保存，内容哈希仍逐文件核对。

调用包保留 API 用量字段和重试记录，省略凭据、独立推理文本和原始供应商回包。缓存、恢复目录和重复的完整 checkpoint 未纳入。历史日志中没有记录的调用来源保持空白。该归档用于查证、评估和绘图，历史模型请求的逐次重现需要相同模型和服务状态。

两阶段与整体策略搜索的历史 GPT 对照也按[运行清单](two-stage-statistics/export_plan.json)补齐源代码、评估和调用记录。清单覆盖公开统计里有实际调用记录的已完成或中断轨迹，并保留计入统计的失败轨迹。

校验入口在仓库根目录执行。

```bash
python scripts/verify_run_evidence.py experiments/results/v7_679_paper/run_evidence
```

## 常用候选定位

同一个数字在不同 run 中可能代表不同代码。以运行名和候选编号共同定位。[重点策略调用索引](named_policy_lineage.json)列出源码哈希、报告中的调用 ID，以及与提取结果逐字节相同的调用记录。历史 #679 的 P/D 精确匹配第 865 和 900 次调用，Astra #513 的 P/D 来自第 609 和 650 次调用。

| 策略 | 原始运行 | 候选原件 |
| --- | --- | --- |
| #679，E1 主表策略 | [历史 DeepSeek＋Human](deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify) | [00679](../../../02-design/LLM_expert_loop/sessions/deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify/individuals/00679) |
| #435，动态需求策略 | [历史 DeepSeek＋Human](deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify) | [00435](../../../02-design/LLM_expert_loop/sessions/deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify/individuals/00435) |
| #513，Astra 主线训练最优 | [Astra 主干＋DeepSeek](astra-deepseek-001) | [00513](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/runs/astra-deepseek-001/individuals/00513) |
| #531，Astra 主线 g017，训练评估失败 | [Astra 主干＋DeepSeek](astra-deepseek-001) | [00531](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/runs/astra-deepseek-001/individuals/00531) |
| #531，历史 DeepSeek g016 | [历史 DeepSeek＋Human](deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify) | [00531](../../../02-design/LLM_expert_loop/sessions/deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify/individuals/00531) |
| #53，Astra 短对照 | [g005 无专家对照](astra-deepseek-g005-noexpert-patience2) | [00053](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/ablations/g005-astra-noexpert-patience2/run/individuals/00053) |
| #746，单因素压力测试的 Astra 快照 | [Astra 主干＋DeepSeek](astra-deepseek-001) | [00746](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/runs/astra-deepseek-001/individuals/00746) |

## 最终图表与复现材料

[机器可读图表清单](artifact_catalog.json)保存最终文件、输入和可用绘图脚本的 SHA-256。旧地理示意图保留了实例原件，未找到对应绘图入口。

| 实验 | 证据 |
| --- | --- |
| Codex Minimal 三档和原版 Basic 逐代四线图 | [最终图、候选审计、逐 seed 数据与回放入口](../DECEMBER_EXPERIMENTS.md)。各面板目录的 `protocol.json` 保存实例哈希、种群归属和到货 seeds。 |
| 共同分叉与合图 | [共同分叉最终图](../../../../HUMAN_AI_SHARED_FORK_EXPERIMENT.svg) · [分叉、数值和专家背景](../../../../HUMAN_AI_SHARED_FORK_EXPERIMENT.md) · [加上 Astra 主线与原版 Codex 的历史合图](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/ASTRA_DEEPSEEK_HUMAN_CODEX_OVERLAY.svg) · [逐候选结果、代码和绘图元数据](../../../02-design/LLM_expert_loop/analysis/human_branch_tree_with_evolution)。运行时间分面使用目录中的 `runtime_curves.json`。 |
| Astra g005 短对照与历史主线 | [对照图](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/figure-g000-g018/ASTRA_DEEPSEEK_ABLATION_G018.svg) · [合并绘图数据](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/figure-g000-g018) · [短对照逐条结果](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/ablations/g005-astra-noexpert-patience2/analysis/test-cost-g005-g007)。g011–g015、g015–g018 和 g019 终代另有独立快照。 |
| Basic／High／Max 种群压力测试 | [节点表、逐候选审计、逐 seed 结果与协议](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/scale-5x10-population)。这项历史压力测试用 High 78 和 Max 260 组合。 |
| 单因素压力测试 | [最终图、逐轨迹、计时记录与配置](../../../02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/one-factor-5x10-v2)，含原计时协议和等价仓库分配验证。 |
| 主表与附加表 | [E1 原始及补充主表](../E1_main_table) · [E2 Scaling](../E2_scaling) · [E3 Lineage](../E3_lineage) · [E4 Late Shift](../E4_late_shift)。E2–E4 各有从原 CSV 提取的 `archive_manifest.json`，列出实例及代码哈希、seeds、运行 ID 和失败数。 |
| 动态需求 | [#435、四档逐场景结果、计划和汇总](../../../../results/04-boundary/R-dynamic-transfer)。 |
| 两阶段、候选留存和专家诊断统计 | [既有统计、候选集和脚本](../../../00-prove_stats) · [终代留存补充表](../../../00-prove_stats/test_evaluation-unretained-threshold-20261105)。历史缺件保留在原报告说明中。 |

历史 PPO-G12 原始策略和训练源码、历史 Human 线的部分原始候选文件在本地未找回。仓库保留现存推理结果、checkpoint 或已明确标注的恢复统计，具体见[根 README 的实验说明](../../../../README.md)。
