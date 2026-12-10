# Human 主干与六条 Astra 分支的测试成本图

运行以下命令，复用匹配缓存并补测新个体；不调用模型、不修改实验目录：

```bash
/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python \
  experiments/02-design/LLM_expert_loop/compare_human_branch_tree.py \
  --max-generation 19 --workers 12
```

输出目录：`analysis/human_branch_tree/`。主图为 `cost_branch_tree.png`，另有 SVG/PDF 与 `cost_branch_tree_linear.*` 线性纵轴版本；`generation_best_cost.csv` 为绘图数据，`candidates.csv` 和 `tests.csv` 提供所有种群成员及实例/seed 明细。

口径：basic_test20 的 basic_081–085，seeds 111、222，共 10 次测试。先计算每个个体的 10 次平均 cost，再取当代种群中的最小值。**按平均 cost 选胜者，不是按平均 regret 选胜者，也不是历史累计最优。**测试不完整或失败的个体不取部分均值，单独计入失败数。cost 曲线允许回升，不人为改成单调下降。

Human 为主干。g005、g011、g015 各接出最新 Astra-high 与一次 human insight 辅助的 Astra 分支；加入起点，验证该点种群及成本与 Human 完全相同。分支之后只有自身真实已完成代的数据，不填补早停后的代数，不把一次分叉画成递归产生新实验。

主图以 `log10(cost - 测试面板平均DLP)` 展开差异，但刻度显示原始 cost；不会改变胜者或数据。下面三个局部图各使用线性纵轴。曲线不做垂直错位；只有末端文字位置避让，重合表示实际数值相同。若需普通纵轴，使用 linear 版本。

只重画、不重测：

```bash
/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python \
  experiments/02-design/LLM_expert_loop/plot_human_branch_tree.py \
  --output experiments/02-design/LLM_expert_loop/analysis/human_branch_tree
```

缓存复用要求完整 evaluator 协议指纹相同，并核对代码内容与 job 身份。复用来源记录在 `cache_reuse.json`；分支路径与终止代在 `branches.json`，种群来源在 `population_membership.json`，指标定义在 `analysis_protocol.json`。
