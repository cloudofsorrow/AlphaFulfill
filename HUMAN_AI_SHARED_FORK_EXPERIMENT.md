# Human 与 AI 专家共同分叉实验：设置、逐轮意见与原始结果整理

> 临时工作文件，供论文写作者筛选实验设置和结果。依据当前仓库中的冻结计划、实际反馈、运行档案、逐候选测试和机制编码记录整理。
> 所有未特别说明的相对路径均从 `experiments/02-design/LLM_expert_loop/` 开始；根目录交付图从 `projects/AlphaFulfill/` 开始。
> H = 历史 Human，A = 独立 Astra-high，I = 首次获得对应 Human insight 的 Astra-high，E = 无专家 Evolution。

## 0. 交付文件与研究主线
### 0.1 英文论文版 SVG

根目录只保留一种图形格式：`HUMAN_AI_SHARED_FORK_EXPERIMENT.svg`。

- 图内文字全部为英文；主图保留 Human、独立 Astra、Astra + Human insight 和无专家 Evolution 四条路线及三个共同分叉起点。
- 删除 g005/g011/g015 的分叉文字标签、所有右侧终点名称和数值引线，以及图底大段说明，保留竖线、共同起点标记和统一图例。
- 下排前两幅仍为 g005、g011 分叉后的当代最低平均测试 cost；第三幅改为 g015–g019 的运行时间记录，因为该阶段的实际目标是在 cost 容差内减少运行时间，不能再用 cost 曲线代表这一阶段的目标。
- 第三幅使用已有训练评价中的 presolve/dispatch 计时，没有重新运行演化、补做测试或调用模型。其完整口径和逐代值见 1.6、3.4。
- 重画入口为 `experiments/02-design/LLM_expert_loop/plot_human_ai_shared_fork.py`，只接受 SVG 输出。原始分析目录中的旧版图源 `analysis/human_branch_tree_with_evolution/cost_branch_tree.{pdf,png,svg}` 保持不动。

### 0.2 实验初衷和待检验想法

本实验要检查的不是单纯“哪条曲线最低”，而是两个更具体的问题：

1. 从完全相同的种群和代码出发，Human 与 AI 专家是否会提出相同或相近的修改方向？
2. AI 专家能否像 Human 一样审查代码、发现机制问题、形成可执行建议，并通过后续演化取得接近的最终性能？

实验设计对应的积极假设是：**Human 专家能做的代码审查和搜索引导，AI 专家也能够完成；两条路线最终性能可能接近。** 同时，机制分析用于检查“性能接近是否因为他们在做同一件事”。
实际结果为这一想法提供了有限案例支持：独立 Astra 与 Human 的三个终点差最大只有 Human cost 的 0.048544%，但 g005 和 g011 的已编码成功方向不重合。因此更准确的表述是：**本案例中 AI 能达到接近的终点，但不是简单复述 Human 的修改。** 这不是统计等价检验，也不能推出普遍的人机可替代性。

---

## 1. 实验设置
### 1.1 搜索对象与专家角色

每个候选策略由两部分组成：

- **P / presolve**：读取固定实例，离线生成 Artifact，例如库存目标速率、稀缺价格、剩余期和其他参数。
- **D / dispatch**：在每个在线订单到达时读取当前库存和 Artifact，完成整单分配。

专家不进入逐单在线决策，也不直接覆盖父代。专家在指定代结束时审核当前种群，提交结构化标签；DeepSeek 生成器在后续变异中读取父代代码和适用标签，生成新的 P 或 D。
本实验中的角色必须分开：

| 角色 | 实际模型/来源 | 作用 |
|---|---|---|
| 候选生成器 | `deepseek-v4-pro` | 生成 P、D 和 P 后的 D 适配候选 |
| Human 专家 | 历史人工干预记录 | 在原主干指定节点给出标签 |
| 独立 AI 专家 | Codex 中的 Astra，reasoning effort = high | 不看对应 Human insight，独立审查并提出/修订标签 |
| 提示 AI 专家 | 同一 Astra-high 设置 | 首次收到一份整体 Human insight，之后不再给新的人工意见 |
| 自动 checker | 新 A/I 分支为 `gpt-6.1-sol`；历史 Human 为 `gpt-5.5` | 检查 P/D 一致性并判定标签是否解决 |

### 1.2 共同起点和四条路线

历史 Human 主干为 `sessions/deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify/`，实际包含 g000–g019。选择 g005、g011、g015 三个节点，在每个节点使用同一份记录种群分别继续：

| 路线 | 运行目录 | 分叉后的指导方式 |
|---|---|---|
| H | 上述历史目录 | 继续历史 Human 主干 |
| A@g005 | `runs/human-astra-high-001-g005/` | 从 g005 起由 Astra-high 独立审核 |
| I@g005 | `runs/human-hint-astra-high-001-g005/` | 首次给对应 Human insight，随后 Astra 独立审核 |
| E@g005 | `runs/human-evolution-001-g005/` | 清空 Human 标签，不再使用专家指导，保留 checker |
| A@g011 | `runs/human-astra-high-001-g011/` | 从 g011 起由 Astra-high 独立审核 |
| I@g011 | `runs/human-hint-astra-high-001-g011/` | 首次给对应 Human insight，随后 Astra 独立审核 |
| E@g011 | `runs/human-evolution-001-g011/` | 清空 Human 标签，不再使用专家指导，保留 checker |
| A@g015 | `runs/human-astra-high-001-g015/` | 从 g015 起由 Astra-high 独立审核 |
| I@g015 | `runs/human-hint-astra-high-001-g015/` | 首次给对应 Human insight，随后 Astra 独立审核 |
| E@g015 | `runs/human-evolution-001-g015/` | 清空 Human 标签，不再使用专家指导，保留 checker |

三个起点的种群规模和最佳值如下。训练值与测试值是不同面板，不能混用。

| 起点 | 种群数 | 起点测试赢家 | 当代最低训练 cost | 赢家 10 次平均测试 cost |
|---|---:|---:|---:|---:|
| g005 | 10 | 104 | 112,462.312094 | 108,282.710171 |
| g011 | 12 | 290 | 112,330.793192 | 108,170.538831 |
| g015 | 10 | 427 | 112,288.826591 | 108,100.642663 |

绘图数据生成器逐候选核对了所有分支起点与 Human 种群的成员及 P/D 代码键，`source_populations_match_at_forks=true`。
历史边界：原 Human 档案没有原生 checkpoint、完整 RNG 状态、缓存和可认证输入快照。分叉起点是依据候选源码、逐代成员和训练指标重建的；只能保证所分析的共同起点一致，不能声称逐位恢复历史随机轨迹。详见 `HUMAN_BRANCHES.md:61-63` 和各分支 `IMPORT_NOTES.md`。

### 1.3 实际执行代码和一轮专家干预的流程

主要代码入口：

- 分叉创建：`create_human_branches.py`，底层为 `formal_loop_decision.py import-human`。
- 独立 Astra：`formal_loop_decision.py` + `decision_engine.py`。
- Astra + insight：`formal_loop_human_hint.py` + 同一 `decision_engine.py`。
- 无专家续跑：`run_evolution_controls.py` + 同一 `decision_engine.py`。
- 逐候选测试与聚合：`compare_human_branch_tree.py --with-evolution-controls`。
- 原版图只绘图：`plot_human_branch_tree.py`；新版英文 SVG 与运行时间面板：`plot_human_ai_shared_fork.py`。

每个 A/I 审核节点实际执行以下步骤：

1. 包装器从当前完整 checkpoint 导出 `packet`，包含当前种群、P/D 源码、训练指标、逐代历史、失败候选、已有标签和 checker 历史。专家使用的入口是训练记录，独立测试集不可见。
2. Astra 阅读强个体及必要的完整种群，允许在 `analysis_tmp/` 对代码副本做小面板反例、消融或完整训练面板对照；局部结果不得回写正式种群。
3. Astra 提交 `feedback.json`。新增方向写入 `tags`；修改旧方向用 `tag_actions/revise` 保留版本。提交回执确认 `code_and_metrics_unchanged=true`，即审核本身不直接修改当前候选。
4. 后续每一代同时保留普通 **4P + 4D** 搜索和专家定向任务。P 标签触发 P 变异，并最多生成 4 个 D 适配；D 标签触发 D-only 变异；both 两者都触发。同一个体同一 scope 的多个标签合并到一次任务。
5. 专家定向任务不扣普通 API 预算，但真实调用和 token 仍记账。普通变异也可能读取继承的 active 标签，因此“最终赢家来自普通调用”不等于“没有受到专家影响”。
6. 候选经训练仿真、usage gate、checker 和冻结选择规则竞争进入种群。失败、未改善、落选和未解决标签均保留。
7. 专家不能手动关闭或删除标签；只有 checker 可以结案。后续审核可修订方向，g018 不给 A/I 新审核。

以上机制来自 `sessions/human-astra-high-001-g005/expert_prompt.md:1-15`、`EXPERT_GUIDE.md:1-20` 和冻结 `plan.json`。

### 1.4 训练配置、阶段和停止规则

| 项目 | A/I 新分支实际设置 |
|---|---|
| 训练面板 | `static/data/instances/basic_20`，20 个实例 |
| 训练 arrival seed | 111 |
| 种群上限 / elite | 12 / 2 |
| 普通 P/D offspring | 各 4 |
| 每个新 P 的 D 适配 | 4 |
| evolution seed | 2026111101 |
| temperature / reasoning | 0.9 / high |
| max tokens / LLM timeout | 80,000 / 600 秒 |
| 候选评价超时 | 300 秒 |
| checker | `gpt-6.1-sol`，batch size 16，不自动 repair |
| g011 前选择 | cost，`select_tol=0` |
| g011–g015 阶段普通预算上限 | 700 → 2000（累计配置） |
| g015–g019 阶段 | cost、dispatch time、presolve time；`select_tol=0.005` |
| 最后阶段普通预算 / patience | 1300 / 2 |

目标为 g019，A/I 不在 g018 新增审核。较早节点分叉的分支会在后续 g011、g015 继续审核；从 g015 分叉的分支只有起始这一次审核。
E 对照不是完全同预算设计：它保留 checker、清空 Human 标签、取消专家指导，`max_api_calls=null`，所有阶段 `patience=3`；停止指标是当前种群最低有限训练 cost。E 与 A/I 的代数、预算和停止规则差异必须保留，不能写成严格等计算量对照。

### 1.5 I 臂首次收到的三份 Human insight

这些文本是实验设计者根据历史 Human 标签**回顾性提炼的整体研究视角**，不是历史 Human 的逐字发言；不含目标 ID、修复后源码或效果曲线。每个 I 分支只在首次审核收到对应文本，后续没有新 Human insight。原文见 `templates/human_hints/`。

#### g005：信号尺度是否前后一致

> 从较优个体来看，presolve 将库存边际价值转换成供 dispatch 使用的信号时，编码与解码可能使用了不同的尺度。这样即使算法思路有价值，dispatch 实际采用的库存机会成本也可能偏离 presolve 的本意。
> 
> 请带着这个视角检查完整种群，沿 P → Artifact → D 追踪信号含义、缩放和归一化口径，判断哪些个体存在类似问题、哪些实现已经一致。保留有用的算法思路，对确有问题的个体提出具体修正标签；不要仅凭方法相似就认为都有同样缺陷。

#### g011：剩余需求的时间口径是否一致

> 从较优个体来看，P 输出的目标速率或库存价值即使使用了正确尺度，D 也可能用另一种剩余期定义去解释它。是否包含当前订单、信号对应哪个时间点，这些口径差异可能让库存保护与实际剩余需求不一致。
> 
> 请据此深入检查完整种群中与剩余需求、速率和库存保护有关的逻辑，核对 P 的假设、Artifact 的信息和 D 的时间更新是否表达同一件事。逐个判断适用性，再为存在问题的个体形成明确改法；不预设某个固定公式适用于所有算法。

#### g015：保留有效决策，去掉无收益的复杂度

> 从较优个体来看，成本改善已趋缓。人类专家此时希望保留真正有效、可解释的决策逻辑，检查 P/D 中哪些计算和分支可以简化，在尽量保持 cost 的同时降低运行时间。复杂度本身不应被当作算法有效性的证据。
> 
> 请把这个视角扩展到完整种群，逐个分析关键成本机制与计算开销，必要时通过副本对照或消融判断哪些复杂度有用，再提出具体标签。该历史意见侧重简化，不代表已证明某处逻辑错误或简化必然降低 cost；本实验仍以降低 cost 为第一目标，同 cost 下减少时间，不能只因收到此意见就忽略更有价值的成本改进。

I 臂首次审核还要求 `population_review` 覆盖每个当前个体：可以打标，也可以说明为什么不打标。因此 I 与 A 的差别不只是一段提示文字，还包括首次逐个体覆盖要求；不能把所有差异只归因于 insight 内容。

### 1.6 事后测试、曲线和机制编码

所有分支完成后，使用独立重放流程评估各代幸存种群，而不是用训练 cost 绘图：

- 实例：`basic_test20/basic_081`–`basic_085`，共 5 个。
- arrival seeds：111、222；每个候选共 10 次配对模拟。
- 先求候选 10 次平均 cost，再取当代幸存种群中的最小值；同值按 candidate ID 决胜。
- 不使用历史累计最优，曲线可以回升；测试不完整的候选排除，不取部分均值。
- 早停分支止于实际完成代，不向 g019 补线。
- 主图纵轴为 `log10(cost - mean(DLP))` 的对数展开，刻度仍显示原始 cost；新版下排的 g005、g011 两个 cost 局部图使用线性 cost。

五个实例 DLP 分别为：105,669.421582, 107,599.416802, 106,718.481227, 104,513.969780, 114,951.637373；平均 DLP = **107,890.58535260**。

新版第三幅不再展示 g015 后的 cost，而是从已有训练评价记录中重画运行时间。它对应 g015–g019 阶段的多目标选择设置：cost、dispatch time、presolve time，`select_tol=0.005`。为使绘图口径明确且可复算，每一代按以下规则选择一个**完整候选**：

1. 先取当代存活种群中的最低有限训练 cost；
2. 保留训练 cost 不超过该最低值 1.005 倍的候选，即位于当代最佳 cost 的 0.5% 容差内；
3. 排除有评价错误或 `usage_passed=false` 的候选；
4. 要求同一候选同时具有有限、非负的 `presolve_time_sec` 和 `dispatch_time_sec`；
5. 计算该候选的 `presolve_time_sec + dispatch_time_sec`，取总时间最小者，同值按 candidate ID 决胜。

这不是把不同候选的最快 P 和最快 D 拼接起来，也不是历史累计最快值。每一代都从该代种群重新选择，因此曲线可升可降。这里的秒数是**已有训练评价计时**，不是新测的测试面板运行时间，也不代表预先冻结终端策略后的独立运行时间基准。训练 cost 仍用于确定 0.5% 容差集合，与上述独立测试 cost 曲线不能混用。
机制分析进一步将每条专家指令连接到实际生成 prompt、父子代码、checker 和 10 对父子测试。主筛选阈值为相对 cost 下降 0.01%，另以 0.005% 和 0.02% 做敏感性检查。

| 证据分 | 含义 |
|---|---|
| 0 | 未实施、执行失败、持平/恶化、未到门槛，或收益不能归给所审方向 |
| 1 | 达到门槛，但只有谱系/时序关联，或同父对照指向其他改动 |
| 2 | 指令进入变异、机制落实、配对达到门槛，但仍有竞争解释 |
| 3 | 满足 2，且有同父独立实现、近似单改动或自然消融等机制区分证据 |
| NA | 有代码/训练记录但缺少完整测试对，或成分无法单独判定 |

下文的“10 对改善数”是父子在同一实例、同一 seed 上子代 cost 更低的数量；Δcost = 父代平均 cost − 子代平均 cost，正值表示改善。

---

## 2. 关键结果
### 2.1 共同起点与最终可用测试 cost

| 分叉 | 共同起点 | Human | 独立 Astra | Astra + insight | Evolution |
|---|---:|---:|---:|---:|---:|
| g005 | 108,282.71 | 108,110.81 | 108,110.24 (g018) | 108,178.50 | 108,280.14 (g015) |
| g011 | 108,170.54 | 108,110.81 | 108,163.29 (g018) | 108,118.90 | 108,161.41 (g016) |
| g015 | 108,100.64 | 108,110.81 | 108,100.64 | 108,100.64 | 108,100.64 |

独立 Astra 相对同代 Human：

- g005 分叉：A g018 − H 同代 = **-0.56673874**，A/H−1 = -0.000524%。
- g011 分叉：A g018 − H 同代 = **+52.48151038**，A/H−1 = +0.048544%。
- g015 分叉：A g019 − H 同代 = **-10.16564569**，A/H−1 = -0.009403%。

三个差值的绝对值最大为 52.48151038，即 Human 同代值的 0.048544%。这是本案例中“终点接近”的直接数值依据。

### 2.2 最终训练指标与运行状态（不要与上图混用）

| 路线 | 最后完成代/状态 | 最终种群最低训练 cost | 新增逻辑生成调用 | 新增已记录生成+checker token |
|---|---|---:|---:|---:|
| Human | g019 / historical complete | 112,288.826591 | 历史全程累计 940 | 无完整可比总量 |
| astra_g005 | g018 / early stop | 112,282.151373 | 511 | 18,690,015 |
| astra_g011 | g018 / early stop | 112,314.570708 | 259 | 9,735,088 |
| astra_g015 | g019 / finished | 112,284.593208 | 147 | 5,525,849 |
| hint_g005 | g019 / finished | 112,327.102389 | 459 | 15,955,677 |
| hint_g011 | g019 / finished | 112,314.564467 | 260 | 10,153,009 |
| hint_g015 | g019 / finished | 112,285.691246 | 164 | 5,987,287 |
| evolution_g005 | g015 / early stop | 112,424.096720 | 232 | 8,743,505 |
| evolution_g011 | g016 / early stop | 112,321.812441 | 120 | 4,589,321 |
| evolution_g015 | g019 / generation limit | 112,285.160739 | 96 | 3,788,157 |

A/I 的调用和 token 来自各自 `sessions/<分支>/RESULTS.md`，只计分叉后的新增生成和 checker，不包括继承历史，也不包括 Astra 对话自身。E 的新增生成 token 由本次从 `llm_log.json` 汇总，checker token 从 `checker_calls/*/*/attempt_*.json` 汇总。所有数字都是已有 usage 记录，不是完整货币账单。

### 2.3 测试重放完整性

- 不同 P/D 代码对：300；完整：297；失败：3。
- 完整代点：98 / 98。
- 种群成员记录：1081。
- 成功的唯一代码测试模拟：2975。
- 分叉种群匹配：True；修改源运行：False；模型调用：0。

逐次原始结果在 `analysis/human_branch_tree_with_evolution/tests.csv`；逐候选均值和状态在 `candidates.csv`；绘图值在 `generation_best_cost.csv`。

---

## 3. 逐代原始绘图值

每格为“当代种群最低的 10 次平均测试 cost（最佳 candidate ID）”。空缺表示该分支已早停，未补造数据。

### 3.1 Human 分叉前段与 g005 分叉

原图在 g005 前只有 Human 主干，其前段数据为：

| 代 | Human 最佳 candidate | 当代种群最低的 10 次平均测试 cost |
|---|---:|---:|
| g000 | 19 | 109,184.861609 |
| g001 | 30 | 108,409.874919 |
| g002 | 50 | 108,351.306767 |
| g003 | 50 | 108,351.306767 |
| g004 | 104 | 108,282.710171 |

g005 起四条路线的数据为：

| 代 | Human | 独立 Astra | Astra + insight | Evolution |
|---|---:|---:|---:|---:|
| g005 | 108,282.710171 (104) | 108,282.710171 (104) | 108,282.710171 (104) | 108,282.710171 (104) |
| g006 | 108,282.710171 (104) | 108,158.170945 (124) | 108,282.710171 (104) | 108,282.710171 (104) |
| g007 | 108,282.710171 (104) | 108,152.763157 (162) | 108,282.710171 (104) | 108,282.710171 (104) |
| g008 | 108,184.786378 (174) | 108,145.902215 (202) | 108,282.710171 (104) | 108,280.139655 (163) |
| g009 | 108,184.786378 (174) | 108,145.902215 (202) | 108,227.365356 (176) | 108,280.139655 (163) |
| g010 | 108,171.699856 (236) | 108,142.534217 (278) | 108,203.141646 (202) | 108,280.139655 (163) |
| g011 | 108,170.538831 (290) | 108,142.534217 (278) | 108,203.141646 (202) | 108,280.139655 (163) |
| g012 | 108,110.808308 (319) | 108,131.385108 (377) | 108,191.085728 (241) | 108,280.139655 (163) |
| g013 | 108,109.245470 (341) | 108,131.385108 (377) | 108,191.085728 (241) | 108,280.139655 (163) |
| g014 | 108,105.704491 (370) | 108,131.385108 (377) | 108,178.500213 (292) | 108,280.139655 (163) |
| g015 | 108,100.642663 (427) | 108,110.241570 (453) | 108,178.500213 (292) | 108,280.139655 (163) |
| g016 | 108,110.808308 (319) | 108,110.241570 (453) | 108,178.500213 (292) | — |
| g017 | 108,110.808308 (319) | 108,110.241570 (453) | 108,178.500213 (292) | — |
| g018 | 108,110.808308 (319) | 108,110.241570 (453) | 108,178.500213 (292) | — |
| g019 | 108,110.808308 (319) | — | 108,178.500213 (292) | — |

### 3.2 g011 分叉

| 代 | Human | 独立 Astra | Astra + insight | Evolution |
|---|---:|---:|---:|---:|
| g011 | 108,170.538831 (290) | 108,170.538831 (290) | 108,170.538831 (290) | 108,170.538831 (290) |
| g012 | 108,110.808308 (319) | 108,170.538831 (290) | 108,170.538831 (290) | 108,170.538831 (290) |
| g013 | 108,109.245470 (341) | 108,170.538831 (290) | 108,167.154913 (336) | 108,161.410979 (333) |
| g014 | 108,105.704491 (370) | 108,159.161428 (370) | 108,167.154913 (336) | 108,161.410979 (333) |
| g015 | 108,100.642663 (427) | 108,163.289819 (377) | 108,160.070560 (388) | 108,161.410979 (333) |
| g016 | 108,110.808308 (319) | 108,163.289819 (377) | 108,160.070560 (388) | 108,161.410979 (333) |
| g017 | 108,110.808308 (319) | 108,163.289819 (377) | 108,118.898271 (441) | — |
| g018 | 108,110.808308 (319) | 108,163.289819 (377) | 108,118.898271 (441) | — |
| g019 | 108,110.808308 (319) | — | 108,118.898271 (441) | — |

### 3.3 g015 分叉

| 代 | Human | 独立 Astra | Astra + insight | Evolution |
|---|---:|---:|---:|---:|
| g015 | 108,100.642663 (427) | 108,100.642663 (427) | 108,100.642663 (427) | 108,100.642663 (427) |
| g016 | 108,110.808308 (319) | 108,100.642663 (427) | 108,100.642663 (427) | 108,100.642663 (427) |
| g017 | 108,110.808308 (319) | 108,100.642663 (427) | 108,100.642663 (427) | 108,100.642663 (427) |
| g018 | 108,110.808308 (319) | 108,100.642663 (427) | 108,100.642663 (427) | 108,100.642663 (427) |
| g019 | 108,110.808308 (319) | 108,100.642663 (427) | 108,100.642663 (427) | 108,100.642663 (427) |

### 3.4 g015–g019 运行时间面板的逐代原始值

选择口径见 1.6。`P`、`D`、`P+D` 均为已有训练评价记录的秒数；`合格/种群`表示通过 cost 容差、状态和计时完整性筛选的候选数与当代种群规模。独立 Astra@g015 与 Astra + insight@g015 在每代选中的候选及数值完全相同，合并列出；其余路线分别列出。

| 路线 | 代 | candidate | P | D | P+D | 训练 cost | 合格/种群 |
|---|---|---:|---:|---:|---:|---:|---:|
| Human | g015 | 319 | 0.327490402 | 0.304661356 | 0.632151758 | 112,292.986050 | 10/10 |
| Human | g016 | 493 | 0.022550167 | 0.590362192 | 0.612912358 | 112,489.128858 | 8/12 |
| Human | g017 | 577 | 0.022623410 | 0.239871475 | 0.262494885 | 112,301.110553 | 8/12 |
| Human | g018 | 652 | 0.082793925 | 0.151395896 | 0.234189821 | 112,299.968417 | 7/12 |
| Human | g019 | 679 | 0.030720344 | 0.155027587 | 0.185747931 | 112,334.082856 | 9/12 |
| 独立 Astra / Astra + insight | g015 | 319 | 0.327490402 | 0.304661356 | 0.632151758 | 112,292.986050 | 10/10 |
| 独立 Astra / Astra + insight | g016 | 319 | 0.327490402 | 0.304661356 | 0.632151758 | 112,292.986050 | 11/11 |
| 独立 Astra / Astra + insight | g017 | 319 | 0.327490402 | 0.304661356 | 0.632151758 | 112,292.986050 | 12/12 |
| 独立 Astra / Astra + insight | g018 | 319 | 0.327490402 | 0.304661356 | 0.632151758 | 112,292.986050 | 11/12 |
| 独立 Astra / Astra + insight | g019 | 319 | 0.327490402 | 0.304661356 | 0.632151758 | 112,292.986050 | 11/12 |
| Evolution | g015 | 319 | 0.327490402 | 0.304661356 | 0.632151758 | 112,292.986050 | 10/10 |
| Evolution | g016 | 476 | 0.079992716 | 0.542869425 | 0.622862140 | 112,440.258749 | 12/12 |
| Evolution | g017 | 476 | 0.079992716 | 0.542869425 | 0.622862140 | 112,440.258749 | 12/12 |
| Evolution | g018 | 476 | 0.079992716 | 0.542869425 | 0.622862140 | 112,440.258749 | 11/12 |
| Evolution | g019 | 476 | 0.079992716 | 0.542869425 | 0.622862140 | 112,440.258749 | 11/12 |

这里的 candidate 是运行时间面板按上述规则选出的候选，与 3.3 的测试 cost 赢家不是同一种选择。Human 的 `P+D` 从 g015 的 0.632151758 秒降至 g019 的 0.185747931 秒；独立 Astra 与 Astra + insight 始终选中 candidate 319，Evolution 从 g016 起始终选中 candidate 476。这些数值只描述现有训练记录，不构成新的独立运行时间实验。

### 3.5 终点最佳代码键

下表是逐代测试选择所对应的 P/D 代码键，不是训练面板预先冻结的终端策略选择。

| 方法 | 终点代 | candidate | 10 次平均 cost | SHA-256 代码键 |
|---|---:|---:|---:|---|
| human | g019 | 319 | 108,110.808308 | `6d4336a0e20b36c06625ece18383f5e737bb4a52202d0bcb066523b53a4c585d` |
| astra_g005 | g018 | 453 | 108,110.241570 | `9836affc8bd78dc8057c6758e433b8407979059aae7a3bd6f13b3d636d89efb7` |
| astra_g011 | g018 | 377 | 108,163.289819 | `f6e4ddb9c7c5a4402fed2007e8922414a8fb9f55b4556ec905cf00ebe4966bd2` |
| astra_g015 | g019 | 427 | 108,100.642663 | `285adfdbdaa6a460d4522da01a0a55df9f8c6f5846258462a2dfcace58973045` |
| hint_g005 | g019 | 292 | 108,178.500213 | `8fb7c360a70fdad827a323bdbd26b5e29750978a964daaa108efe20d837d7ff6` |
| hint_g011 | g019 | 441 | 108,118.898271 | `eca16588c73195110b25826ea064048708360411dc4f85db3e06ef3044bfa361` |
| hint_g015 | g019 | 427 | 108,100.642663 | `285adfdbdaa6a460d4522da01a0a55df9f8c6f5846258462a2dfcace58973045` |
| evolution_g005 | g015 | 163 | 108,280.139655 | `c47f8a2319745590eac6adab3b7c293450ebc69d480b2105fe1cb5d260652f6c` |
| evolution_g011 | g016 | 333 | 108,161.410979 | `327e685083c7e008154f7799d84d9ef53a13ce5093aa5992aecc07685b706858` |
| evolution_g015 | g019 | 427 | 108,100.642663 | `285adfdbdaa6a460d4522da01a0a55df9f8c6f5846258462a2dfcace58973045` |

---

## 4. 三个节点的专家意见与直接配对结果

本节保留正式指令和提出依据。每个标签后的“全谱系登记”来自 `expert_study/results/tag_summary.csv`：`attempt_children` 是实际接收指令并产出可对齐代码的子代数，`located` 是至少定位到一个要求成分的 P/D 代码对数，`paired` 是具有完整 10 对测试的追踪后代数，`no_child` 是收到指令但未产出代码的调用数。它们包含后续谱系，不等于下表的“直接父子实现数”。

### 4.1 g005
#### Human 原主干
##### `human_alg2_shadow_cap_decode_scale`：Algorithm 2 shadow_cap scale mismatch

- 操作：新增；目标：94；scope：`both`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=98，located=90，paired=16，no_child=2，主门槛最高分=1，score_counts={"0": 31, "1": 2, "2": 0, "3": 0, "NA": 67}。

**原始指令：**

> Preserve this promising shadow-price-to-rate idea, but fix the scale contract: store the presolve shadow_cap in the artifact and make dispatch decode preferred_rate with that same value.

**提出依据：**

> Human intervention: presolve encodes shadow price into preferred_rate using one global shadow_cap, while dispatch recomputes a region/order-specific shadow_cap, so the initial penalty no longer reconstructs the intended shadow price.

#### 独立 Astra
##### `g005-reactivate-scenario-duals`：让情景对偶价格能够从零响应新增稀缺性

- 操作：新增；目标：94；scope：`presolve`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=199，located=199，paired=12，no_child=1，主门槛最高分=3，score_counts={"0": 140, "1": 1, "2": 0, "3": 3, "NA": 56}。

**原始指令：**

> 修改 presolve.py 的 _solve_lp：以可从零增长的投影加性次梯度更新替换 new_lam = lam * exp(step * rel)。用 violation=usage-S、scale=max(S,1)、rel=clip(violation/scale,-1,1)，例如 eta=0.2*shadow_cap/(1+0.05*it)，lam=clip(lam+eta*rel,0,shadow_cap)；保留无需求坐标归零与零库存处理。不要再因尾段平均 usage 小于 S 就将 avg_lam 强制清零：振荡下这不是互补松弛证明。每轮计算有效对偶界 sum_d d*min_assignment(sum(c+lam)+按使用仓计一次b)-sum_real lam*S，保留最佳对偶界对应的价格用于返回和情景热启动（初始价格也参与比较；不得用逐坐标最大价格拼接）。维持 preferred_rate 输出接口及现有情景到目标率转换，让后续适配真实消费信号。用单商品 c0=10,c1=1,b=0,S1=2,需求=10 检查零热启动能走向价格9、对偶界82；不得把这个反例参数硬编码为真实实例策略。

**提出依据：**

> 当前最佳94 cost=112462.312094。_solve_lp 使用乘法更新并在尾段有余量时清零，后续40轮情景可由零热启动。审计局部反例 b97a474a2ed24ae1be4c349fa29e3b48：零热启动40轮价格约1.009e-6、对偶界10.000008，而已知最优界82、价格9；200轮仍仅0.003249。默认非零启动200轮接近最优，说明问题集中在短情景/零启动，并非宣称所有实例失败。库存机会成本被低估可能导致过早耗尽，修复优先于效率微调；未做全训练消融。

##### `g005-alternative-aware-marginal-value`：以整单替代分配损失提供未来库存边际收益

- 操作：新增；目标：104；scope：`presolve`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=16，located=16，paired=0，no_child=0，主门槛最高分=0，score_counts={"0": 12, "1": 0, "2": 0, "3": 0, "NA": 4}。

**原始指令：**

> 修改 presolve.py：保留现有 preferred_rate，并向 Artifact 增加 marginal_value[K,I]。对每个正概率(q,j)，用真实即时目标 sum_i c[a_i,i,j]+sum_{k被使用} b[k,j] 求基准整单最优分配 A（初始无库存的真实仓商品选项不可用，仓0可用）；对基准中每个被真实仓k服务的商品i，禁止该(k,i)选项重新求整单最优成本 C_without，delta=max(0,C_without-C_base)。以 inst.lam[q,j] 加权，将该(k,i)的 delta 除以将i分配给k的总到达概率，形成条件平均 marginal_value；无此类需求时置0。替代分配必须允许其他有库存真实仓及仓0，并且每个使用仓箱费只计一次。复用小K的子集枚举，计算在presolve完成，不在每次dispatch重算。Artifact 描述明确要求适配后的 dispatch 在现有 Poisson 生存概率乘子中使用 marginal_value[k,i] 替换按区域平均的 max(c0-ck,0)+max(b0-bk,0)，保持当前订单的真实整单成本及库存可行性判断。

**提出依据：**

> 104 cost=112462.467227，与94只差0.155133。其dispatch._build_effective_costs用每个商品独立的虚拟仓/真实仓箱费差估计未来收益，未看该商品缺货后是否会新增箱子，也未比较其他真实仓。现有整单求解器可构造leave-one-option-out边际损失；这是保持104已有概率模型的一项定向成本实验。预期减少库存过度保留及替代收益错排，但条件平均仍是静态近似，尚无训练消融证实改进。

#### Astra + Human insight
##### `g005-global-shadow-decoding`：按 P 的全实例尺度解码影子价格

- 操作：新增；目标：94；scope：`dispatch`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=22，located=14，paired=3，no_child=0，主门槛最高分=0，score_counts={"0": 21, "1": 0, "2": 0, "3": 0, "NA": 1}。

**原始指令：**

> 修改 dispatch.py 的 dispatch() 中 shadow_cap 的计算：用完整 c_arr[1:,:,:] 在设施轴取 min，随后在所有 item/region 上取 max(max(0,c_arr[0]-real_min))，并加 max(b_arr)；最终 max(...,1e-6)。不要再用当前 items 或当前 j 限定计算域。这必须与固定 presolve.py 的 _compute_fluid_preferred_rate() 内 shadow_cap 完全同口径。保留 preferred_rate、当前 future_periods=T-t-1 与 stock/expected 覆盖公式、可行性和整单箱费优化。artifact 已以 lam_avg/C_global 编码，解码不可再乘订单局部尺度；不把虚拟 target rate 当成 Bernoulli 概率或截到1。

**提出依据：**

> P 以 target=S/(1-lam/C_global) 编码，D 原来乘 C_order，导致同一库存信号因当前订单而无意按 C_order/C_global 衰减。50、106 的全域解码没有该错配，故不贴相同标签。审计副本 basic_001/002/003、seed111 仅改尺度后成本差分别 -3.178481、+1.982268、-17.438026，均值 -6.211413；证据支持尝试，不声称全局或独立测试改善。

##### `g005-zero-terminal-opportunity`：无未来周期时库存机会成本归零

- 操作：新增；目标：88；scope：`dispatch`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=2，located=2，paired=1，no_child=0，主门槛最高分=0，score_counts={"0": 1, "1": 0, "2": 0, "3": 0, "NA": 1}。

**原始指令：**

> 修改 dispatch.py 的 _build_candidates()：剩余未来周期统一用 n=max(0,T-t-1)，以该 n 构造 rate*n+safety*sqrt(n)。当 n==0 时对所有可行真实设施强制 penalty=0，跳过 bid*coverage 的0.25下界、target==0时coverage=1以及零bid的0.10 gap分支。n>0 时保留现有 bid/rate/safety 反馈规则和整单箱费选择；不改 P 或 artifact 货币单位。

**提出依据：**

> policy[:,:,0] 直接传递货币 bid，P/D 无全局尺度错配；但 n=max(1,T-t) 与正惩罚下界让终端继续保护无残值库存。合成 terminal 例（T=1，S=1，real cost=1，fallback=10，bid=6，rate=safety=.5）原 D 选 fallback 成本10，边界修正选 real 成本1。仅为反例，尚未验证该谱系训练均值改善。

#### 直接父子实现：完整 10 对测试

| 行键 | 父→子 | 当次 active 标签 | Δcost | Δ% | 10 对改善数 | 主门槛分 | 机制/竞争解释 |
|---|---|---|---:|---:|---:|---:|---|
| `005-H-006-108` | 94→108 | `human_alg2_shadow_cap_decode_scale` | +2.712590 | +0.002505% | 7/10 | 0 | 微幅改善 |
| `005-H-006-111` | 94→111 | `human_alg2_shadow_cap_decode_scale` | -61.748196 | -0.057015% | 3/10 | 0 | 恶化 |
| `005-H-006-128` | 94→128 | `human_alg2_shadow_cap_decode_scale` | +6.235019 | +0.005757% | 9/10 | 0 | P逐字不变，改为全域gap+全域箱费；面板K=5，设施子集枚举覆盖全部可行仓。不同搜索改写有完全相同的十对差值。H只满足尺度目标、未写回cap。 |
| `005-H-006-131` | 94→131 | `human_alg2_shadow_cap_decode_scale` | +6.235019 | +0.005757% | 9/10 | 0 | P逐字不变，改为全域gap+全域箱费；面板K=5，设施子集枚举覆盖全部可行仓。不同搜索改写有完全相同的十对差值。H只满足尺度目标、未写回cap。 |
| `005-H-007-161` | 94→161 | `human_alg2_shadow_cap_decode_scale` | +7.134821 | +0.006588% | 8/10 | 0 | 同父D改全域cap，同时从T-t-1改为包含当前期；与128/131比较可见额外影响。 |
| `005-A-006-124` | 94→124 | `g005-reactivate-scenario-duals` | +142.668287 | +0.131733% | 10/10 | 3 | 同父三次独立P调用，保留原情景到速率映射；P从乘法/尾段清零改为加性更新和整向量最佳界。固定父P的全域D对照仅降6.24，三个新对子均十对全胜。K=5落入精确订单分支。整笔值属P与适配D组合，U/V单项无消融。 |
| `005-A-007-146` | 94→146 | `g005-reactivate-scenario-duals` | +144.520451 | +0.133444% | 10/10 | 3 | 同父三次独立P调用，保留原情景到速率映射；P从乘法/尾段清零改为加性更新和整向量最佳界。固定父P的全域D对照仅降6.24，三个新对子均十对全胜。K=5落入精确订单分支。整笔值属P与适配D组合，U/V单项无消融。 |
| `005-A-008-172` | 94→172 | `g005-reactivate-scenario-duals` | +144.659912 | +0.133572% | 10/10 | 3 | 同父三次独立P调用，保留原情景到速率映射；P从乘法/尾段清零改为加性更新和整向量最佳界。固定父P的全域D对照仅降6.24，三个新对子均十对全胜。K=5落入精确订单分支。整笔值属P与适配D组合，U/V单项无消融。 |
| `005-I-006-124` | 88→124 | `g005-zero-terminal-opportunity` | +1.448119 | +0.001335% | 8/10 | 0 | 微幅改善 |
| `005-I-007-145` | 94→145 | `g005-global-shadow-decoding` | +6.235019 | +0.005757% | 9/10 | 0 | P逐字不变，改为全域gap+全域箱费；面板K=5，设施子集枚举覆盖全部可行仓。不同搜索改写有完全相同的十对差值。H只满足尺度目标、未写回cap。 |
| `005-I-007-148` | 94→148 | `g005-global-shadow-decoding` | +6.235019 | +0.005757% | 9/10 | 0 | P逐字不变，改为全域gap+全域箱费；面板K=5，设施子集枚举覆盖全部可行仓。不同搜索改写有完全相同的十对差值。H只满足尺度目标、未写回cap。 |
| `005-I-008-167` | 94→167 | `g005-global-shadow-decoding` | +6.235019 | +0.005757% | 9/10 | 0 | P逐字不变，改为全域gap+全域箱费；面板K=5，设施子集枚举覆盖全部可行仓。不同搜索改写有完全相同的十对差值。H只满足尺度目标、未写回cap。 |

### 4.2 g011
#### Human 原主干
##### `human_guided_268_rate_horizon_decode`：Use stored rate_horizon in preferred-rate decoding

- 操作：新增；目标：268；scope：`dispatch`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=131，located=117，paired=16，no_child=5，主门槛最高分=2，score_counts={"0": 57, "1": 1, "2": 1, "3": 0, "NA": 77}。

**原始指令：**

> Keep the stored-shadow-cap preferred-rate idea, but make dispatch decode with the same horizon convention as presolve. Prefer consuming the artifact rate_horizon directly instead of hard-coding T-t or T-t-1.

**提出依据：**

> Human intervention 2026-08-27: this top guided individual stores rate_horizon=T-1 in presolve but dispatch decodes with a hard-coded T-t convention. The numerical effect may be small for long horizons, but the artifact contract is not exact.

#### 独立 Astra
##### `astra-g011-order-configuration-duals`：用完整订单配置 LP 的影子价替换分数箱费松弛

- 操作：新增；目标：268；scope：`presolve`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=34，located=34，paired=6，no_child=0，主门槛最高分=0，score_counts={"0": 16, "1": 0, "2": 0, "3": 0, "NA": 18}。

**原始指令：**

> 在 presolve.py 的 _solve_flow_orders 中，将 x[q,j,item,k] <= y[q,j,k] 的分数开箱 LP 替换为完整订单分配配置的受限主问题和列生成；仍返回 usage、dual、n_vars，并保持 _compute_preferred_rate 的逆映射、shared shadow_cap、rate_horizon 和当前 Artifact schema，供现有 dispatch 及自动 adapter 消费。对每个正流量订单类型/区域 r=(q,j)，列 a 是覆盖其全部 items 的一个完整 assignment；变量 z[r,a] 是期望订单数，sum_a z[r,a]=d_r；每个真实 (k,i) 的 sum_{r,a} 1[a(i)=k]*z[r,a] <= S[k,i]。列成本 C[r,a]=sum_i c[a(i),i,j]+sum_{k in unique(a)} b[k,j]，含 facility 0 的一次箱费；0 不设库存约束。以全 fallback 和可用的整单设施分配初始化列，保证可行。主问题成功后取 lambda[k,i]=max(0,-ineqlin.marginals[k,i])、alpha[r]=eqlin.marginals[r]；pricing 最小化 C[r,a]+sum_{i:a(i)>0} lambda[a(i),i]。对当前 K=5 用设施子集枚举精确求 pricing，每个子集中各 item 取最低 c+lambda，再按实际使用设施计箱费；仅加入 reduced_cost=priced_cost-alpha[r] < -tol 的新列，去重，重复到没有负 reduced cost 或明确的有限迭代上限，最后新增列后必须重新解主问题再提取 usage/dual，不使用过期解。保留预期需求解和现有 multinomial 场景平均及 0.5 混合，场景间复用已生成的配置以控制耗时；稀疏构造矩阵，避免 K^m 枚举及无界逐库存 LP。库存用量从 z 求和，影子价再按现有 shadow_cap 裁剪并送入现有编码；不要把 LP 容量可行 usage/T 当成替代影子价的新编码。失败路径保留现有有界 fallback，不读取任何实际未来到达或运行环境。

**提出依据：**

> 当前训练最优 268 的成本为 112330.7931916415；g008→g011 只改善 3.781218，已有 D 完整订单成本求解，故把搜索投入 P 的价格近似。审计 probe 在 basic_001/007/014 的期望需求 LP 中，以原 x/y LP 库存对偶构造完整订单精确定价的可行 Lagrangian 下界，较 x/y LP 目标分别高 172.040582、15.327034、15.100066，证明这些训练实例上分数箱费松弛并不紧，且不是单纯算得慢。历史 119–126 已尝试列生成，但 119 将 usage_rate 限于 S/T 并以 dual 作最大惩罚，改变了初始影子价表达；最好 123 为 112524.916260，不能隔离本标签在 268 的 SAA+逆映射架构中的效果。这里仅替换价格来源，尽量保留已有效的信息契约。局部 bound 是建模诊断，不是成本改善量或测试集结果；正式生成、usage gate、checker 和选择器仍决定有效性及存活。另一个 horizon/有限差分 D 方案在同三实例 seed111 全部变差，故不打该标签。

#### Astra + Human insight
##### `g011-terminal-zero-opportunity-cost`：无未来订单时清零库存机会成本

- 操作：新增；目标：268|290|304|211；scope：`dispatch`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=64，located=64，paired=13，no_child=1，主门槛最高分=0，score_counts={"0": 31, "1": 0, "2": 0, "3": 0, "NA": 34}。

**原始指令：**

> 修改 dispatch.py 的库存稀缺惩罚时间边界：当 t >= T-1 时，所有真实设施物品的 scarcity penalty 必须严格为 0；仍按当前库存可行性及整单变量成本加每个实际使用设施一次箱费选择分配。268 在 _build_costs 将 future 在末期设为0；290 在 _compute_item_costs 将 remaining_periods 在末期设为0；304 在 dispatch 将 future_periods=max(1,T-t-1) 改为 max(0,T-t-1)；211 在 dispatch 将 R 在末期设为0。分别只修改适用于当前父代的表达式。保留原有 target>0 除零防护，末期不要用 max(1,...) 伪造未来需求。保持 t<T-1 的原始目标速率/惩罚公式和 P/Artifact 不变；不要为了本标签把非末期 T-t 全部改成 T-t-1。

**提出依据：**

> 仿真器 t 为0基且传入订单前库存，t=T-1 后没有未来收益。268/290/304/211 将剩余期下限设为1，可能对本可廉价发货的库存加惩罚。审计局部边界反例中，四者末期原分配成本5，修正后1，非末期反例分配不变；这验证边界机制，不代表完整训练收益。basic_001/basic_003、seed111 的广义减一期试验对268均变差(+10.3077,+0.6291)、对290混合(+7.3094,-0.0207)、对211均变差(+1.1471,+2.1975)；因此明确限于末期，不把人工视角当成统一公式。304末期修正在这两个训练实例差值均0。离散库存积分惩罚试验多数也变差，不予采用。

#### 直接父子实现：完整 10 对测试

| 行键 | 父→子 | 当次 active 标签 | Δcost | Δ% | 10 对改善数 | 主门槛分 | 机制/竞争解释 |
|---|---|---|---:|---:|---:|---:|---|
| `011-H-012-312` | 268→312 | `human_guided_268_rate_horizon_decode` | +4.586008 | +0.004239% | 7/10 | 0 | 微幅改善 |
| `011-H-013-341` | 268→341 | `human_guided_268_rate_horizon_decode` | +73.623949 | +0.068055% | 8/10 | 2 | 268存T-1而D用T-t；341改存T并消费H，另用订单替代差收紧cap，整单分配也改写，历史硬规则同时要求口径一致。 |
| `011-A-012-308` | 268→308 | `astra-g011-order-configuration-duals` | +4.789306 | +0.004427% | 7/10 | 0 | 微幅改善 |
| `011-A-012-323` | 268→323 | `astra-g011-order-configuration-duals` | +5.028623 | +0.004648% | 7/10 | 0 | 微幅改善 |
| `011-A-013-340` | 268→340 | `astra-g011-order-configuration-duals` | +4.580252 | +0.004234% | 7/10 | 0 | 微幅改善 |
| `011-A-014-359` | 268→359 | `astra-g011-order-configuration-duals` | +5.456646 | +0.005044% | 7/10 | 0 | 完整配置按已用仓计费；pricing仍用裁剪后的对偶，H映射和适配D并行变化。 |
| `011-I-012-324` | 290→324 | `g011-terminal-zero-opportunity-cost` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |
| `011-I-012-325` | 304→325 | `g011-terminal-zero-opportunity-cost` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |
| `011-I-012-330` | 290→330 | `g011-terminal-zero-opportunity-cost` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |
| `011-I-013-333` | 268→333 | `g011-terminal-zero-opportunity-cost` | -0.539200 | -0.000498% | 6/10 | 0 | 恶化 |
| `011-I-013-340` | 290→340 | `g011-terminal-zero-opportunity-cost` | +0.817840 | +0.000756% | 6/10 | 0 | 微幅改善 |
| `011-I-014-360` | 268→360 | `g011-terminal-zero-opportunity-cost` | -0.539200 | -0.000498% | 6/10 | 0 | 恶化 |
| `011-I-014-372` | 268→372 | `g011-terminal-zero-opportunity-cost` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |
| `011-I-015-388` | 290→388 | `g011-terminal-zero-opportunity-cost` | +10.468271 | +0.009678% | 6/10 | 0 | D末期确实为零；同父纯D 324、330十对持平。388改为仓品级shadow与rate、非末期时间及求解器，大单备用仓收费仍有争议。 |

### 4.3 g015
#### Human 原主干
##### `human_simplify_runtime`：Simplify code and reduce runtime

- 操作：新增；目标：435|319|472|370|461|470|427|463|341|405；scope：`both`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=154，located=89，paired=13，no_child=6，主门槛最高分=0，score_counts={"0": 45, "1": 0, "2": 0, "3": 0, "NA": 115}。

**原始指令：**

> Simplify the code structure of presolve and dispatch: keep the essential logic, reduce computation time of both stages, preserve current cost performance as much as possible, and prefer keeping the most interpretable parts and branches.

**提出依据：**

> Human pivot: cost has plateaued; now trade at most a tiny cost regression for simpler, faster, more interpretable algorithms.

#### 独立 Astra
##### `astra_g015_initial_shadow_calibration`：按初始库存精确编码情景平均影子价格

- 操作：新增；目标：435；scope：`presolve`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=27，located=27，paired=1，no_child=0，主门槛最高分=0，score_counts={"0": 7, "1": 0, "2": 0, "3": 0, "NA": 20}。

**原始指令：**

> 修改 presolve.py 的 _compute_preferred_rate：对 dual_real>1e-8 且 S_real>0 的真实设施库存，将当前 base_rate/(1-frac) 型 scarcity_rate 替换为 (S_real / rate_horizon) / maximum(1-frac,1e-6)，其中 frac=clip(dual_real/shadow_cap,0,0.999999)，rate_horizon 使用写入 Artifact 的同一个 H=max(1,T-1)。dual_real<=1e-8 时保留 usage_expected/T 的 base_rate，零初始库存保持零，fallback 行为零。保持现有 LP、情景抽样、0.5/0.5 dual 混合、shadow_cap 定义、schema ID 和 dispatch 整单箱费求解不变。更新 Artifact 描述，明确正影子价格单元在 t=0、S=S_initial 时以 cap*max(0,1-S/(rate*H)) 重构截断后的 dual；不要声称所有时刻等于静态 dual。不要额外乘当前订单/区域 cap 或另换 horizon。

**提出依据：**

> 435 将情景平均 dual 与期望 LP 使用量混合：rate=(usage_expected/T)/(1-dual/cap)，而 dispatch 以实际初始库存解码，只有 usage_expected 恰等于 S*T/H 时才恢复 dual。训练内先 basic_001–003/seed111 对照，再扩至20实例：相同435 D下原副本均值112288.855267、精确校准112284.593208，差-4.262059（11赢/1平/8负）。319已采用 S/H 型编码，提供谱系内机制旁证，但不是独立因果证据。原副本与导入历史112288.826591差0.028676，故只比较本地配对差，不替换历史指标。训练内、单seed、改进很小，后续仿真与选择决定是否保留。证据 analysis_tmp/results/calibration_probe_20.json。

##### `human_guided_268_rate_horizon_decode`：消费存储 horizon 并在终端严格清零未来惩罚

- 操作：revise；目标：435|370|461|470|427|463|341|405；scope：`dispatch`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=95，located=95，paired=2，no_child=2，主门槛最高分=0，score_counts={"0": 15, "1": 0, "2": 0, "3": 0, "NA": 82}。

**原始指令：**

> 在 dispatch.py 读取 artifact 的 rate_horizon 后，明确验证其与该 presolve 的 H=max(1,T-1) 约定一致，并用 future=max(0,min(T-t-1,rate_horizon-t)) 计算剩余未来期数。将当前 max(1,rate_horizon-t) 的人为一周期下限删除；future==0 时所有库存机会成本严格为零，直接以当期每件运费加每订单每使用设施一次箱费求解。future>0 时保留父代的 preferred_rate、存储 shadow_cap 及原解码公式，不另算不同尺度 cap，不把 horizon 从库存或到达次数推回。保留正常 artifact 读取与 ID 映射；仅 checker 可关闭此标签。

**提出依据：**

> 当前435/370等已读取rate_horizon，但仍强制至少一未来期；因此上一轮广义指令需细化为终端边界而不能人工结案。3实例单独terminal_zero对照未改变cost，不将其宣称为已验证收益；它保证有限期机会成本语义，并为校准后的P保持明确时间契约。g015历史checker为连接失败，不能把其未结案解释为代码从未消费horizon。

#### Astra + Human insight
##### `g015_order_item_penalties`：只解码当前订单需要的库存惩罚

- 操作：新增；目标：435|341|405|427；scope：`dispatch`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=32，located=32，paired=2，no_child=0，主门槛最高分=1，score_counts={"0": 3, "1": 1, "2": 0, "3": 0, "NA": 28}。

**原始指令：**

> 修改 dispatch.py 的惩罚计算：435 的 _compute_future_penalty、341/405 的 _decode_penalties、427 的 _compute_penalties 均显式接收当前 order_items，只计算这些商品对应的真实设施惩罚，调用方以当前订单位置或正确 item id 索引结果；不要在每次到达时遍历所有 I 个商品。可构造 K×m 数组并在 _order_assignment/_build_adj/_solve_exact 等消费处按订单位置使用。保留当前 preferred_rate、cap、时间解码公式及其本轮 horizon 标签要求，保留 schema ID 的验证或映射、库存可行性、整单求解器和 tie-break。不要增加跨订单缓存或修改 S/inst/artifact。

**提出依据：**

> 435 与 341 的副本在 basic_001–003、seed111 上 cost 逐实例完全一致，仿真墙钟分别约降23%、29%；405 的惩罚循环与341同源，427已向量化但仍处理整张 K×I 矩阵。未被当前订单引用的惩罚不进入本单目标，因此这项计算可删，保留成本机制。其余个体已按当前订单切片，未泛化贴标。

##### `g015_small_order_subset_dp`：小订单改用已有更便宜的精确子集 DP

- 操作：新增；目标：472；scope：`dispatch`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=10，located=10，paired=0，no_child=0，主门槛最高分=0，score_counts={"0": 2, "1": 0, "2": 0, "3": 0, "NA": 8}。

**原始指令：**

> 在 dispatch.py 中，为472加入319的 _solve_exact(items,v0,v_real,box)所用的逐设施、逐商品子集 DP：dp 表示尚待分配的商品 mask，每个真实设施为非空子集收费一次，最后未分配商品去0并仅付一次 b[0,j]；保留每个设施阶段独立的回溯记录。m<=12 且 K*3**m<=5000000 时用此路径，其他规模继续现有有界设施枚举/局部搜索。保留472原有 _load_penalties、_build_costs、local_cap、future 和可行库存判断，不改 presolve，也不将整单箱费摊为逐件费。

**提出依据：**

> 319与472共享完全相同的P和训练cost，472的设施子集枚举更慢。将319精确DP接入472副本，在basic_001–003/seed111逐实例cost完全相同，仿真墙钟约降16%–19%。精确目标保持一致，近似并列分配可能影响后续库存，正式训练仍须验证。

##### `g015_reduce_scenario_replication`：减少未体现足够成本收益的重复场景 LP

- 操作：新增；目标：370；scope：`presolve`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=29，located=29，paired=3，no_child=0，主门槛最高分=0，score_counts={"0": 8, "1": 0, "2": 0, "3": 0, "NA": 21}。

**原始指令：**

> 修改370 presolve.py 的 presolve()场景数表：n_vars<=2000/8000/20000/50000/90000/其他时，依次采用12/8/6/4/3/2个场景，替代40/28/18/10/6/4。保留期望需求LP、现有多项分布抽样、固定seed20250701、shadow_cap计算、基于实际场景数的 w_scen=min(0.85,m_scen/(m_scen+3.0))、preferred_rate编码和Artifact字段/时间约定；不要同时换优化模型、去除随机场景或改变归一化。

**提出依据：**

> 同P的370/461/470用大量场景，历史cost仅比较少场景的341谱系低约1.97，且P时间更高；历史不能隔离因果。进一步20训练实例/seed111的单因素副本对照：370原均值112295.779335，新112298.210902，+2.431567（0.00217%）；20次P总墙钟21.18→7.16秒。成本微升须诚实保留，但远小于冻结0.5%选择容差，值得单一谱系探索同成本附近的时间改善，避免对所有同源个体重复发P任务。

##### `human_guided_268_rate_horizon_decode`：（未另写标题）

- 操作：revise；目标：435|370|461|470|427；scope：`dispatch`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=75，located=75，paired=6，no_child=0，主门槛最高分=1，score_counts={"0": 19, "1": 1, "2": 0, "3": 0, "NA": 55}。

**原始指令：**

> dispatch.py 中保留并直接消费固定 presolve 的 rate_horizon（本组为 T-1 的后到达未来期编码），将 remaining/future=max(1,rate_horizon-t) 改为 max(0,min(rate_horizon-t,T-t-1))；future==0 时全部真实设施的机会成本惩罚必须为0，并跳过除法。同步删除 _compute_future_penalty 等下游对 future 再作 max(1,...) 的钳制；427的 _compute_penalties 尤其须显式 remaining<=0 时返回零，不能让 where/除法掩码生成 cap。T<=1 同样零惩罚。future>0 保留原preferred_rate与shadow_cap解码、库存限制、整单箱费与分配目标；不改固定P。

**提出依据：**

> 这些P和D声明排除当前订单，且已消费stored horizon；旧标签仅要求读字段，未明确末期。现有max(1,...)在t=T-1仍假设一个未来周期，可能拒用剩余库存；例如最后一期一件订单、real成本1/fallback成本10、S=1、rate=100、cap=20会产生19.8的虚假保留惩罚。435的basic_001–003副本末期修正cost未变，不能声称已获训练改善。仅checker可结案。

##### `human_guided_268_rate_horizon_decode`：（未另写标题）

- 操作：revise；目标：463；scope：`dispatch`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=4，located=4，paired=0，no_child=0，主门槛最高分=NA，score_counts={"0": 0, "1": 0, "2": 0, "3": 0, "NA": 4}。

**原始指令：**

> dispatch.py 的 _decode_penalties 中，固定 presolve 存 rate_horizon=T，按inclusive约定编码preferred_rate；将 future_periods=max(0,rate_horizon-t-1)恢复为 max(1,rate_horizon-t)，保留stored horizon和shadow_cap的读取及schema映射，并修正相关注释，不声称P是在T-1上编码。不更换固定P或在D内重估cap/rate。

**提出依据：**

> 463沿用341/405的P（逐字同哈希），P的scarcity_rate=S/(1-dual/cap)/T并明确inclusive。D单独减1破坏初态解码约定；历史成本仅比405低1.245，不能把未经匹配编码的差异当可靠收益。修订为与本个体P相符的精确指令，留给checker验证，不手工关闭标签。

#### 直接父子实现：完整 10 对测试

| 行键 | 父→子 | 当次 active 标签 | Δcost | Δ% | 10 对改善数 | 主门槛分 | 机制/竞争解释 |
|---|---|---|---:|---:|---:|---:|---|
| `015-H-016-477` | 319→477 | `human_simplify_runtime` | -36.615387 | -0.033868% | 1/10 | 0 | 恶化 |
| `015-H-016-482` | 435→482 | `human_simplify_runtime` | -227.290312 | -0.210214% | 0/10 | 0 | 恶化 |
| `015-H-016-487` | 472→487 | `human_simplify_runtime` | -417.941434 | -0.386586% | 0/10 | 0 | 恶化 |
| `015-H-016-489` | 461→489 | `human_simplify_runtime` | -1377.864759 | -1.274553% | 0/10 | 0 | 恶化 |
| `015-H-016-493` | 470→493 | `human_simplify_runtime` | -125.016311 | -0.115643% | 0/10 | 0 | 恶化 |
| `015-H-016-500` | 463→500 | `human_simplify_runtime` | -1248.080462 | -1.154450% | 0/10 | 0 | 恶化 |
| `015-H-016-512` | 319→512 | `human_simplify_runtime` | -850.435957 | -0.786634% | 0/10 | 0 | 恶化 |
| `015-H-016-515` | 319→515 | `human_simplify_runtime` | -1440.065335 | -1.332027% | 0/10 | 0 | 恶化 |
| `015-H-016-518` | 435→518 | `human_simplify_runtime` | -1433.386448 | -1.325694% | 0/10 | 0 | 恶化 |
| `015-H-016-532` | 319→532 | `human_simplify_runtime` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |
| `015-H-017-577` | 435→577 | `human_simplify_runtime` | -40.250270 | -0.037226% | 1/10 | 0 | 恶化 |
| `015-H-018-652` | 435→652 | `human_simplify_runtime` | -19.751296 | -0.018267% | 3/10 | 0 | 恶化 |
| `015-A-016-498` | 463→498 | `human_guided_268_rate_horizon_decode` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |
| `015-A-017-513` | 435→513 | `astra_g015_initial_shadow_calibration|human_guided_268_rate_horizon_decode` | -0.031619 | -0.000029% | 5/10 | 0 | 恶化 |
| `015-I-016-473` | 370→473 | `g015_reduce_scenario_replication|human_guided_268_rate_horizon_decode` | -10.537560 | -0.009747% | 5/10 | 0 | 恶化 |
| `015-I-016-481` | 435→481 | `g015_order_item_penalties|human_guided_268_rate_horizon_decode` | +20.355465 | +0.018826% | 6/10 | 1 | 限订单商品与末期归零同时落实；同父493只改D实施两项仍十对持平。481另有普通P调用重估cap（正dual的90分位及最大值）；两项D提示缺少增量收益证据。 |
| `015-I-016-493` | 435→493 | `g015_order_item_penalties|human_guided_268_rate_horizon_decode` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |
| `015-I-016-505` | 370→505 | `human_guided_268_rate_horizon_decode` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |
| `015-I-018-550` | 370→550 | `g015_reduce_scenario_replication|human_guided_268_rate_horizon_decode` | -77.322824 | -0.071525% | 2/10 | 0 | 恶化 |

### 4.4 Human 在 g018 的额外介入（不得归入 g015）
##### `human_simplify_runtime`：Simplify code and reduce runtime

- 操作：refresh；目标：435|319|652|577|600|487|626|667|515；scope：`both`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=64，located=32，paired=7，no_child=1，主门槛最高分=2，score_counts={"0": 31, "1": 0, "2": 1, "3": 0, "NA": 33}。

**原始指令：**

> Simplify the code structure of presolve and dispatch: keep the essential logic, reduce computation time of both stages, preserve current cost performance as much as possible, and prefer keeping the most interpretable parts and branches.

**提出依据：**

> Human pivot: cost has plateaued; now trade at most a tiny cost regression for simpler, faster, more interpretable algorithms.

##### `human_worst_cost_box_fee`：Worst-case fallback cost must be c0 - ci + b0, never minus bi

- 操作：新增；目标：435|319|652|577|487|626|515；scope：`both`。
- 提出依据/局部验证见下。
- 全谱系登记：attempt_children=54，located=44，paired=6，no_child=0，主门槛最高分=2，score_counts={"0": 29, "1": 0, "2": 1, "3": 0, "NA": 24}。

**原始指令：**

> PRESCRIPTIVE FIX - apply these exact edits, do not reinterpret. (1) In presolve, the cap/gap computation currently reads 'gap = c[0] - c[k] + np.maximum(0.0, b0 - b[k])' (or equivalently 'box_gap = np.maximum(0.0, b0 - br); saving = var_gap + box_gap'). REPLACE it with 'gap = c[0] - c[k] + b0' i.e. add the FULL fallback box fee b[0,j]; the '- b[k,j]' term must be deleted entirely, in every form (no max(0, b0-bk), no b0-bk, nothing). (2) In dispatch, wherever the same cap is recomputed (e.g. 'gap = c[0,item,:] - c[k,item,:] + np.maximum(0.0, b[0,:] - b[k,:])'), make the same replacement: '+ b[0, :]'. (3) Update every documented formula to match: header comments, the 'local_cap'/'shadow_cap' formula in the Artifact description/form strings, and dispatch header comments must all read c[0,i,j] - c[k,i,j] + b[0,j]. Reason: box fees are charged per order per facility actually used; in the worst case the order pays b[k,j] anyway (e.g. it uses facility k for other items), so b[k,j] can never be subtracted from the fallback penalty. Follow the prescription literally.

**提出依据：**

> Human audit 2026-09-07: cap computed as c0-ci+max(0,b0-bk) underestimates the worst-case fallback cost because the per-order box fee at k cannot be omitted in the worst case.

#### g018 介入后的直接父子实现

| 行键 | 父→子 | 当次 active 标签 | Δcost | Δ% | 10 对改善数 | 主门槛分 | 机制/竞争解释 |
|---|---|---|---:|---:|---:|---:|---|
| `015-H-019-679` | 652→679 | `human_simplify_runtime|human_worst_cost_box_fee` | -41.702207 | -0.038562% | 1/10 | 0 | 恶化 |
| `015-H-019-691` | 487→691 | `human_simplify_runtime|human_worst_cost_box_fee` | -958.670356 | -0.883333% | 0/10 | 0 | 恶化 |
| `015-H-019-699` | 515→699 | `human_simplify_runtime|human_worst_cost_box_fee` | +278.286715 | +0.254025% | 5/10 | 2 | 箱费改为c0-ci+b0，基准分配由DP/贪心切为有界局部搜索，D也改初解和搜索。双标签并发、checker超时后人工确认公式。组合可定位，单项无法拆分。 |
| `015-H-019-717` | 435→717 | `human_simplify_runtime|human_worst_cost_box_fee` | -75.399982 | -0.069735% | 0/10 | 0 | 恶化 |
| `015-H-019-721` | 652→721 | `human_simplify_runtime|human_worst_cost_box_fee` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |
| `015-H-019-722` | 577→722 | `human_simplify_runtime|human_worst_cost_box_fee` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |
| `015-H-019-726` | 667→726 | `human_simplify_runtime` | +0.000000 | +0.000000% | 0/10 | 0 | 持平 |

其中 699 同时落实箱费公式与搜索简化，Δcost=+278.286715，但两项改动无法拆分；其他目标存在恶化和持平。g019 没有形成新的全路径阶段最佳，不能只用 699 代表整轮效果。

---

## 5. 早分叉 A/I 分支的后续审核完整记录

本节补齐“从 g005 或 g011 分叉后，后续节点继续由 Astra 审核”的意见。它们与第 4 节中“从该节点重新从 Human 种群分叉”的首次审核不是同一次评审。例如 A@g005 的 g011 审核发生在 A 已经独立演化六代之后，不能拿来替代 A@g011 的首次意见。

### 5.1 独立 Astra@005 分支在 g011 的审核
##### `g011-anchored-shortage-hazard`：初始价格锚定的动态缺货概率混合

- 操作：新增；目标：278；scope：`dispatch`。
- 提出依据/局部验证见下。

**原始指令：**

> 修改 dispatch.py 中从 preferred_rate 与 S 构造库存机会成本的函数（278为 _compute_penalties，其他个体为 _compute_dynamic_lam 或 dispatch 中相应段），使用下述初始价格锚定的概率混合，保留既有整单分配求解器和每个使用仓只计一次箱费。对当前订单统一 scale=max(max_{i在当前订单,k>0且S[k,i]>0}(c[0,i,j]-c[k,i,j]), max_k b[k,j], 1e-6)，负差不影响max；采用278的这一尺度而非全局gap+box或系统总库存附加惩罚。每个可用真实仓商品令 r=preferred_rate[k,i]、s=S[k,i]、s0=inst.S[k,i]，old=scale*clip(1-s/(r*max(T-t,0)),0,1)，r或剩余期为零时old=0。令 u=min(r,s0/max(T,1))，price0=scale*max(0,1-s0/max(r*T,1e-12))。当price0>1e-9且u>1e-12时，mu0=u*T，muc=u*max(T-t-1,0)，p0=0.5*math.erfc((s0-0.5-mu0)/sqrt(max(2*mu0,1e-12)))；muc>0时pc同式用s,muc，否则pc=0。hazard=min(scale,price0*pc/max(p0,1e-6))；最终penalty=0.5*old+0.5*hazard。其余坐标用old；仓0 penalty=0，缺库存真实选项不可用。使用math.erfc而非不存在的np.erf/np.erfc；不修改P或Artifact格式，不增加跨订单状态。preferred_rate在这里是价格编码的目标率，u只是规划使用率代理，正态尾部仅是启发式概率近似，不能声称真实需求分布/最优保证。更新策略说明与实际实现一致；保留已有checker要求的可行性/下界修复，不把旧标签修订宣称为旧问题已全部结案。

**提出依据：**

> g006–g011由94价格修复谱系产生当前12名，最佳278的旧标签已被checker结案；当前种群cost仅相差约6.79，继续反复P修复的边际成本收益变小，且近期29个适配session全部候选失败。将本轮搜索重心转到动态库存价值的形状，旧版本和结案权限保留在历史中，现有consistency标签仍独立约束对应问题。278副本在20个训练实例、seed111的对照：baseline 112319.00419694127（复现正式训练均值），50%混合112314.4206555249，平均下降4.58354141637，13/20实例改善、7个退步；这是小幅探索性训练证据，不是独立测试收益。其他谱系使用相近价格编码率但未逐一验证，因此让正式变异/适配/选择决定是否保留，不直接替换任何个体。

##### `g005-reactivate-scenario-duals`：从情景价格修复转向动态缺货概率混合

- 操作：revise；目标：202|162|222|203|312|146|361|363|308；scope：`dispatch`。
- 提出依据/局部验证见下。

**原始指令：**

> 修改 dispatch.py 中从 preferred_rate 与 S 构造库存机会成本的函数（278为 _compute_penalties，其他个体为 _compute_dynamic_lam 或 dispatch 中相应段），使用下述初始价格锚定的概率混合，保留既有整单分配求解器和每个使用仓只计一次箱费。对当前订单统一 scale=max(max_{i在当前订单,k>0且S[k,i]>0}(c[0,i,j]-c[k,i,j]), max_k b[k,j], 1e-6)，负差不影响max；采用278的这一尺度而非全局gap+box或系统总库存附加惩罚。每个可用真实仓商品令 r=preferred_rate[k,i]、s=S[k,i]、s0=inst.S[k,i]，old=scale*clip(1-s/(r*max(T-t,0)),0,1)，r或剩余期为零时old=0。令 u=min(r,s0/max(T,1))，price0=scale*max(0,1-s0/max(r*T,1e-12))。当price0>1e-9且u>1e-12时，mu0=u*T，muc=u*max(T-t-1,0)，p0=0.5*math.erfc((s0-0.5-mu0)/sqrt(max(2*mu0,1e-12)))；muc>0时pc同式用s,muc，否则pc=0。hazard=min(scale,price0*pc/max(p0,1e-6))；最终penalty=0.5*old+0.5*hazard。其余坐标用old；仓0 penalty=0，缺库存真实选项不可用。使用math.erfc而非不存在的np.erf/np.erfc；不修改P或Artifact格式，不增加跨订单状态。preferred_rate在这里是价格编码的目标率，u只是规划使用率代理，正态尾部仅是启发式概率近似，不能声称真实需求分布/最优保证。更新策略说明与实际实现一致；保留已有checker要求的可行性/下界修复，不把旧标签修订宣称为旧问题已全部结案。

**提出依据：**

> g006–g011由94价格修复谱系产生当前12名，最佳278的旧标签已被checker结案；当前种群cost仅相差约6.79，继续反复P修复的边际成本收益变小，且近期29个适配session全部候选失败。将本轮搜索重心转到动态库存价值的形状，旧版本和结案权限保留在历史中，现有consistency标签仍独立约束对应问题。278副本在20个训练实例、seed111的对照：baseline 112319.00419694127（复现正式训练均值），50%混合112314.4206555249，平均下降4.58354141637，13/20实例改善、7个退步；这是小幅探索性训练证据，不是独立测试收益。其他谱系使用相近价格编码率但未逐一验证，因此让正式变异/适配/选择决定是否保留，不直接替换任何个体。

### 5.2 独立 Astra@005 分支在 g015 的审核
##### `g015-arrival-capped-hazard-transfer`：把有训练收益的到达率上界hazard传给快速P谱系

- 操作：新增；目标：382；scope：`dispatch`。
- 提出依据/局部验证见下。

**原始指令：**

> 将 dispatch.py 的库存机会成本统一为当前强个体453的到达率上界版本（453的入口为 _compute_dynamic_penalties，其他目标修改相应penalty/lam构建段），保留各自P/Artifact和既有整单分配求解器：H=max(T-t-1,0)，对订单中商品i计算 a_i=sum_{q:i in order_types[q],j'} inst.lam[q,j']；scale=max(max_{当前订单i,有库存真实仓k}(c[0,i,j]-c[k,i,j]),0)+max_k b[k,j]，再以1e-6为下界。真实可用(k,i)令r=preferred_rate[k,i]、s=S[k,i]、s0=inst.S[k,i]；old=scale*clip(1-s/(r*H),0,1)，r或H为零时old=0。u=min(r,a_i)，没有到达需求时u=0；明确不要再用s0/T截断u，否则把受供给约束的消费速度误作需求强度。price0=scale*max(0,1-s0/max(r*T,1e-12))；price0>1e-9且u>1e-12时，以mu0=u*T、muc=u*H，p0=0.5*math.erfc((s0-0.5-mu0)/sqrt(max(2*mu0,1e-12)))，pc同式用s,muc且muc=0时pc=0，hazard=clip(price0*pc/max(p0,1e-6),0,scale)，penalty=0.5*old+0.5*hazard；否则penalty=old。仓0无机会惩罚，真实缺库存选项禁止，当前订单箱费按实际使用仓各计一次。明确这是使用到达概率上界的正态尾部启发式，不宣称每仓真实流量等于总需求，也不把目标率当真正需求分布。使用math.erfc；策略说明应准确写scale为相加、未来期为T-t-1、u由真实商品到达率限制。保持正确且已符合的实现，不为满足旧g011公式退回库存/T上界或max(gap,box)尺度；不更改P，不新增跨订单状态。

**提出依据：**

> 453由g015专家额外dispatch产生，正式cost112282.15137297031，较g014改善31.33329690547，usage门槛通过。它偏离g011指令却改进成本，故明确更新研究决断而非要求模型恢复较差旧公式，标签由checker按新版判定。局部三实例消融只恢复库存/T上界会使cost分别增加52.9852、20.0535、33.0990；binomial方差变体平均仅改善约0.10且2/3实例退步，不据此再加复杂改动。将453 D移植到382 P的副本在同三实例均改善，分别25.2357、20.7058、14.9615；382已有P时间9.8023秒，453为11.4173秒。移植没有额外模型调用或正式回写；未验证整个面板或信息门槛，仍由正式选择决定。当前是最后一次决策，应优先传播已有明确训练收益机制，同时保留普通P/D探索和所有checker问题。

##### `g005-reactivate-scenario-duals`：采用到达率上界hazard并保留有效演化偏离

- 操作：revise；目标：453|379|410|380；scope：`dispatch`。
- 提出依据/局部验证见下。

**原始指令：**

> 将 dispatch.py 的库存机会成本统一为当前强个体453的到达率上界版本（453的入口为 _compute_dynamic_penalties，其他目标修改相应penalty/lam构建段），保留各自P/Artifact和既有整单分配求解器：H=max(T-t-1,0)，对订单中商品i计算 a_i=sum_{q:i in order_types[q],j'} inst.lam[q,j']；scale=max(max_{当前订单i,有库存真实仓k}(c[0,i,j]-c[k,i,j]),0)+max_k b[k,j]，再以1e-6为下界。真实可用(k,i)令r=preferred_rate[k,i]、s=S[k,i]、s0=inst.S[k,i]；old=scale*clip(1-s/(r*H),0,1)，r或H为零时old=0。u=min(r,a_i)，没有到达需求时u=0；明确不要再用s0/T截断u，否则把受供给约束的消费速度误作需求强度。price0=scale*max(0,1-s0/max(r*T,1e-12))；price0>1e-9且u>1e-12时，以mu0=u*T、muc=u*H，p0=0.5*math.erfc((s0-0.5-mu0)/sqrt(max(2*mu0,1e-12)))，pc同式用s,muc且muc=0时pc=0，hazard=clip(price0*pc/max(p0,1e-6),0,scale)，penalty=0.5*old+0.5*hazard；否则penalty=old。仓0无机会惩罚，真实缺库存选项禁止，当前订单箱费按实际使用仓各计一次。明确这是使用到达概率上界的正态尾部启发式，不宣称每仓真实流量等于总需求，也不把目标率当真正需求分布。使用math.erfc；策略说明应准确写scale为相加、未来期为T-t-1、u由真实商品到达率限制。保持正确且已符合的实现，不为满足旧g011公式退回库存/T上界或max(gap,box)尺度；不更改P，不新增跨订单状态。

**提出依据：**

> 453由g015专家额外dispatch产生，正式cost112282.15137297031，较g014改善31.33329690547，usage门槛通过。它偏离g011指令却改进成本，故明确更新研究决断而非要求模型恢复较差旧公式，标签由checker按新版判定。局部三实例消融只恢复库存/T上界会使cost分别增加52.9852、20.0535、33.0990；binomial方差变体平均仅改善约0.10且2/3实例退步，不据此再加复杂改动。将453 D移植到382 P的副本在同三实例均改善，分别25.2357、20.7058、14.9615；382已有P时间9.8023秒，453为11.4173秒。移植没有额外模型调用或正式回写；未验证整个面板或信息门槛，仍由正式选择决定。当前是最后一次决策，应优先传播已有明确训练收益机制，同时保留普通P/D探索和所有checker问题。

### 5.3 独立 Astra@011 分支在 g015 的审核
##### `astra-g011-order-configuration-duals`：（未另写标题）

- 操作：revise；目标：377；scope：`presolve`。
- 提出依据/局部验证见下。

**原始指令：**

> 在 presolve.py 的 presolve() 中保留现有完整订单配置列生成 _solve_flow_orders，使用期望流量 d[q,j]=T*lam[q,j] 的一次主问题及其收敛列生成解，直接令 dual_avg=dual_expected，再将 usage_expected 与 dual_expected 输入原 _compute_preferred_rate。删除/跳过 rng.multinomial 场景生成、逐场景 _solve_flow_orders 以及 0.5*dual_expected+0.5*dual_scenario_avg 混合，不再为不会使用的随机场景求 LP。这是有意取代上一版标签要求的 SAA，不是未完成上一版。保持完整 assignment 的每单箱费、facility0无限库存、未裁剪主问题对偶定价、负 reduced cost 加列、最后新增列后重新求解；保持 shared shadow_cap、rate_horizon=max(1,T-1) 和 preferred_rate 逆编码的数据契约，不把普通 usage/T 替代价格编码。Artifact 描述如实写为期望需求配置 LP 影子价，标量实际类型与声明一致。自动适配的 D 应保留377当前的确定性惩罚与泊松安全惩罚取 max 的机制、最后期零未来惩罚及整单精确费用求解；不要把 max 改成相加，安全项是惩罚下限而非叠加项，策略说明也应据此表述。不要额外引入价格重标定或尾概率倍数调整。

**提出依据：**

> g011 的完整订单列生成已经在377的父代323及多个后代上由checker结案，377训练成本112314.57070831729，较g011低16.222483。现做一个经过完整训练面板验证的有界成本/耗时权衡：20实例seed111，固定377的D，仅禁用SAA并直接使用期望需求影子价，局部成本均值112319.61499617706（+5.04428785974，+0.004491214%左右），13例改善、7例变差，最大个例增幅74.172816；P平均0.918513→0.196994秒，约4.66倍加速。局部baseline复现正式377成本到1e-6内。纯场景平均价格均值112317.0978934784且不节省P时间；安全惩罚相加、换primal mean、尾概率归一化/倍数对照也没有支持更有希望的稳定降成本改动，详细负结果全保留。最终冻结选择容差0.005，本次已量化的0.000044912相对成本差显著小于容差，故允许这个更快候选与原最优父代竞争，而非声称它已降低平均成本；普通4P/4D与359/380原成本标签继续搜索。只修订377的该标签，359/380保留原要求；不撤回或手动结案任何标签。训练同种子探索存在选择偏差，未做独立测试，也不将本地结果写入正式指标。

### 5.4 Astra + Human insight@005 分支在 g011 的审核
##### `g011-best-available-replacement`：按最低替代设施成本估计库存安全价格

- 操作：新增；目标：202；scope：`presolve`。
- 提出依据/局部验证见下。

**原始指令：**

> 在 presolve.py 的 _compute_fluid_preferred_rate() 中，构造 usage0/resource_value 的循环目前把每个原分到真实设施k的item固定转到0来计算saving。仅将这一段改为：保持该订单其他item的assign不变；先得到其他item实际使用设施集合 U_minus（只有count_by_facility[k]==1时才从used移除k）；对每个 l!=k 且(l==0或S[l,item]>0)计算 delta_l=c[l,item,j]-c[k,item,j]+sum(b[h,j] for h in U_minus|{l})-old_box；saving=max(0,min_l delta_l)。设施0始终为备选。继续按原订单需求权重d累计value_sum/value_weight、以usage0的Poisson尾概率形成lam_stoch；保留流体迭代、lam_eff合并、preferred_rate与shadow_cap编码及零库存处理。这是固定其他商品分配下的最低替代成本近似，不宣称全订单重优化或精确动态边际价值。不得按商品均摊箱费、不得修改inst/S，不用跨订单状态。生成与此P对应的D适配时保持全实例shadow_cap同尺度解码以及T-t-1未来期语义。

**提出依据：**

> 当前仅与fallback比较会在另一真实设施仍能低价替代时高估该库存的未来损失，抬高lam_stoch并过度保留库存。202已经正确保留仍发其他item的k箱费；本标签只修正备选设施集合。先用basic_001/002/003,seed111作单因素副本，差为-4.386679/-3.713447/-28.557892；扩大20个冻结训练实例后均值-23.467300，16个改善。原版重算均值与正式记录完全对齐。未重新评估random/shuffled门槛、未使用独立测试，信息门槛与是否入选仍由正式引擎判定；替代设施未来可能耗尽，P初始库存可用性仍是近似。

### 5.5 Astra + Human insight@005 分支在 g015 的审核
##### `g011-best-available-replacement`：（未另写标题）

- 操作：revise；目标：241|263；scope：`dispatch`。
- 提出依据/局部验证见下。

**原始指令：**

> 修改 dispatch.py 中未来期长度：241 的 R=float(T-t) 且 R<1 时置1，以及263的 remaining=max(1,float(T)-float(t))，均改为 max(0,float(T)-float(t)-1)。未来期为0时所有库存机会成本严格为0，避免除零；仍以原 preferred_rate×未来期形成目标库存，以原 shadow_cap 计算缺口价格。保留现有订单级箱费分配、库存可行性以及P已实现的固定其他item的最低可用替代设施估值。此次标签只要求消除D把已观察订单计入未来和末期仍罚库存的同一个边界问题，不再要求重复变异P。

**提出依据：**

> 两条谱系已实现g011核心P修改，旧标签仍因D时间边界未完成而开放。将scope转到实际未完成的D。354已由checker确认完整解决，正式训练cost112344.860582比241高0.940986，故不声称修复保证降低训练cost；明确未来期边界并让变体竞争。202仍未完成最低替代设施估值，其原presolve标签保持原样。

##### `g011-best-available-replacement`：（未另写标题）

- 操作：revise；目标：312；scope：`dispatch`。
- 提出依据/局部验证见下。

**原始指令：**

> 在 dispatch.py 中将 _compute_item_value_cap 和 _build_penalty_from_artifact 改为仅计算当前订单items所需的列：在dispatch取出items后传入；按items映射累计各商品对所有客户j的rates，保持原order_types遍历与浮点累计顺序，仍用原全客户需求权重、raw=max(0,c0+b0-ck)、cap=min(weighted,shadow_cap)以及cap*max(0,1-S/(preferred_rate*max(0,T-t-1)))。不得用当前客户替代全客户权重，不得对preferred_rate截断到1，不改求解器、tie-break或箱费。删除无用全I维cap/target/penalty运算，返回当前items对应惩罚供原求解器使用。P和Artifact保持原有最低替代设施估值；不新增全局可变缓存或修改inst。更新注释，把weighted cap称为经验加权价格缩放而非每种订单的严格上界。此修订的实质是保持成本计算不变、减少D每单重复的无关商品运算。

**提出依据：**

> 312的P已落实最低替代设施估值，D也用T-t-1。它的局部缩放并非原全局编码的精确反解，但正式训练cost112337.113116优于严格统一解码谱系354。副本把penalty改为min(shadow_cap*frac,cap)在3实例平均增15.737107，故撤销旧指令中强制该谱系回归同尺度线性解码的要求，明确保留此经验缩放。当前D却每个订单重新计算所有商品全部设施的权重和惩罚，dispatch时间1.36277s高于241的0.57218s；最终阶段允许同成本下优化时间，此项只删未被当前订单消费的列。未进行正式成本等价和时间验证，交给生成、评估和checker；不手工关闭标签。

##### `g011-best-available-replacement`：（未另写标题）

- 操作：revise；目标：292；scope：`dispatch`。
- 提出依据/局部验证见下。

**原始指令：**

> 仅修改dispatch.py中preferred_rate的消费和_binomial_tail尾权重：preferred_rate是库存影子价格编码后的虚拟目标强度，不是Bernoulli到达概率；读取时保留finite非负值，去除np.clip(...,0,1)上截断。保持原initial_value/current_value、全局shadow_cap、future=max(0,T-t-1)与订单级求解器，尾权重改为Pr(Poisson(mu)>=ceil(stock))，mu=future*preferred_rate，不把mu或preferred_rate限制到future或1。stock<=0返回1，mu<=1e-15返回0；小mu可用exp(-mu)从0累加至ceil(stock)-1的CDF；mu>200采用带0.5连续性修正的正态尾概率，方差为mu；极远尾可在ceil(stock)>mu+12*sqrt(mu)+20时返回0。尾概率限制在[0,1]，future=0时惩罚0，不修改初始/当前库存。保留当前P已经实现的最低可用替代设施边际估值、Binomial安全价格、流体迭代及Artifact；本次明确不要求P退回Poisson，标签只要求D一致地使用未上截断的虚拟强度与Poisson尾权重。

**提出依据：**

> 292的P已完成最低替代设施估值，且引入Binomial安全价格后正式训练最优112327.102389；因此修订旧标签的P-Poisson保留要求，不为旧文字回退有效变体。D又把同一preferred_rate当作[0,1]的真实概率，并在有限Bernoulli尾中使用；改成虚拟压力Poisson尾是明确的决策近似而非真实需求分布声明。3实例平均-0.781694；扩大20冻结训练实例seed111，原版重算112327.102389与正式一致，变体112326.592971，平均-0.509418，15/20改善。收益小且仅训练，未验证独立泛化或正式usage gate。直接以P静态真实到达概率替代D尾权重在3实例大幅变差，P低均值精确Binomial尾也未改善，均不提交。

### 5.6 Astra + Human insight@011 分支在 g015 的审核
##### `g015-complete-order-configuration-lp`：用完整订单分配列估计容量机会成本

- 操作：新增；目标：388；scope：`presolve`。
- 提出依据/局部验证见下。

**原始指令：**

> 在 presolve.py 中替换 _solve_flow_orders 的分数 x/y 设施费用松弛：对中小规模实例（K<=10、每单物品数<=12）用完整订单分配的配置LP及列生成求 usage/dual。对每个正需求组o=(q,j,d)，每列a是一份完整可行的item->facility分配，列费用C_oa=sum_i c[a_i,i,j]+sum_{k in used(a)} b[k,j]，包含实际使用fallback时的一次箱费。以订单流量z_oa为变量，约束sum_a z_oa=d_o、sum_{o,a:i分到k}z_oa<=S[k,i] (k>0)，z>=0；先以全fallback列保证可行。每次解稀疏master LP后，令lambda=-容量不等式marginal，alpha=订单等式marginal；定价时精确最小化 C_oa+sum_i lambda[a_i,i]，若 reduced_cost=该最小值-alpha_o<-1e-7，加入去重后的完整分配列。小K下可枚举非空设施子集，按每个item最低的c+lambda取分配并加子集箱费；用numpy批量计算这些子集的价格，避免Python对每列每item的大循环。无负reduced cost时，从master恢复usage与容量dual；保留原shadow_cap截断及现有 _compute_rate_shadow 的校准。给列生成设置有限迭代/规模上限（例如60轮）；未收敛或求解失败时使用原LP或已有受限fallback，不无限增加工作量。保留当前确定性/随机需求混合、场景数、采样seed、压力容量情景与penalty_params schema；返回的n_vars规模估计仍用sum((len(items)+1)*K)，不要因master列数变化而偷偷改变场景数。此标签只解决整单费用的流体近似，禁止顺带采用零dual守卫、调整压力cap倍数或改变D的非末期公式。

**提出依据：**

> 388在g015训练最优112321.301464，但现有x<=y松弛可将单笔订单设施使用分数化，容量dual受箱费近似影响。副本实现完整订单列LP，使用原D、同20个训练实例和seed111，平均cost=112314.926652（差-6.374812，12/20改善），basic003仍恶化139.707，故只是有证据值得尝试而非保证泛化。初版平均P约11.40秒/实例；向量化定价后2.73秒且20实例成本逐项完全相同。未重跑信息使用门槛，正式P变异、4个D适配及自动评估仍负责验证。零dual守卫、压力cap倍数与纯确定性/纯场景dual小面板均未显示更好的平均收益，不纳入本标签。

##### `g011-terminal-zero-opportunity-cost`：完成末期分配的实际使用设施箱费核算

- 操作：revise；目标：388；scope：`dispatch`。
- 提出依据/局部验证见下。

**原始指令：**

> 388的 _build_order_data 已令 t>=T-1 的惩罚严格为0；保留这一行为和当前非末期penalty_params解码。修复 dispatch.py 的 _solve_large_order：所有候选分配及开/关设施比较，统一以 sum_i adj[a_i,i] + sum_{a in set(assign)} b_sel[a] 评分，fallback仅在至少一件item实际分到它时收费。必须允许“新开真实设施并同时不再使用fallback”的联合变化，不能永久固定open_set含0后以red-b_new判断。小设施数可直接枚举可行设施子集；较大设施数至少将每个能覆盖整单的单设施分配作为起点，再用实际使用集合做有界开/关/交换搜索。保持库存可行性与exact小订单路径；不要通过忽略箱费或关闭标签来解决。

**提出依据：**

> 本轮checker确认388末期惩罚为0，但因large-order路径永久计fallback箱费而未结案；此次修订聚焦原标签剩余未落实的实际使用设施费用。15件合成末期订单、每件所有设施成本1、fallback箱费10、真实设施箱费5时，原dispatch选fallback成本25，单真实设施可行成本20。当前训练每单最多7件，此反例并非已有训练降幅来源；与新增P成本探索分开记录。268上的同名标签不变。

---

## 6. 结果解读：哪些信息最适合论文筛选
### 6.1 性能接近，但意见并不相同

独立 Astra 与 Human 的终点差最大仅 0.048544%，支持“本案例中 AI 专家能够达到接近 Human 的搜索终点”这一有限表述。两个 AI 版本回答的问题不同：

- **A（独立 Astra）**是最干净的“AI 是否能独立做专家工作”证据，适合主文优先使用。
- **I（Astra + insight）**检查 Human 的高层研究视角能否被 AI 推广到其他个体并形成代码级指令，不应与 A 合并成两个独立 AI 重复。

g005 和 g011 中，H 与 A 的有效建议都作用在相同核心父体上，但机制不同：

- **g005**：Human 修复既有影子价格在 P/D 之间的尺度传递；Astra 改价格的上游生成方式，用容量违反量加性更新并保留整组最优对偶价格。Astra 的三个直接实现均 10/10 配对改善，Δcost 分别为 142.668287、144.520451、144.659912。
- **g011**：Human 对齐库存保护的剩余期限；Astra 用完整订单配置 LP 重新估计容量影价。Human 最佳直接实现 341 的 Δcost=73.623949，Astra 四个直接实现改善 4.580252–5.456646。
- **g015**：Human 的广泛简化没有产生测试 cost 改善；Astra 的初始价格校准只有很小训练改善，直接配对测试为 −0.031619；I 的纯 D 切片与末期归零在 493 上十对完全持平。

在证据分 ≥2 的方向集合中，g005 和 g011 的 H/A 成功方向交集均为空，三个阈值下 Jaccard 在并集非空时均为 0；g015 两边都为空。说明本次 AI 不是简单复制 Human 的答案。

### 6.2 AI 专家实际完成了哪些“专家工作”

原始审核记录表明，独立 Astra 不只是写抽象评论，而是完成了以下操作：

1. 阅读 P、Artifact、D 和训练历史，定位具体函数与信息契约。
2. 构造并运行局部反例。例如 g005 零热启动单商品例中，原更新 40 轮后价格约 1.009e-6、对偶界约 10，而参考最优为价格 9、界 82。
3. 比较多个研究方向并保留负结果。例如 g011 的 horizon/有限差分 D 方案在局部实例上全部变差，因此未提交。
4. 将方向写成可执行的代码级标签，指定目标个体、scope、公式、保留条件和禁止并行改动。
5. 在后续审核中根据正式候选结果修订旧标签，而不是要求回退到已经较差的旧公式。

这些记录可以支撑“AI 能执行本实验所需的专家审查与引导流程”。它们不能单独证明 AI 在所有任务上与 Human 等价。

### 6.3 可用于结果段的谨慎中文底稿

> 从同一 Human 种群出发，独立 Astra 与 Human 在三个分叉节点的最终可用测试 cost 差分别为 −0.57、+52.48 和 −10.17，最大绝对差仅为 Human 同代值的 0.049%。因此，在本案例的搜索预算和停止规则下，AI 专家引导取得了与 Human 接近的终点。与此同时，两者并非重复相同干预：g005 的 Astra 主要改变稀缺价格的生成，而 Human 统一既有价格的编解码；g011 的 Astra 改完整订单配置的容量定价，而 Human 对齐剩余期限。证据分至少为 2 时，两节点的成功方向集合均不重合。该结果展示的是单一历史主干上的共同起点案例，不构成一般人机等价或因果替代结论。

---

## 7. 写作时必须保留的限制

1. 只有一条历史 Human 主干，每个分叉条件只有一次实现；三个 origin 不是多次独立完整运行。
2. 测试面板被用于事后逐代选胜者，不是预先冻结策略后的 untouched terminal test。
3. A/I 的 checker 与历史 Human 不同，E 的预算和 patience 也不同；分支完成代数不完全一致。
4. 专家额外调用不扣普通预算，因此相同普通预算不等于相同总 API/token/计算量。
5. I 臂同时增加整体 insight 和首次逐个体 `population_review` 要求，不能把差异只归因于提示文字。
6. 同一子代常同时改 P、D、求解器和价格校准。checker 结案只表示 checker 认为指令落实，不等于成本改善，更不等于因果归因。
7. 方向集合是事后人工编码的小集合；Jaccard=0 只表示本案例已编码成功方向不重合，不证明普遍存在人机分工或联合收益。
8. 历史起点经过重建，不能声称恢复原 Human 的 RNG、缓存和完整随机轨迹。

---

## 8. 原始证据索引与复现入口

| 内容 | 路径 |
|---|---|
| 分叉创建与历史边界 | `HUMAN_BRANCHES.md`、`HUMAN_HINT_BRANCHES.md` |
| 专家工作方式 | `sessions/human-astra-high-001-g005/expert_prompt.md`、`EXPERT_GUIDE.md` |
| 每次 AI 原始意见 | `sessions/<分支>/rounds/g000NN/feedback.json` |
| AI 局部反例和副本实验 | 对应轮次 `analysis_tmp/` |
| 每条分支完整总结 | `sessions/<分支>/RESULTS.md` |
| 底层运行 | `runs/<分支>/summary.json`、`events.jsonl`、`individuals/`、`llm_raw/`、`checker_calls/` |
| 无专家运行 | `run_evolution_controls.py`、`runs/human-evolution-001-gNNN/` |
| 逐代绘图数据 | `analysis/human_branch_tree_with_evolution/generation_best_cost.csv` |
| 新版英文 SVG 重画 | `plot_human_ai_shared_fork.py`；运行时间来自已有种群 checkpoint 和 `compare_test_populations.load_populations()` |
| 逐候选与逐次测试 | 同目录 `candidates.csv`、`tests.csv`、`cache/`、`code/` |
| 标签全谱系登记 | `expert_study/results/tag_register.csv`、`tag_summary.csv` |
| 父子配对与机制证据 | `expert_study/results/mutation_evidence.csv`、`directions.csv`、`codebook.md` |
| 方向集合与阈值敏感性 | `expert_study/results/overlap.csv` |
| 机制分析报告 | `expert_study/results/report.md` |
| 当前论文交接 | `paper/ToAdd/S-expert-identity.md`（相对项目根目录） |

只依据现有 CSV、分支配置和种群 checkpoint 重画新版英文 SVG，不调用模型、不重跑演化或测试。输出路径必须使用 `.svg` 后缀：

```bash
cd /DATA/disk0/xutianyi/projects/AlphaFulfill
PYTHONDONTWRITEBYTECODE=1 /DATA/disk0/xutianyi/conda_envs/fulfill/bin/python \
  experiments/02-design/LLM_expert_loop/plot_human_ai_shared_fork.py \
  --output HUMAN_AI_SHARED_FORK_EXPERIMENT.svg
```

脚本同时打印第三幅运行时间面板所选的 candidate、P/D 分量、总时间、训练 cost、合格候选数和种群规模，便于复核。

完整重放命令（会补做缺失测试，不是只重画）：

```bash
/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python \
  experiments/02-design/LLM_expert_loop/compare_human_branch_tree.py \
  --with-evolution-controls --max-generation 19 --workers 12 \
  --output experiments/02-design/LLM_expert_loop/analysis/human_branch_tree_with_evolution
```

本文档只整理已有记录，没有重新运行演化、补做测试或调用模型。
