# Astra 进化与 DeepSeek 专家反向分支实验 Guide

## 实验问题与分支设计

在 AlphaFulfill 的 V7 搜索里，由官方 API 的 `gpt-6-astra` 生成和变异候选，由本地 DSH 中的 DeepSeek V4 Pro 在指定代末做专家审核。要检验的是，在生成模型固定为 Astra 的条件下，DeepSeek 的结构化指导能否进一步降低履约成本或改善后段的成本与时间权衡。操作入口为同目录下的 `reverse_astra_deepseek/快速启动.md`。

用 Astra 从 g000 初始化一条主线，由 DSH 在 g005、g011、g015 审核。从每一代 **完成生成、评估、选择和 checker 后，本轮专家反馈提交前**的原生 checkpoint 派生一条无专家续跑。指导侧复用同一条主线后续轨迹，两侧均继续使用 Astra。

| 分叉 | DeepSeek 指导组 | 无专家组 | 计划续跑 |
|---|---|---|---|
| g005 | 从当前节点延续主线，g005 和 g011 以降 cost 为主，g015 审核时间和简洁性 | 在相同边界继续，无专家标签 | g006–g019，最多 14 代 |
| g011 | 从当前节点延续主线，g011 以降 cost 为主，g015 审核时间和简洁性 | 在相同边界继续，无专家标签 | g012–g019，最多 8 代 |
| g015 | 尽量保持 cost，缩短 P/D 时间并简化代码 | 在相同边界继续，无专家标签 | g016–g019，最多 4 代 |

主线到达各审核点时先保存无专家分支，再等待 DSH 提交反馈。主线后续审核可读取本线此前的分析和标签。三个无专家分支在主线结束后批量启动，沿用共同起点的候选源码、训练结果、RNG、缓存和账本，并清空影响后续变异的专家标签。g011、g015 的起点因此带有更早专家介入产生的代码。无专家续跑在对应边界执行与 v3 提交相同的 patience 重置，两侧共享 checker、普通计划和停止判据。

主比较为同节点的 **Astra + DeepSeek 指导** 与 **Astra 无专家**。三个节点来自同一条主干，作为三个阶段的案例报告。若有收益，可以说在本任务和协作协议下，DeepSeek 的指导能给 Astra 搜索带来增益。旧 Astra 专家结果提供历史参照。若要比较专家模型强弱或区分「有内容的指导」与「多给了搜索机会」，分别需要同一 Astra checkpoint 上的 Astra 专家臂，或匹配额外 P/D 任务数与目标选择规则的中性对照。v3 的普通预算相同，指导组实际请求数可更多。

## 原实验位置与实际记录

实验根目录为 `/DATA/disk0/xutianyi/projects/AlphaFulfill/experiments/02-design/LLM_expert_loop`。历史主干是 DeepSeek V4 Pro 生成器与 Human 专家协作的 g000–g019 轨迹。旧独立 AI 分支由 Codex 里的 Astra-high 审核，DeepSeek V4 Pro 继续生成。独立 Astra 和首次收到 Human insight 的 Astra 分别有三条分支，新实验对齐独立 Astra 的 v3 规程。A/I 的 checker 为 `gpt-6.1-sol`，历史 Human 主干的 checker 记录为 `gpt-5.5`。 [历史主干](sessions/deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify/) · [分支入口](HUMAN_BRANCHES.md) · [提示组入口](HUMAN_HINT_BRANCHES.md) · [完整实验记录](../../../HUMAN_AI_SHARED_FORK_EXPERIMENT.md)

| 旧独立 Astra 工作目录 | 共同起点 | 原自动段实测耗时 | 末代 |
|---|---|---|---|
| [human-astra-high-001-g005](sessions/human-astra-high-001-g005/RUNBOOK.md) | g005，10 个个体，继承 155 次生成 | 至 g011 约 4 小时 26 分、至 g015 约 1 小时 34 分、末段约 1 小时 18 分 | [g018 早停](sessions/human-astra-high-001-g005/RESULTS.md) |
| [human-astra-high-001-g011](sessions/human-astra-high-001-g011/RUNBOOK.md) | g011，12 个个体，继承 404 次生成 | 至 g015 约 2 小时 11 分、末段约 1 小时 31 分 | [g018 早停](sessions/human-astra-high-001-g011/RESULTS.md) |
| [human-astra-high-001-g015](sessions/human-astra-high-001-g015/RUNBOOK.md) | g015，10 个个体，继承 614 次生成 | 末段约 2 小时 9 分 | [g019 完成](sessions/human-astra-high-001-g015/RESULTS.md) |

耗时来自对应 `control/<id>/worker-*.log` 的 `elapsed_seconds`，仅为旧自动段的墙钟时间。旧操作是在 `sessions/<id>/` 运行 `codex`、选择 Astra/high 并提交目录中的 `启动prompt.txt`。该目录保存审核和报告，`runs/<id>/` 保存真实 V7 产物，`control/<id>/` 保存权威控制状态、输入与审核回执。旧导入根据当代成员、候选源码和训练指标重建状态，随机状态使用冻结 seed 新建，缓存为空，训练输入使用当前冻结的 basic_20。当时可核对共同种群，历史主干缺少原生 checkpoint、完整 RNG 和可认证训练输入快照。 [g005 启动提示](sessions/human-astra-high-001-g005/启动prompt.txt) · [g005 导入证据](sessions/human-astra-high-001-g005/notes/import-provenance.json) · [旧主干导入代码](human_branch_import.py#L127)

旧 Evolution 对照清空 Human 标签，保留 checker，普通调用预算无上限，所有阶段用 `patience=3` 和最低训练 cost 判停。新无专家组按下表对齐 v3 的阶段和停止判据。 [旧对照实现](run_evolution_controls.py#L36) · [旧分支测试结果](analysis/human_branch_tree_with_evolution/)

## 冻结的 Evolve 设置

### 代数、预算和选择

| 目标代 | 本段 | 普通生成累计上限 | 选择目标 | 自动停止 |
|---|---|---:|---|---|
| g005 | g000 初始化及 g001–g005 | 300 | cost，`select_tol=0` | 关闭早停 |
| g011 | g006–g011，共 6 代 | 700 | cost，`select_tol=0` | 关闭早停 |
| g015 | g012–g015，共 4 代 | 2000 | cost，`select_tol=0` | 关闭早停 |
| g019 | g016–g019，最多 4 代 | 1300 | cost、dispatch time、presolve time，`select_tol=0.005` | `patience=2` |

预算是累计上限，跨阶段和恢复均沿用账本。1300 低于上一阶段的配置上限 2000，阶段切换时以实际已扣调用校验，含断点后已保留的普通请求。若已超过 1300，记录被冻结计划阻塞的位置和消耗。早停配置 `min_iters=3`、绝对容差 `1e-6`、相对容差 0；末段复用 v3 的多目标早停实现。g018 允许成为实际终点，g018 与 g019 均无审核。每段最多运行 86,400 秒，1,800 秒无日志提示用于排查进度。 [冻结 plan](sessions/human-astra-high-001-g005/plan.json#L25) · [预算切换](formal_loop_decision.py#L472) · [早停实现](decision_engine.py#L1906)

### 训练和生成超参数

| 项目 | 设定 |
|---|---|
| 实例与随机性 | `static/data/instances/basic_20`，20 个实例，arrival seed 111，evolution seed 2026111101，无 validation |
| 种群与初始化 | `pop_size=12`、`elite=2`、tournament=3、guided presolve init=6、最少 4 种 presolve 方法、`simple_non_dlp` 初始 baseline |
| 每代生成 | 4 个普通 P mutation、4 个普通 D mutation，每个新 P 最多 4 个 D adapter，名义普通调用 24 次/代；初始化名义 30 次，失败、跳过和多样性补充影响实数 |
| 并发 | `llm_concurrency=12`、`adapt_concurrency=12`、`eval_concurrency=4`，均为单 run 设置 |
| 评估 | 单候选 300 秒，COPT，DLP regret、usage gate 开启；`min_random_info_gain=0.005`、`random_info_gain_growth=0.001` |
| Astra 生成请求 | 官方 Responses API、流式、2400 秒读取超时、推理强度 high，省略 `max_output_tokens`，请求失败时切到另一把 Key；`max_helpers=5`，P 可查看配对 D 的完整代码 |
| Checker | `gpt-6.1-sol`，batch size 16，关闭自动 repair，独立记账 |
| 专家标签与调度 | 普通 4P/4D 保留。同一个体同 scope 的 active 标签合入一次额外变异。额外名义请求为 `5 × 带 P 标签个体数 + 带 D 标签个体数`；both 同时计入。额外任务计入 `api_calls`，普通生成才扣 `budget_api_calls` |

冻结一份训练面板和一份规则给整条 Astra 指导主线及无专家续跑。**本方案选旧独立 g005 分支的规则**，它是三个历史分叉中最早的冻结版本。旧独立 g011 允许批准的科学计算导入，g015 进一步加入 Artifact 访问、尺度/时间一致性、schema ID 等要求，三个版本哈希各异。统一使用 g005 规则能保留最早节点的契约，避免把历史后段的规则修订带入新主线。 [g005 规则](runs/human-astra-high-001-g005/rules.md) · [g011 规则](runs/human-astra-high-001-g011/rules.md) · [g015 规则](runs/human-astra-high-001-g015/rules.md)

历史 plan 记录了 `temperature=0.9` 和 `thinking_budget=16000`。本地 DeepSeek thinking 和 GPT 推理路径均省略 temperature，16,000 的 thinking budget 只在 Claude 分支构造 payload 时使用。Astra 请求按实际服务商接口核对有效配置。旧工作台以 8 分钟/生成请求作首次估算。新工作台以获授权后的 Astra 实测更新，按 P → D → 适配的串行阶段及各阶段并发批次估算，再加入评估、checker、重试和审核时间。核算进度以代数和 checkpoint 为界。 [旧请求参数](sessions/human-astra-high-001-g005/plan.json#L72) · [请求构造](decision_engine.py#L1952) · [采样参数处理](../../../static/src/utils/llm_client.py#L129) · [旧估时规程](sessions/human-astra-high-001-g005/AGENTS.md#L7)

## 工作台与实现入口

`reverse_astra_deepseek/` 是母本。用其中的 `make_copy.py --number 001` 生成相邻的 `reverse_astra_deepseek-001/`。不同编号的副本各自初始化运行目录和冻结状态，复用母本唯一的本地 Key 文件。进入副本的 `sessions/astra-deepseek-001/` 后启动 DSH，正式话术和测试命令见该目录的 `快速启动.md`。

```text
reverse_astra_deepseek/  母本、生成器与唯一 API 配置
reverse_astra_deepseek-001/
  astra_api.py  Responses 流式请求、Key 切换和传输记录
  evolve.py  V7 原生初始化、阶段执行、断点恢复
  run_experiment.py  工作台、审核、分叉、控制续跑
  sessions/astra-deepseek-001/  快速启动、指令、审核材料和报告
  control/<run-id>/  冻结输入、指令哈希、状态和审核回执
  runs/astra-deepseek-001/  Astra 指导主线
  runs/astra-evolution-001-g{005,011,015}/  无专家续跑
  tests/api_smoke.py  官方 Astra API 测试
  tests/dsh/  DSH 离线能力测试
```

每轮先看当前 `packet/STAGE_GOAL.md`、`DECISION_BRIEF.md`、完整种群与训练记录，依据当前证据独立决定要改什么。允许通过 `analysis` 在副本上做同面板消融、反例或对照，单次最多 600 秒。新增用 `tags`，修订用 `tag_actions/revise`，checker 决定结案。提交后核对回执中的 `code_and_metrics_unchanged=true`。每个审核点的候选和历史材料截止到该节点，独立测试留给事后重放。DSH 遵守工作目录约定和包装器哈希检查，系统级路径限制由本机 DSH 权限决定。 [旧工作台](sessions/human-astra-high-001-g005/AGENTS.md) · [v3 操作清单](templates/expert_prompts/v3-expert-guide.md) · [分析执行器](expert_analysis.py#L21)

Astra worker 在每次启动或恢复阶段时读取本地文件的 `api_keys` 数组。请求失败后使用其余 Key 重试同一 prompt。请求只记录槽位编号和安全的错误类别。全部 Key 都失败时暂停并留存断点。原 `gpt-6.1-sol` checker 继续使用原有 `CONFIG.api`，在每次续跑核对 endpoint。DeepSeek 由 DSH 调用，专家用量来自 DSH 可用记录。

| 工作 | 代码位置 |
|---|---|
| 阶段与参数 | `reverse_astra_deepseek/run_experiment.py` 的 `plan_for` 继承 `templates/formal_human_decision.json`，覆盖角色、审核任务和 Astra transport |
| 原生 Evolve | `reverse_astra_deepseek/evolve.py` 的 `execute_stage` 使用 `decision_engine.py`、`ManagedRun` 和 V7 的训练/评估逻辑 |
| 工作台和分叉 | `reverse_astra_deepseek/run_experiment.py` 的 `ReverseSession`、`prepare_control` 复用 `formal_loop_decision.py` 的审核协议与 `scripts/clone_branch.py` 的 checkpoint 克隆 |
| 控制续跑 | `reverse_astra_deepseek/run_experiment.py` 的 `controls` 复用相同阶段、搜索引擎和早停配置 |
| 结果重放 | `compare_test_populations.py --run LABEL=RUN_DIR`，具体四条 run 参数见快速启动 |

## 结果口径与解释

沿用旧图的独立重放面板 `basic_test20/basic_081`–`basic_085` × arrival seeds 111、222。每个候选在完整 10 对实例和 seed 上求平均，取各代存活候选的最低均值，同值按 candidate ID 决胜。缺项候选不取部分均值，早停曲线止于实际末代。报告每个分叉的同代差值 **Δcost = Astra 无专家 cost − Astra + DeepSeek cost**，正值表示指导组成本更低。末端成对比较取双方最后共同完成代，并单独记录各自终点、停止原因和调用量。这个逐代最小值沿用旧图的搜索曲线口径。如果要报告可部署单个策略的泛化成本，需先用冻结的训练规则选出策略，再独立重放。 [原评估协议](analysis/human_branch_tree_with_evolution/analysis_protocol.json) · [聚合代码](compare_human_branch_tree.py#L49)

同步记录每个节点的专家阅读和分析时长、指令/修订、进入生成 prompt 的证据、父子代码、checker 结论，普通与额外生成次数、传输重试、token 和墙钟时间。沿用旧机制分析时，把同实例同 seed 的父子配对变化和分支总体变化分别报告。g015 后同时报告 P+D 时间。按旧图选取当代训练 cost 在最佳值的 0.5% 容差内、评价无错误、usage gate 通过且两项计时完整有效的候选，取同一候选的最短 P+D，同值按 candidate ID 决胜。使用已保存的训练计时。 [原评估与机制证据](../../../HUMAN_AI_SHARED_FORK_EXPERIMENT.md#16-事后测试曲线和机制编码)
