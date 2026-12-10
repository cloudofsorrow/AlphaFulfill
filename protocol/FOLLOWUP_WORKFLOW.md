# 后续实验顺序与代码入口

本轮交付只包含代码、准备工具与方案；没有启动新的付费实验。当前 V7 no-human 队列继续运行。

## 1. 顺序

| 顺序 | 工作 | 数据与选择 | 产出 |
| --- | --- | --- | --- |
| 当前 | 三个 backbone 的 V7 no-human | basic_001–020；模拟 seed 111；无 validation | 完整种群、20 代以内轨迹、checkpoint、原始调用 |
| 下一步，可与打标准备并行 | 自由整策略 no-human ablation | 同一训练数据、模型、预算、种群和停止规则 | `results/02-design/R-two-stage-search/<batch>/` |
| no-human 完成后 | 导出第 5/10/15 代的审阅包 | 只显示目标 checkpoint 的 top 3 + 至多 2 个 checker 标记候选 | 专家标签；不给后续结果 |
| 标签确定后 | 同 checkpoint 的反馈/无新增反馈分支 | 同一完整种群、已消耗预算、RNG、代码版本和早停 reset | 配对轨迹与反馈变更证据 |
| 然后 | 替换反馈内容的扰动分支 | 使用同一套 replay 工具；扰动内容另定 | 多臂对照，不覆盖原始轨迹 |
| 独立 baseline | Harness 自由探索 | 同样训练信息和 policy 接口；单独的 agent 沙箱 | 完整会话、提交、工具/模型/评估账本 |
| 每条搜索结束后 | 固定 terminal policy，再统一事后测试 | 默认最后三代种群并集，按已记录训练成本选；测试只用 basic_081–100 | 锁定 selection 与 held-out 报表 |

主表：手写 baseline、V7 no-human、V7 + human、自由策略、Harness。机制表：同 checkpoint 下不同反馈内容。
先获得搜索与标签，再做匹配分支；不要等所有 human 分支结束才开始自由策略对照。

没有 validation，因此训练 early stop 不代表泛化监控；终选也明确标为 training-only。
真正的 human 多轮链为：自身第 5 代反馈 → 该分支第 10 代反馈 → 该分支第 15 代反馈。
不能每一轮都跳回原始 no-human 的第 10/15 代拼接。

## 2. 自由整策略臂

入口：`scripts/run_free_policy.py`，引擎位于 `static/src/evolve_free/`。V7 搜索算法没有被替换。

- 一次 LLM 调用生成一个完整 Python 文件；允许任意长度、helper、class、文件级初始化和单次模拟内的状态。
- 唯一在线入口仍是 `dispatch(q, j, S, rng, artifact, t, T)`，输出仍为 item → facility 的 dict。
  本臂 artifact 始终为 `None`；完整静态 `inst` 与原 dispatch namespace 一样可用。
- 初始化候选沿用主实验相同的 OR 方向轮换；mutation 提示沿用同一组 OR 方向作为可选思路。没有分阶段变异/适配、artifact 通道约束、
  信息增益/learnability 淘汰或 presolve 多样性配额。保留任务语义、只读输入与执行边界。
- 每个 instance/模拟 seed 都重新编译 Python 文件，避免状态串到下一次独立模拟。
- 同一手写初始 baseline、tournament、elite 生存选择、种群 6、最多 20 代、训练 seed 111。
- 当前 V7 初始化通常花 4×(1+2)=12 次 generator 调用；每代通常花 2×(1+2)+2=8 次。
  计划构建器据此给自由臂 12 个初始化候选、每代 8 次整程序 mutation；总预算仍为 200，
  重试另记，不把预算用完作为强制目标。失败同样消耗逻辑调用预算。
- checker 仍为固定 DeepSeek，但审阅契约改为一般程序语义与自身注释一致性，不能因为没有 artifact
  而判错。它只审阅、不另加修复调用。模型、checker 调用和原始响应均可追踪。
- `presolve_time_sec` 是兼容字段，在本臂表示文件级初始化时间；跨方法报告应注明，不冒充独立 presolve。

这是一项**整组 OR 搜索设计的消融**，还包含通道、门槛、状态自由度的变化；不能将差异单独解释为
“只拆开/合并两个 mutation operator”的因果效应。若以后要拆得更细，再新增单因素臂。

准备计划不会调用模型或运行模拟：

```bash
python scripts/prepare_free_policy_plan.py \
  --out experiments/02-design/free-policy-plan.local.json
python scripts/run_batch.py experiments/02-design/free-policy-plan.local.json \
  --out-dir results/02-design/R-two-stage-search/free-policy-001 --dry-run
```

以后决定执行时才去掉 `--dry-run`。支持 `--models gemini-3-1-pro-preview` 单独准备一个 backbone。
模型顺序、重复次数、API 配置、最大并发 10/4/10 都来自现有 backbone 配置。

## 3. 打标与指定 generation 复跑

### 审阅包

```bash
python scripts/export_review_packet.py \
  --source-run SOURCE_RUN --generation 5 \
  --blind-id case-A --out-dir runs/reviews/case-A-g005
```

只向专家提供输出下的 `packet/`。`source.private.json` 由操作者保管，包含原始 run 及 checkpoint
映射。审阅包不带后续代、完整 LLM 提示词、模型名或响应 ID；代码本身仍可能暴露风格，不能承诺完全盲化。

### 准备配对分支

编辑 `experiments/03-mechanism/replay-spec.example.json` 的副本：

- `reference_arm` 指定对照名，每个 arm 有独立名字。
- `decision=keep`：保留该 checkpoint 已有标签，不新增反馈。
- `decision=replace`：`targets[].individual_id` 必须存在于该代种群。
  `targets[].tags` 是该个体标签的**完整替换列表**；空列表清空，其他个体不变。
  若只扰动一条标签，应在列表中保留其他需继承的标签。
- 标签内容、neutral/shuffle/错误反馈等扰动方法不预先代填。示例里的 ID 与 instruction 均是占位符。

```bash
python scripts/prepare_replay.py \
  --source-run SOURCE_RUN --generation 5 \
  --spec MY_SPEC.json \
  --out-dir results/03-mechanism/R-pivotal-branch-repair/case-A-g005
```

准备操作不会调用模型。要求源 run 已结束或暂停并释放锁；正在运行的父 run 不会被修改或强制停掉。
只有 journal 已提交的 `generation_complete` 可以作为起点。保留种群、谱系、缓存、局部 RNG 状态、
ID 计数和已花费调用数；从 g+1 开始，而不是重复跑 g。

每个分支的 `parent.json` 指向确切的父 checkpoint 路径/哈希；`parent_evidence/` 只保存该 checkpoint
及此前的 journal。未来代的 checker、validation 和种群不复制。`feedback_change.json` 与 append-only
`human_review` 事件记录替换前后内容，随后生成新的不可变 checkpoint。

所有臂都将早停 patience 归零，并锚定相同训练成本，包括 keep 臂。总预算保留已花费部分，
不会给每个分支重新送 200 次。`--max-iters` / `--max-api-calls` 可以显式约定新的共同上限，
不能小于起点/已消耗部分，且必须留出可继续运行的空间。

默认 `--code-policy record-current`：允许使用现在的工程代码续跑，但记录父源码 → 当前源码的差异，
每个臂在同一代码下启动。`--code-policy strict` 要求与父源码完全一致，否则拒绝准备。
数值环境、数据和规则仍要求一致；resume 还会核对 endpoint。原始 no-human 后续轨迹不自动当成
等价对照：正式配对比较使用同一起点、同代码、同 reset 的 keep 分支。
LLM 服务端随机性不能由本地 RNG checkpoint 保证逐字复现；保存 prompt/response/重试用于复核。

### 以后执行与记录

```bash
# 默认只检查并打印命令。
python scripts/run_replay.py COMPARISON_DIR
# 只有显式 --execute 才串行调用模型。
python scripts/run_replay.py COMPARISON_DIR --execute
# 导出对齐的训练轨迹，不调用模型或模拟器。
python scripts/compare_replays.py COMPARISON_DIR
```

结构：

```text
COMPARISON_DIR/
  spec.json                 # 原始反馈方案
  plan.json                 # 同一父 checkpoint、arm 与续跑命令
  preparation_state.json    # ready 才允许执行；失败不悄悄重用
  branches/<arm>/           # 独立 managed run、checkpoint、调用及策略
    parent.json
    parent_evidence/
    feedback_change.json
  execution.json            # 每次启动/退出记录
  <arm>.log
  trajectories.csv          # 按 generation 对齐，含新增调用量与相对对照成本
  comparison.json           # 状态与结果；ready/pending 不伪装为完成结果
```

当前反馈复跑入口针对 V7；自由策略的人类反馈 mutation 尚未实现，工具会明确拒绝该组合。

## 4. 无验证集时如何终选

```bash
python scripts/lock_training_selection.py \
  --run-dirs COMPLETED_RUN_1 COMPLETED_RUN_2 \
  --out results/01-capability/R-operational-value/selection-001.json
```

默认最后三代完整种群并集，按保存的训练均值选一个，平分取最小 ID；不重跑训练、不读测试。
输出明确写 `selection_basis=training`。原 `select_terminal.py` 仍是 validation-only 工具，不能把
训练集硬传作 validation。新 selection 可直接送给已有 baseline 对比器，后者已支持 free-policy。

以后准备终测子目录时才执行下列命令，它只复制现有实例，不生成新数据：

```bash
python scripts/stage_basic_test20.py --out-dir static/data/panels/basic_test20
python static/scripts/eval/compare_individuals_baselines.py \
  --selection results/01-capability/R-operational-value/selection-001.json \
  --suite heldout=static/data/panels/basic_test20 --seeds 111 --processes 1 \
  --out-dir results/01-capability/R-operational-value/heldout-001
```

不要直接把 `basic_set` 根目录传给对比器，否则会评估其中所有实例，包括训练范围。
终测不反过来选标签、候选或 checkpoint；如果多条方法都要进同一主表，先统一锁定各自策略再终测。

## 5. Harness

见 [Harness 沙箱方案](HARNESS_BASELINE.md)。目前实现任务材料准备，不会自动启动 agent，
也不会把普通目录或 Python AST 检查冒充为沙箱。Harness 的产品/模型、执行镜像、token/时间预算
待确定后再接实际 runner；反馈扰动文本和事件抽样规则也保留待定。
