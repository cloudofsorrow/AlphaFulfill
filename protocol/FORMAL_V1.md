# Formal V1：当前执行协议

以用户 2026-10-21 最后确认的数据与模型配置为准。机器参数源：
`experiments/01-capability/nohuman-formal-v1.json`。后续入口见 [后续实验流程](FOLLOWUP_WORKFLOW.md)。

## 搜索与数据

- 原始 no-human：Gemini `gemini-3.1-pro-preview` → GPT `gpt-5.5` → Grok `grok-4`，每模型三条轨迹，串行执行。
- 请求总并发上限分别为 10/4/10；适配阶段共享该限流器；评估并发 4。
- 训练只用现有 `static/data/instances/basic_20/basic_001–020`，eval seeds `[111]`。
- 不生成新实例，不使用 validation。已有 `basic_set/basic_081–100` 只用于事后测试。
- 初始化记为第 0 代，之后最多 20 代；种群 6，初始化 4 个 presolve 方向，维持至少 4 种 presolve。
- 每代 2 个 presolve mutation、2 个 dispatch mutation，新 presolve 配 2 个独立 adapter。
- 正常初始化约 12 次、每代约 8 次逻辑 generator 调用；硬上限 200，失败仍计入。
- Human/consistency 定向 mutation 占原槽位，不额外增加配额。固定 checker 为 `deepseek-v4-pro`，
  它不是人工反馈；checker 调用单独记账，不计入 200 次 generator 预算。
- 三个 generator 均为非流式，max tokens 40,000，timeout 1,200 秒，最多 10 次尝试。
  GPT reasoning effort 保持已测的 low；其余模型不额外注入 GPT 参数。
- 空正文（含只有 reasoning）是错误；普通/流式请求固定等待 5 秒重试，次数耗尽则失败。
  HTTP 实际重试与逻辑 generator 调用分开记账。

## 早停

- 第 1–14 代更新历史最好训练成本，不消耗 patience。
- 第 15 代开始计数；相对历史最好成本至少改善 0.1% 才算有效改善，绝对阈值 1e-6 仍保留。
- 连续 3 代没有有效改善就停止；无改善时最早第 17 代，最晚第 20 代。
- 当前是训练侧收敛规则，不宣称泛化监控。

## Human 反馈与分支

- 预注册审阅节点：第 5、10、15 代末；第 20 代没有后续搜索，不再审阅。
- 每次审阅 top 3，外加最多 2 个 checker 标记候选；每轮最多 30 分钟、最多 2 个结构化标签。
- 原始 no-human 可以先跑完；审阅只提供目标 checkpoint 当时的材料。
- 从同一完整 checkpoint 建 keep/反馈分支；两臂都统一重置 patience 并锚定同一训练成本。
- 继承已消耗预算，不重置调用计数。标签只改 scope/instruction/rationale 等反馈，不改规则、源码或配额。
- Human 第 5 代分支继续到其自身第 10 代再审阅，之后同理；不能拼接原始 no-human 的后续 checkpoint。
- 原始 no-human 后续轨迹不替代配对 keep 分支，尤其当复跑使用当前工程版本时。
- 当前工程代码与父版本有差异时，使用明确记录差异的 `record-current` 分支策略；
  严格逐版本复跑可用 `strict`，未恢复同版源码时拒绝执行。

## 终选与终测

- 默认最后三个完整代种群的并集；按保存的训练均值选一个，平分取 ID 小者。
- 用 `lock_training_selection.py` 锁定代码、指标和 checksum，明确标记 training-only。
- 锁定之后，再在现有 basic_081–100、模拟 seed 111 上做一次事后测试。
- 不按 test 结果挑个体、标签或 checkpoint；validation-only 选择器不用于当前无验证配置。

## 执行入口

- 当前 V7 no-human：`scripts/run_capability_nohuman.sh`。
- 队列与每三小时健康检查：`scripts/run_nohuman_queue.py`；日志在 `runs/operations/`。
- 自由策略对照：`prepare_free_policy_plan.py`、`run_free_policy.py`，本轮只实现、未启动。
- 审阅、配对复跑及 Harness 方案：[后续实验流程](FOLLOWUP_WORKFLOW.md)。

整个协议的实验参数以每次封存的 batch plan / run manifest 为准，旧结果不覆盖。
