# LLM_expert_loop

**一次人工整体意见辅助组：** [HUMAN_HINT_BRANCHES.md](HUMAN_HINT_BRANCHES.md)。生成时加 `--initial-human-hint`，仅起点提供对应人工视角，Astra 逐个分析种群并自主形成标签，后续恢复原 v3 流程。

**当前 Human 路线分叉入口：** [HUMAN_BRANCHES.md](HUMAN_BRANCHES.md)。`create_human_branches.py` 默认生成 v3-cost-decisions，支持 g005/g011/g015 起点，采用额外专家变异与独立预算计数。下面的 v1/v2 入口保留供旧协议复用，不自动升级已有 session。

让一次 Codex 对话中选定的 Astra 担任外部专家。V7 仍负责自动生成、仿真、选择及 checkpoint；Astra 在指定代末阅读完整材料并提交结构化建议。另允许读取故障日志、提出暂停和恢复请求。**本次交付不启动真实 API 实验。**

这里是新的 pilot 实验条件：完整种群、全部训练实例、截至节点的历史和完整可用日志可见，generator 身份不盲化。它与 Formal V1 的 top 3 + 最多两个 checker 候选的人类盲审条件不同，不能直接把两者差异归因于专家身份。

测试结果、工作台体验检查和已知限制见 [VALIDATION.md](VALIDATION.md)。

## 下一次创建 cost 优先的专家副本

统一入口为 `formal_loop_versioned.py fork-review`，计划使用 `templates/formal_cost.json`。通过 `--prompt-version v1-basic` 选择简要指导，或 `--prompt-version v2-om-deep` 选择深入 OM 分析；**不传时默认 v2-om-deep**。两版原文、历史出处和差异见 [专家指导版本](templates/expert_prompts/README.md)。生成器将所选原文冻结为 expert_prompt.md 并写入 AGENTS.md，同时在 plan/config 中记录版本与 SHA256。新版允许独立验证，RUNBOOK 自动给出对应命令。

在仓库根目录执行以下命令才会实际创建副本（本次更新不执行）：

```bash
/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python experiments/02-design/LLM_expert_loop/formal_loop_versioned.py \
  --session <新副本ID> fork-review --source-session <父任务ID> --generation 5 \
  --plan experiments/02-design/LLM_expert_loop/templates/formal_cost.json
```

从经校验的 g005 审核前快照分支，不导入后续结果；保留已发生调用的预算记录。每次初始化冻结当时的包装器和说明，现有目录不会自动获得新版协议；不要通过修改旧哈希强行升级已有任务。

旧入口 `formal_loop_unrestricted.py`、`formal_loop_cost.py` 和旧模板保留原样，已有 session 继续使用各自 RUNBOOK 的入口。尤其 cost-002 仍绑定 formal_loop_cost.py，不能换成新包装器执行。

## 文件与权威来源

```text
LLM_expert_loop/
  expert_loop.py                 包装器；真实启动必须 --execute
  offline_rehearsal.py           禁止网络的流程演练，使用合成回复
  templates/pilot.json           2 代 → 审核 → 再 1 代的模板
  templates/AGENTS.md            专家角色与操作边界
  tests/test_expert_loop.py      离线契约与恢复测试
  sessions/<session-id>/         给 Codex 打开的独立工作目录
    AGENTS.md / RUNBOOK.md
    plan.json / status.json
    rounds/g00002/packet/        全种群、训练数据、历史、日志
    rounds/g00002/feedback.json  Astra 可写
    rounds/g00002/review.md      Astra 可写
    rounds/g00002/receipt.json   包装器提交回执副本
    rounds/g00003/packet/        结束时材料；不再审核
    runtime/                    按 logs 或运行心跳刷新的脱敏日志副本
    incidents/<attempt>/        故障快照与诊断笔记
    notes/                      专家笔记
  control/<session-id>/          包装器权威状态、冻结输入、审核基准、回执
  runs/<session-id>/             原有格式的 V7 run，权威实验记录
```

底层 `runs/<id>` 保持 manifest、inputs、individuals、checkpoints、events、human_tags 等原格式。不会把专家目录的源码或指标复制回去。仅反馈中的白名单字段能写回底层标签；保留字段名 human_tags，以 source/reviewer 区分 Astra Expert。

control 应放在 Expert 实际不可写的边界内。当前本地实现将目录分开、冻结 SHA256、拒绝不合法状态和篡改；**不提供 OS 沙箱或防恶意用户的认证服务**。同一用户若能改控制基准或包装器，仍能绕过检测。AGENTS.md 是行为约定，SHA256 是静态篡改检测，不证明中间从未改过又恢复。真实部署可用权限配置、独立账户或服务进一步隔离；当前 pilot 不声称已经落实。

## 已初始化示例

- `sessions/deepseek-astra-pilot-004/`：正式 pilot 待启动工作台。generator/checker 为 deepseek-v4-pro，专家由操作者在 Codex 选 Astra；包装器不调用或切换专家模型。
- `sessions/offline-walkthrough-001/`：离线走通的示例，查看 OFFLINE_REPORT.json。使用真实 V7 runner、仿真器、checkpoint、反馈写入和恢复，但模型回复、checker 判定为合成数据，learnability gate 为测试替身。它不是 DeepSeek/Astra 实验结果。

仅需打开所选 session 子目录，给 Codex 的入口任务可以是：

> 你担任本工作台的 Astra Expert。阅读 AGENTS.md、RUNBOOK.md、plan.json，先通过包装器检查状态。按 RUNBOOK 执行已授权的阶段，审核时阅读全部 packet，写 review.md 和 feedback.json，再提交。正常审核和故障诊断分开记录。本次只检查初始化与预览，不执行 --execute。

后续真实启动时，应由用户明确授权执行该冻结计划；用户的新授权优先于模板里“当前不启动”的说明。

## 初始化与预览（无 API）

以下命令在 AlphaFulfill 根目录执行。选择具备现有项目依赖的 Python；本机验证使用 `/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python`。初始化会把此解释器路径记入 session。

```bash
python experiments/02-design/LLM_expert_loop/expert_loop.py --session my-astra-pilot init
python experiments/02-design/LLM_expert_loop/expert_loop.py --session my-astra-pilot status
python experiments/02-design/LLM_expert_loop/expert_loop.py --session my-astra-pilot advance
```

初始化解析真实 runner 参数、冻结训练面板和源码哈希，生成工作台；不会执行仿真、API、checker，也不会创建底层 run。重名拒绝覆盖。`advance` 默认只返回下一段的 argv。模板可复制后通过 init --plan 指定；节点和 runner 参数应在初始化前确定。

Pilot 使用 basic_20、模拟 seed 111、pop_size 3、1 个初始 presolve、每代各 1 个 presolve/dispatch mutation、1 个 adapter、累计 generator 预算 20，关闭 early stop 以确保测试 2→3 节点流程。checker 调用另外记账。它是小流程 pilot，不是 Formal V1 的完整参数。预算不足仍会提前结束，不保证生成候选一定通过信息价值门槛。

API 保持现有 `static/src/config.py` 的 CONFIG / `LLM_*` 配置与路由，不写新 endpoint/key，不显示凭据、不创建 .env。后台继承启动包装器的环境变量。仅指定模型为 deepseek-v4-pro。第一次真实执行仍需确认现有端点支持该模型；这里没有做真实连通性验证。

## 后续真实操作（本次未执行）

```bash
# 明确取得真实启动授权后，才使用 --execute。
python experiments/02-design/LLM_expert_loop/expert_loop.py --session my-astra-pilot advance --execute
python experiments/02-design/LLM_expert_loop/expert_loop.py --session my-astra-pilot status
python experiments/02-design/LLM_expert_loop/expert_loop.py --session my-astra-pilot logs
```

advance 后台启动包装器 worker，再启动原 runner。正常段以累计 --max-iters 2 为界；审核提交后下一段使用 --resume --max-iters 3，调用预算不重置。正在运行、等待审核、终止状态均拒绝重复启动。

进程退出后检查完整 checkpoint：必须恰好达到目标代才进入审核。提前耗尽预算记 api_budget；正常退出却未达目标记 early_stop。该判断针对当前 runner 的退出行为，未知异常退出归入 failed。最终第 3 代仅导出结果，不要求反馈。

## 审核材料与反馈

packet 包含完整当前存活种群源码和保存的评估结果、逐实例 trace（如已有）、random/shuffled 指标、运行时间、训练面板及可读的 training_summary.json（形状、数值范围、样例及元数据）、接口/仿真语义、规则、搜索统计、presolve/consistency/人工反馈历史，以及截至当前运行段的可用日志。没有测试集和未来代。trace 缺失或缓存复用明确标记，不额外评估。历史淘汰候选通过现有日志/历史记录展示，不默认复制所有淘汰程序。

当前只支持从活跃流程的最新已完成节点导出；不接受对一条已经跑到未来的 run 直接复制最新完整日志，再伪装成历史节点审阅材料。

工作台初始化的 feedback.json 默认是 blocked 占位，必须由专家明确改成 tag/no_action。例：

```json
{
  "schema_version": 1,
  "review_id": "my-astra-pilot-g00002",
  "generation": 2,
  "checkpoint_sha256": "从本轮 packet/index.json 原样填写",
  "decision": "tag",
  "tags": [{
    "id": "inventory-opportunity-cost",
    "candidate_ids": [1],
    "scope": "dispatch",
    "title": "考虑稀缺库存的机会成本",
    "instruction": "比较发货方案时同时考虑稀缺库存留给后续订单的价值。",
    "rationale": "应替换为对本轮代码、训练指标的具体分析。"
  }],
  "rationale": "应替换为本轮整体判断依据。"
}
```

candidate_ids 必须来自本轮 index；最多两条标签，可分别作用于多个当前个体。no_action/blocked 的 tags 必须为空。未知字段、过期 checkpoint、非法候选和重复标签 ID 都会拒绝。

```bash
python experiments/02-design/LLM_expert_loop/expert_loop.py --session my-astra-pilot submit --feedback experiments/02-design/LLM_expert_loop/sessions/my-astra-pilot/rounds/g00002/feedback.json
python experiments/02-design/LLM_expert_loop/expert_loop.py --session my-astra-pilot advance
```

提交整轮标签只产生一个 human_review 事件、一个审核 checkpoint、一次 patience reset。no_action 同样 reset。重复提交同一内容返回原回执；不同内容拒绝。日志、代码与指标不允许借此修改。事务中断后使用同一反馈重提，复用已有事件，避免重复标签和重复 reset。

## 完整性检查

导出时在 control 保存 packet 与底层 run 的完整文件集及 SHA256（含隐藏文件，拒绝链接与特殊文件）。提交前要求两者保持一致，且源码、训练输入、工作台指令没有变化；增加文件、删除、修改都拒绝。失败进入 integrity_failed，不能通过 advance 绕过。

合法反馈写入后允许 human_tags、相关 result.json 的 human_tags 字段、新 checkpoint、summary、索引及日志事件更新；校验历史 checkpoint、个体源码、原指标及其他元数据保持不变，再使用现有 verify_run 校验和封存。基准和权威回执不从工作台读取。

## 故障、暂停、恢复

worker 每两秒刷新状态和日志副本，记录 heartbeat、runner PID、阶段耗时、最后文件活动。stall_notice 只提醒，不把无日志直接当死循环。整体 stage_timeout 到期才终止该 worker 启动的 runner 进程组；先 SIGTERM，十秒无退出再 SIGKILL。候选和 API 仍使用原引擎的任务超时/重试机制。

```bash
python experiments/02-design/LLM_expert_loop/expert_loop.py --session my-astra-pilot pause --reason '等待余额恢复或调查任务超时'
python experiments/02-design/LLM_expert_loop/expert_loop.py --session my-astra-pilot advance --retry
# 确认故障解除并已有恢复授权后，才加 --execute。
```

HTTP 401/402/403 等日志信号归入 waiting_external，其余失败保留故障快照。分类是帮助诊断的文本启发式，专家需阅读日志，不能把它当作 API 余额的权威查询。没有后台无限重试或自动更换模型/端点。

恢复沿用最近完整代 checkpoint，保留已花费调用，不承诺从某条卡死语句继续。worker 丢失时 status 会检查进程存活；runner 仍活着时仅警告，不重复启动。僵尸/PID 检查用于保守诊断，不是跨主机任务调度；机器重启后的恢复需再次检查。

retry 预览不修改底层文件。只有 --retry --execute 会在持锁后调用原有 journal 尾部恢复逻辑，再验证输入/源码。截断的最后一行被归档；内部 journal 损坏仍拒绝恢复。worker 在首次创建底层 run 前检查既有 URL/key 是否存在，不显示密钥，也不主动发送连通性请求。runner 已成功到达节点、但包装器来不及更新状态时，status 会校验并完成该节点导出，避免重复运行。

runtime 日志、packet 文件和固定工作台指令设置为 0444；包装器刷新日志时通过替换文件更新。模型可读取完整脱敏日志。使用者拥有同一 OS 账户时仍能 chmod，因此文件权限不是强安全边界，提交前另外检查哈希。原始日志仍保存在底层 run/control；包装器不会把工作台日志写回。脱敏采用环境密钥值、常见 key/bearer 模式，不保证识别任意格式的隐私文本，不应将未经检查的材料对外发布。

候选崩溃按候选失败处理，不手改个体。小规模工程故障按 AGENTS.md 自主诊断、最小修复、验证并断点恢复；涉及冻结源码须留痕并经过受控修复/分支，不能直接篡改哈希绕过校验。外部条件不足时等待，只有不可修复且阻塞整个实验的重大问题才终止。

## 离线验证

```bash
python -m pytest -q experiments/02-design/LLM_expert_loop/tests/test_expert_loop.py
python experiments/02-design/LLM_expert_loop/offline_rehearsal.py --session another-offline-demo
```

离线演练用 socket 拒绝网络，真实调用原 runner 和仿真器，仅替换模型回复、checker 和 learnability 判定。完成 2 代、两条反馈一次提交、重复提交验证、恢复至第 3 代，验证下一代 prompt 包含反馈、预算累计、run 完整性。离线 session 显式拒绝真实 --execute，避免演练记录混入正式实验。
