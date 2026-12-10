# 从 Human 路线启动三个 Astra-high 分支

三个目录已初始化，均停在 `awaiting_review`，尚未调用真实 API。以 human 该代完成后的**当代种群**接手，先做该节点的 Astra 决策，不复制该节点的历史 human 标签。

| 目录（位于 sessions/） | 起点种群 | Astra 决策节点 | 后续计划 |
|---|---:|---|---|
| human-astra-high-001-g005 | 10 个 | g005、g011、g015 | 再演化 14 代，至 g019 |
| human-astra-high-001-g011 | 12 个 | g011、g015 | 再演化 8 代，至 g019 |
| human-astra-high-001-g015 | 10 个 | g015 | 再演化 4 代，至 g019 |

全部取消 g018 审核。g015 后保留原计划的多目标选择（cost、dispatch_time、presolve_time，tol=0.005）和 patience=2，因此可能按计划在 g019 前早停。专家决策的首要目标仍是降低 cost。

## 启动

分别开三个终端，每个只执行下面对应的一组：

```bash
cd /DATA/disk0/xutianyi/projects/AlphaFulfill/experiments/02-design/LLM_expert_loop/sessions/human-astra-high-001-g005
codex
```

```bash
cd /DATA/disk0/xutianyi/projects/AlphaFulfill/experiments/02-design/LLM_expert_loop/sessions/human-astra-high-001-g011
codex
```

```bash
cd /DATA/disk0/xutianyi/projects/AlphaFulfill/experiments/02-design/LLM_expert_loop/sessions/human-astra-high-001-g015
codex
```

每个对话选择 **Astra、high**，复制本目录 `启动prompt.txt`：

> 你担任本目录的 Astra-high Expert。先读 AGENTS.md、RUNBOOK.md、expert_prompt.md 和 EXPERT_GUIDE.md。现授权按本目录冻结计划，从当前专家审核开始，提交决策后自主启动并完成后续演化。

这是实际启动授权。Codex 应先检查 status，读 packet、做局部探索、提交 feedback；提交成功后才执行 `advance --execute`。后续节点按同一流程自主推进。只想检查时，不发送上述授权，改为“只检查 status 和 advance 预览，不执行 --execute”。无需重新初始化这些目录。

每个 RUNBOOK 都已绑定绝对路径、Python 与 session ID。生成模型保持 `deepseek-v4-pro` 和既有 DeepSeek 专用配置；checker 为 `gpt-6.1-sol`，使用既有通用 API 配置。每个分支全局生成并发 12，三个同时运行最多合计 36。初始化没有验证远端模型服务可用性。

## 本版行为

- 主协议：`expert_prompt.md`（v3-cost-decisions）；信息入口和实验方法清单：`EXPERT_GUIDE.md`。
- 每轮 `packet/DECISION_BRIEF.md` 列出从 g000 至当前代的训练最低 cost、当前决策序号、剩余机会和下一段代数。独立测试集不可见。
- 每个 active 专家标签目标按 scope 获得额外变异任务；普通 4P/4D 名额保留。相同个体同一 scope 多个标签合入一次任务，不截断标签文本。P 变异后最多生成 4 个 D 适配候选，D 标签触发 D-only 变异；both 两者皆有。
- 专家任务不扣普通调用预算，但仍调用真实服务并产生费用。`api_calls` 记录全部逻辑生成请求，`budget_api_calls` 记录扣预算请求；传输重试和 checker 有独立明细。失败请求照样记账，恢复不重置账本。
- 允许多个标签及任意当前个体范围；新增用 `tags`，修改旧标签用 `tag_actions/revise`。只有 checker 可以关闭标签，不允许专家 withdraw。父代被自然淘汰不等于标签被判定解决。
- 每代普通名义调用 24；额外名义调用 `5×带 P 标签个体数 + 带 D 标签个体数`。仍受生成失败、适配门槛等影响，保证安排尝试，不保证产出有效代码或改善。

## 再生成独立副本

新生成器默认使用 v3。以下命令只创建目录和快照，不调用 API；换一个未使用的 prefix：

```bash
/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python \
  /DATA/disk0/xutianyi/projects/AlphaFulfill/experiments/02-design/LLM_expert_loop/create_human_branches.py \
  --prefix human-astra-high-002
```

可加 `--generations 5 11 15` 选择起点，或 `--dry-run` 只预检。已存在的目录会拒绝覆盖。底层入口为 `formal_loop_decision.py import-human`；旧 `formal_loop_versioned.py` 的 v1/v2 和旧实验保持冻结。

## 历史恢复边界

原 human 包没有原生 checkpoint、随机数状态或输入快照。本次依据逐代 checker 成员、候选源码和训练指标重建，核对种群规模及成本极值；保留已有代数和结果，但不宣称恢复原随机轨迹。只导入分叉前材料，回退未来标签关闭记录，规则从当代真实生成 prompt 提取。后续训练使用当前冻结的 basic_20；无法证明它与历史输入逐字一致。细节和哈希见各目录 `notes/import-provenance.json` 及 `packet/IMPORT_NOTES.md`。
