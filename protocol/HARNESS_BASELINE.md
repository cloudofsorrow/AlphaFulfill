# Harness 自由探索 baseline：执行前方案

目标：给 agent 相同的履约问题、训练实例、模拟语义和 dispatch 输出接口，允许它自行规划、写程序、
评估、查看失败并继续修改。它可以自行采用 OR 或其他算法；不给 V7 的方向清单、历史获胜策略、
专家标签或终测结果。它与“按固定 generation 调用模型”的自由策略臂是两个独立实验。

## 1. 材料与目录

```bash
python scripts/prepare_harness_workspace.py \
  --out-dir runs/harness-prepared/case-001
```

这个命令只准备白名单文件与训练快照，不调用模型、不运行策略、不启动沙箱：

```text
case-001/
  task/                       # 给 agent，只读挂载到 /task
    TASK.md                   # 任务与唯一 policy 接口
    evaluation_protocol.json
    reference/                # instance schema、simulator、环境语义源码
  inputs/train/               # basic_001–020，只读挂载到 /task/data/train
  agent/                      # agent 唯一可写区域，挂载到 /work
    submissions/<id>.py
    notes/
  trusted/                    # 不挂给 agent，由宿主管理
    manifest.json             # 数据/任务哈希、预算和运行身份
    evaluations/<id>/         # 被提交代码快照、逐实例/seed 指标、错误、超时
    transcripts/              # 完整 agent/model/tool 轨迹
  sandbox-plan.json           # 明确标为尚未落实的执行隔离要求
```

任务只见训练数据，模拟 seed 111，无 validation。不得挂整个项目根目录：那里有 config 凭证、
结果、其他臂代码和测试实例。只复制 allowlist 源码，不复制 V7 prompts、baseline winner 或整个环境目录。

## 2. 执行边界

实际运行时至少需要两个隔离边界：

1. **agent 工作区容器/VM**：只读任务/训练挂载，可写 `/work`，只读 rootfs；明确 CPU、内存、PIDs、
   磁盘和 wall-time 上限，移除多余 capability，不挂宿主 socket。模型服务通过外部 gateway 提供，
   agent 只拿本次实验的窄权限路由，不接触供应商原始 key。只允许访问该 gateway 和评估入口。
2. **生成策略评估 worker**：无网络、无原始凭证、无未来流或测试集、不可写 evaluator；单次提交硬超时，
   每个 instance/seed 重新建程序状态。AST lint 和 Python 子进程超时只是辅助检查，不是 OS 安全隔离。

给 agent 的评估入口只接收 `{submission_relpath, sha256, candidate_id}`；由宿主校验路径与代码快照、
原子保留配额，再在 worker 中评估。拒绝/编译错误/超时同样消耗配额。agent 不能修改指标、配额、
seed、simulator 或 trusted 账本；重复提交也须明确记为新尝试或可追溯 cache hit。

## 3. 什么需要记录

- harness 名称/版本、模型返回身份、system/task prompt、工具定义与权限、镜像 digest、依赖和代码哈希。
- 每次 model/tool 请求、响应、usage、延迟、重试、异常；保留完整会话及 agent 的修改轨迹。
- 每次提交的不可变代码快照/哈希、父提交、评估配额序号、逐 instance/seed 成本及运行诊断。
- 总 model 请求数、HTTP 实际尝试数、输入/输出 tokens、评估次数、总 wall time、退出原因。
- `final_submission` 必须在访问 held-out 前锁定；宿主另保留“训练均值最优提交”，不要事后按测试成绩
  在 agent 自选和宿主最优两种规则之间切换。

200 次 candidate evaluation 在当前准备脚本中只是可配置的占位上限，**不等价于 V7 的 200 次 generator
调用**。Agent 会额外花规划/调试调用，正式对照必须同时限定并报告 model/token/时间和评估预算。
准备工具尚未提供 gateway、配额服务、container launcher 或具体 harness 的会话适配器。

## 4. 接 runner 前待定

- 具体采用哪个 Harness、哪个 backbone；若比较不同 harness，分开建立 arm。
- 采用“相同模型/生成调用上限”为主预算，还是 token/金额/时间主预算；两者都保留原始账本。
- 资源上限与执行镜像、COPT 授权放在哪里（只在受信评估侧），以及最终提交锁定规则。

这些不影响现在准备任务和后续评估接口，但未确定并落实隔离之前，不启动真实 agent。
