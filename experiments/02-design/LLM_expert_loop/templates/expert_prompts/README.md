# Astra 专家指导版本

当前最新版为 **v3-cost-decisions**：[主协议](v3-cost-decisions.md)、[专家材料指南](v3-expert-guide.md)。Human 路线分叉使用 `create_human_branches.py`，默认 v3；运行包装器为 `formal_loop_decision.py`，详见 [启动说明](../../HUMAN_BRANCHES.md)。v3 同时改变标签调度、调用预算计数和 checker 模型，不能把版本差异仅归因于 prompt。

旧协议副本仍可使用 `formal_loop_versioned.py`。其 `init` 和 `fork-review` 支持 `--prompt-version`，在这个旧入口默认 `v2-om-deep`，不自动升级已有 session。

| 版本 | 原文 | 分析方式与权限 |
|---|---|---|
| v1-basic | [v1-basic.md](v1-basic.md) | 从旧 r005 的算法审核章节提取：阅读完整材料、自主给具体建议，未规定深入 OM 排查步骤；保留不执行候选、不额外评估的旧权限 |
| v2-om-deep（旧入口默认） | [v2-om-deep.md](v2-om-deep.md) | 先核对近代趋势，再按算法家族深入追踪 P/D 和 Artifact，cost 优先；允许副本测试、公开资料检索，标签具体到函数和改法，复盘并修订旧建议 |
| v3-cost-decisions（新分叉生成器默认） | [v3-cost-decisions.md](v3-cost-decisions.md) | 成本决策与有限介入机会；逐代训练趋势、额外定向变异、只允许 checker 结案；允许局部实验和公开资料检索 |

v1/v2 两版共享运行监督、安全边界、阶段计划、标签数量/目标不限、标签修订及轮转优先变异机制。选择 v1 是恢复简要专家指导，并非重放旧调度器；这两版也包含局部测试权限差异，不能把结果差异仅归因于提示文本长短。

创建副本示例（在 AlphaFulfill 根目录执行，替换占位符）：

```bash
/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python experiments/02-design/LLM_expert_loop/formal_loop_versioned.py \
  --session <新副本ID> fork-review --source-session <父任务ID> --generation 5 \
  --plan experiments/02-design/LLM_expert_loop/templates/formal_cost.json \
  --prompt-version v1-basic
```

上述旧入口省略最后一行即使用 v2-om-deep。选择在创建时冻结，不能在同一个运行中切换。expert_prompt.md 是完整 prompt 的独立快照；v1/v2 的 AGENTS.md 包含正文，v3 的 AGENTS.md 引导读取主协议和独立指南。RUNBOOK 给出匹配版本的入口和命令。配置与计划记录版本，提交前校验快照哈希；之后修改模板不会改变已生成目录的指导内容。

历史版本保留：

- 简要版实际工作台：`sessions/deepseek-astra-formal-001-r005/AGENTS.md`；旧入口 `formal_loop_unrestricted.py`。
- 加强版实际工作台：`sessions/deepseek-astra-formal-001-r005-cost-002/AGENTS.md`；旧入口 `formal_loop_cost.py`，指导源 `templates/cost_expert_protocol.md`。
- 两份完整 AGENTS 已另存 [archive](archive/manifest.json)，清单包含原目录与 SHA256。它们是历史证据，含当时的路径和权限，不直接用作新生成模板。

这些旧文件保持原样，尤其不要替换 cost-002 RUNBOOK 的控制入口。今后若改变指导内容，新增明确版本并更新默认值，保留已有版本文件。
