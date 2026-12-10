# 一次人工整体意见 + Astra 深入分析

目的：人类给一个来自较优个体评阅的整体研究视角，由 Astra 检查完整种群、判断每个个体是否适用并形成代码级标签。只在各分支起点提供一次人工意见，后续由 Astra 按原 v3 协议独立决策。

三份提炼原文：

- [g005：信号尺度是否前后一致](templates/human_hints/g005.md)。关注 P 编码与 D 解码的尺度差异，不提供历史具体修复答案。
- [g011：剩余需求的时间口径是否一致](templates/human_hints/g011.md)。关注速率、剩余期和库存保护是否表达同一时间语义，不预设统一公式。
- [g015：保留有效决策，去掉无收益的复杂度](templates/human_hints/g015.md)。保留原人工意见侧重简化、降低开销的含义；本实验仍以降低 cost 为第一目标。

提炼依据见 [溯源说明](templates/human_hints/README.md)。这些是回顾性整理的意见，不是人类专家当时的逐字发言；其中 g015 原始意见已覆盖全种群，不能把它包装成只看一个个体发现了新的成本缺陷。

| Session | 唯一人工意见输入 | 后续 Astra 审核 | 目标 |
|---|---|---|---|
| human-hint-astra-high-001-g005 | 首次 g005 审核 | g011、g015，无新人工意见 | g019 |
| human-hint-astra-high-001-g011 | 首次 g011 审核 | g015，无新人工意见 | g019 |
| human-hint-astra-high-001-g015 | 首次 g015 审核 | 无后续审核 | g019 |

与上一组共享 human 起点种群、v3 主提示词、引擎、训练集、模型、并发、预算和阶段配置。g018 均不审核；g015 后仍有 patience=2，可能提前结束。生成器为 deepseek-v4-pro，checker 为 gpt-6.1-sol。

## 启动已有目录

分别在三个终端进入对应目录并启动 Codex：

```bash
cd /DATA/disk0/xutianyi/projects/AlphaFulfill/experiments/02-design/LLM_expert_loop/sessions/human-hint-astra-high-001-g005
codex
```

```bash
cd /DATA/disk0/xutianyi/projects/AlphaFulfill/experiments/02-design/LLM_expert_loop/sessions/human-hint-astra-high-001-g011
codex
```

```bash
cd /DATA/disk0/xutianyi/projects/AlphaFulfill/experiments/02-design/LLM_expert_loop/sessions/human-hint-astra-high-001-g015
codex
```

每个对话选 Astra / high，使用通用 `启动prompt.txt` 即可：

> 现授权你按当前目录 AGENTS.md、RUNBOOK.md 和 plan.json 启动并完成本次实验。

这些目录已初始化，状态为 awaiting_review，尚未调用真实 API。Astra 应先看当前 packet/HUMAN_HINT.md，完成首次审核并提交，再启动下一段；不重复初始化。

## 首次反馈的区别

保留原 tags/tag_actions 格式。另加 `population_review` 数组，每个当前个体恰好一条，字段为 `candidate_id`、`finding`、`tag_ids`。包装器校验覆盖完整性和标签对应关系；分析是否有道理仍由专家负责，结构校验不证明分析质量。

每个个体都要分析，但不强迫每个个体打标签：问题不适用、已经解决或证据不支持时，可以填写不打标理由、令 tag_ids 为 []。同一问题可用一条标签覆盖多个个体。后续节点不需要 population_review，不提供其他节点的人工意见，继续使用原专家流程。

首次意见、分析和产生的标签会留在历史中。这里测量的是“一次人工方向输入的持续影响”，不声称清除对话记忆或抹除其后续影响。它也同时加入了首次逐个体覆盖要求，结果差异不能仅归因于人工意见的文字内容。

## 生成下一组

统一生成器新增可选参数 `--initial-human-hint`；省略它仍是原来的无额外人工意见实验。以下只初始化，不启动真实 API：

```bash
/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python \
  /DATA/disk0/xutianyi/projects/AlphaFulfill/experiments/02-design/LLM_expert_loop/create_human_branches.py \
  --initial-human-hint --prefix human-hint-astra-high-002
```

可加 `--generations 5 11 15` 或 `--dry-run`。运行入口为 `formal_loop_human_hint.py`，RUNBOOK 已绑定正确的绝对路径。每份人工意见在创建时冻结，首次 packet 受 SHA256 检查；后续修改模板不改变已生成 session。
