# 首次人工整体意见：提炼依据

三份文本由本次实验设计者依据历史 human 标签提炼，属于回顾性整理，不是当时人类专家的逐字发言。不包含历史效果曲线、修正后的源码、固定目标 ID 或逐行修改答案。

| 节点 | 提炼文本 | 历史依据（仅供实验设计者溯源） |
|---|---|---|
| g005 | [g005.md](g005.md) | 个体 94 的 `human_alg2_shadow_cap_decode_scale`：P 与 D 编码/解码的 shadow_cap 不一致 |
| g011 | [g011.md](g011.md) | 个体 268 的 `human_guided_268_rate_horizon_decode`：Artifact 与 D 使用不同剩余期口径 |
| g015 | [g015.md](g015.md) | `human_simplify_runtime`：尽量保持 cost，简化 P/D 并减少运行时间 |

依据来自历史 human 解压目录的 `individuals/00094/human_tags.json`、`00268/human_tags.json`、`00435/human_tags.json`。g005/g011 是较优个体上的具体问题；g015 原始标签已覆盖全种群，不能将它描述成只审核一个个体后发现了新的成本错误。本实验提供的是它们的整体研究视角，由 Astra 自行判断当前各个体的适用性与改法。

每个 session 只复制对应起点的那一份文本到首次 packet/HUMAN_HINT.md。后续节点不提供任何新的人工意见，也不预先提供其他节点的提炼。首次意见以及产生的标签仍可作为既有历史留存；不声称让同一个 Codex 对话遗忘它们。
