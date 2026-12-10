# 专家材料与操作清单

先看 RUNBOOK.md 的绑定 Python、包装器和当前 status，再读本目录 expert_prompt.md。下面的 gXXXXX 用 status 中的当前审核代替换。packet 和 runtime 只读；脚本、复制代码及局部结果写本轮 analysis_tmp。

- [ ] `rounds/gXXXXX/packet/DECISION_BRIEF.md`：逐代训练最低 cost 列表、已运行代数、当前决策序号、剩余机会、后续演化代数、实际/计预算调用数。
- [ ] `packet/index.json`、`packet/population.json`：当前存活个体及全部结构化指标、父代关系、active/closed 标签。当前种群不等于所有生成过的候选。
- [ ] `packet/population/<五位ID>/presolve.py`、`dispatch.py`、`individual.json`：每个当前个体的完整源码与结果。重点追踪强个体的真实执行路径、P/D 信息含义、库存机会成本、整单费用和边际比较，不只看注释。
- [ ] 同目录 `evaluations.jsonl`：实例/seed 级明细；如有 `EVALUATIONS_MISSING.txt`，表示历史未保存或命中缓存，不能当作已经做过新测试。
- [ ] `packet/history/generation_stats.json`：每代种群最低/最高成本、规模与多样性；`presolve_history.json`：适配失败、门槛、随机/打乱 Artifact 对照；`consistency_history.json`：checker 发现及结案依据；`human_review_rounds.json`：本分支专家干预。
- [ ] `packet/history/populations/`：已完成代的真实种群快照；`packet/history/individuals/`：截至当前代的所有已保存候选源码和元数据，包括失败和落选候选。沿 parent_ids 比较改动及效果，区分“没尝试”“尝试失败”“未被选择”和“仍未解决”。
- [ ] `packet/logs/llm_raw/`：生成 prompt、正文、推理、用量及可用传输日志；`packet/logs/checker_calls/`、`packet/logs/consistency/`：checker 原文和结构化结果。历史档案缺失的记录不会伪造。
- [ ] `packet/evolve.log`、`packet/logs/attempts/`，以及包装器 `logs` 导出的 `runtime/`：运行日志和故障。`runtime` 是运行器快照，不得写入。
- [ ] `packet/task/`：仿真器、实例结构、接口、评估和代码抽取实现；`packet/rules.md`：本次冻结规则；`packet/training/`、`training_summary.json`：完整训练实例和概要。禁止访问独立测试集、未来 human 结果或其他分支。
- [ ] `packet/IMPORT_NOTES.md`（如有）：历史分支重建依据和缺失项。历史随机数状态/缓存不可恢复，后续为独立搜索，不声称复现原随机轨迹。

## 局部探索

可将任意已知候选复制到 `analysis_tmp/copies`，脚本写 `analysis_tmp/scripts`，自制反例写 `analysis_tmp/cases`。允许改副本、使用训练子集或完整训练面板做仿真/数值对照；通过 RUNBOOK 中 `analysis` 命令运行，结果自动保存在 `analysis_tmp/results`。每次最多 600 秒，可多次运行；先用小面板验证明确假设，再决定是否扩大。失败、超时、反例推翻假设都不意味着正式演化应终止。

阅读 packet/task 中的 evaluator/interface，或用绑定 Python 导入项目原生 evaluator，保持实例与 seed 对齐。记录比较对象、指标和差异，区分成本、时间、正确性及信息使用门槛。局部结果不回写正式种群或指标；不能额外调用模型。公开论文/官方文档可通过 Codex 检索，保留实际用到的引用即可。

## feedback.json

保留自动生成的 review_id、generation、checkpoint_sha256 等字段。decision 为 tag 时 tags 和 tag_actions 至少一个非空。新增标签例子（ID 替换为当前个体）：

```json
{
  "id": "one-cost-mechanism",
  "candidate_ids": [123],
  "scope": "dispatch",
  "title": "一个明确的成本问题",
  "instruction": "dispatch.py 的 dispatch() 中，将……替换为……；保留……。必要时附公式或短代码。",
  "rationale": "依据哪段代码/哪项对照，为什么预期降低 cost，以及尚未验证什么。"
}
```

此结构放入 tags 数组；rationale 是自由文本，不限定模板或长度。多个独立问题拆成多个 tag；不能把一张任务清单塞进一个 tag。已有标签的修改使用：

```json
{
  "action": "revise",
  "tag_id": "existing-id",
  "candidate_ids": [123],
  "instruction": "本次决定采用的新改法",
  "rationale": "为什么调整前一次决策",
  "scope": "both"
}
```

同名标签在未指定个体上保持原状；要修改多个谱系须显式列出所有目标。不得使用 withdraw；不得把 tag 状态写成 resolved。提交 feedback 后核对回执，再 advance 预览并按已有启动授权执行下一段。
