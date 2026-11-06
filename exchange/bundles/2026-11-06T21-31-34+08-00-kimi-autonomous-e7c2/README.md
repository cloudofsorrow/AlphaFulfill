# Kimi 自主探索实验结果

本包作为发送方导出 Kimi 自主求解实验的最终策略及完整评估历史。来源为本机
`projects/AlphaFulfill/experiments/01-capability/E-autonomous-agent-baseline/kimi-K3.1-Pro-high/`；
导出时间为 2026-11-06 21:31:58 +08:00。来源仓库当前没有 commit，材料未提交。

最终策略在 `basic_20` 的 20 个训练实例上使用模拟 seed 111 的平均成本为
**113550.42818061184**，数值越低越好；最终复评耗时 179.43 秒。这是训练集
成绩，不是独立测试集结果。最终策略采用周期性重求解 DLP 的库存影子价格和
订单仓库子集枚举；策略说明和历史候选比较见报告。模型名称采用来源目录标签，
本包未独立验证模型身份。

- `files/final/policy.py`：最终提交代码；与最终评估的策略快照 SHA-256 相同。
- `files/final/REPORT.md`：策略、训练结果、依赖和局限。
- `files/exploration/NOTES.md`：探索记录。
- `files/exploration/evaluations/`：各次评估的代码快照、指标、逐实例结果和日志；
  其中 `20261102T145218-964394d4-final-verification/` 是最终复评。
- `manifest.yaml`：各文件来源及 SHA-256。

评估结果中的每个 `result.json` 包含数据实例哈希，可用于与训练面板核对。
本包不包含原始训练数据、模拟器及依赖环境，也未证实包含完整 agent 会话轨迹，
因此不足以单独重新执行实验。需要复现时请从来源工作区获取上述材料；最终代码
需要由对应评估器注入 `inst`。本包与已有 GPT T2–T3 汇总包独立，不改变或替代它。
