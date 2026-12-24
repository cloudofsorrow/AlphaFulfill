# Codex Minimal 续跑

g01–g10 上共有 33 个候选，续跑到 g22 后共有 54 个候选。 [续跑任务](TASK.md) · [最终报告](final/REPORT.md) · [候选评估](exploration/evaluations)

# Codex Minimal · 业务情境引导组

Minimal 在原始履约任务上补充了更详细的业务情境。顾客持续下单，订单分配完成后才能启动后续履约。高峰期多个请求共享计算资源，分配延迟会影响吞吐量和响应速度。实验通过这些情境引导 Codex 考虑在线耗时，未设置每单耗时阈值。候选评分仍采用训练集平均履约成本，600 秒上限适用于整个候选的训练评估。

训练阶段选定 g10 的 fair_adaptive_dense。主表标识为 `codex_minimal`。实验包移除了 DLP 源码、示例策略和显式预计算提示，保留原始分配接口。
