# Expert review — g005

## 结论摘要

本分支在 g005 已收敛到 cost=112353.79（regret=1.00376，仅高于 DLP 下界约 0.376%），且 g002–g005 连续 4 代无改进。最优谱系是 id=53 的 `joint_inventory_envelopes` 联合库存包络模型（其后代 81、101 为 dispatch-only 变异，cost 相同）。

## 关键证据

1. **路由已精确**：dispatch 的 `_jie_route` 在 n_facilities≤16、mask_work≤300000 时走精确 DP（本问题 K=5、订单≤7 项，恒走精确路径）；机会成本 `V(h,s)-V(h,s-e_g)` 由分片线性包络的逐面有限差分精确给出。剩余 gap 几乎全部来自机会成本模型的一阶线性近似与可分性假设，而非路由错误。

2. **评估超时是搜索瓶颈**：id=53 dispatch_time=6.48s（vs id=18 的 0.50s、id=62 的 0.58s，约 13×）。g003–g005 有 5 个新 presolve 变异因 `evaluate_pair exceeded 300.0s` 被判 `all_attempts_crashed`（bellman_network_values、online_network_values、pooled_online_values、online_pooled_values、expected_fallback_loss），其中数个可能比当前最优更准，但根本没被评估。

3. **对偶拟合收敛受限**：`_ne_fit` 的 sweeps 被 `min(10, int(700000/work))` 封顶，外层 `presolve()` 仅迭代 5 次。机会成本价格若未充分收敛会系统性偏差，是 0.376% gap 的主要可压缩来源。

## 决策

提交 3 条 tag（decision=tag）：

1. **presolve / 提高对偶拟合收敛精度**：更多 sweeps、更严收敛门槛（提前 break 控耗时）。
2. **dispatch / 缓存信封解码**：把只依赖 artifact 的逐面解码与依赖当前 S 的求值分离，削减每到达的重复字节解析（降 dispatch 时间，服务评估超时与 g015 运行时）。
3. **presolve / 高 impact item 倾斜面预算**：向稀缺度高的 item 分配更多面，避免均摊把包络压粗。
