# RESULTS — Astra × DeepSeek V4 Pro 专家实验 001

- 会话：astra-deepseek-001（副本 reverse_astra_deepseek-001）
- 结束时间：2026-12-11T13:10 UTC（本地 2026-12-11 21:10）
- 结束状态：**finished**（final_stage_limit，g019 到达冻结终点）

## 一、最终结果（训练面板，seed=111）

| 指标 | g000 起点 | g019 终点 | 变化 |
|---|---|---|---|
| 最优 cost | 120,358.41（初始化最差）/ 112,424.39（初始化最优） | **112,262.12** | -162.27（较初始化最优 -0.144%） |
| regret（vs DLP 下界） | 1.00433 | **1.00289** | 仅高于 DLP 0.289% |
| dispatch_time（s/实例·seed） | 6.48（g005 最优） | 1.489 | -77% |
| presolve_time（s/实例） | 2.48 | 2.505 | 基本持平 |

**最终最优个体 id=513**（g016，origin=expert_extra_presolve，即专家标签引导的变异）：cost=112,262.12，dispatch_time=1.723s，presolve_time=9.005s，regret=1.00289。其 presolve_time 较高（sharper-dual 标签加严收敛所致），但压线通过 300s 评估。

## 二、逐代训练最低 cost

g000 112424.39 → g002 112353.79（joint_inventory_envelopes 诞生）→ g006 112332.22（g005 专家意见生效）→ g008 112291.69（分层面预算+对偶收紧）→ **g016 112262.12（g015 复审意见生效）** → g019 112262.12。

三个审核点的专家意见均转化为实际下降：g005 → -62.1（g006-g008 落实）、g011 → 无直接下降但为 g015 复审铺路、g015 复审 → **-29.6（g016 落实）**。

## 三、专家标签落实

| 标签 | 审核点 | 最终状态 |
|---|---|---|
| tighten-dual-convergence | g005 | 全部 12 个个体 deactivated（checker 结案：已落实） |
| tilt-faces-to-high-impact | g005 | 全部 12 个个体 deactivated（分层面预算已落实） |
| cache-envelope-decode | g005 | 全部 12 个个体 deactivated（dispatch 6.48s→~1.8s 已落实） |
| enable-online-bellman-full-horizon | g011 | 10 个 deactivated（整表替换方向证伪：多数 300s 超时，2 个成功变体略差） |
| densify-bellman-time-stock-grid | g011 | 10 个 deactivated |
| sharper-dual-lower-temperature | g015 复审 | 4 open + 4 deactivated；**催生最优个体 513（-29.6）** |
| saturate-envelope-horizon-mean | g015 复审 | 7 open（阶段结束时仍在生效） |
| retain-dispatch-decode-cache | g015 复审 | 3 open + 5 deactivated |
| 旧的 g015 三条 runtime 标签 | g015 | 全部 deactivated（被复审替换） |

## 四、用量

- 逻辑生成调用：**996**（扣普通预算 614；差额为专家定向调用，按 plan 不计入普通预算）
- 阶段预算：300（g005）+ 700（g011）+ 2000（g015）+ 1300（g019）——未触发 api_budget，以 final_stage_limit 结束
- 早期停止：patience=2 未触发（g016 的改进重置计数），跑到 g019 硬终点

## 五、运行事件记录

1. g000→g005 正常；g005 审核后首轮意见提交。
2. g006→g011 中途 2 个 Astra Key 额度耗尽（waiting_external），操作者充值+增 Key 后恢复。
3. g012→g015 完成；g015 首轮意见（runtime 方向）提交。
4. g016→g019 启动即遇全部 Key 额度耗尽；期间发生：额度耗尽中断 ×4、磁盘满（ENOSPC）中断 ×1（已清理由本次会话产生的备份释放空间）、共享 V7 源码被操作者更新导致冻结校验失败（按操作者授权重冻结 source 哈希与 manifest 后恢复）、单可用 Key 的瞬时网络错误导致的全键失败（已将 astra_api.py 的失败判定改为“仅当所有 slot 均为永久性错误才置为不可用”，瞬时错误可重试）。
5. g016 起 g015 复审标签生效，g016 即取得 -29.6 突破；g019 到达后 final_stage_limit 正常结束。

## 六、结论

专家循环（DeepSeek V4 Pro 专家 × Astra 生成器）在 3 个审核点共提交 8 条有效意见，将履约 cost 从 112,424.39 压到 112,262.12（累计 -0.144%），regret 收敛到 DLP 下界的 0.289%。最终段（g016-g019）多目标选择（cost/dispatch_time/presolve_time，容差 0.5%）在保持 cost 的同时把 dispatch_time 从 1.836s 压到 1.489s。剩余 gap 主要来自机会成本模型的线性近似与可分性假设，属当前有界通道（artifact 字节预算 + 300s 评估时限）下的收敛点。
