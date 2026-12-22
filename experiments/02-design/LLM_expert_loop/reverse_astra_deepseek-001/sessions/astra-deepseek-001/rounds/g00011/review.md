# Expert review — g011

## 结论摘要

cost 从 g005 的 112353.79 降至 g011 的 112291.69（regret 1.00317，仅高于 DLP 约 0.317%），且 g008–g011 连续 4 代停滞。最优谱系是 id=244 的 `online_joint_values_v2`（父系 220），其次 id=277 / 263（同为 online_joint_values）。

## 关键证据

1. **收益来源**：g005→g011 的下降主要来自分层面预算（top/mid/low item 分别 8/4/2 初始面、64/48/32 目标面）与对偶拟合收敛收紧——即 g005 的 tilt-faces / tighten-dual 标签被落实。dispatch 时间从 6.48s 降到 ~1.4–1.8s（cache-envelope-decode 标签生效）。

2. **核心创新未启用（死代码）**：id=244 的 `online_joint_values_v2` 声称用「online Bellman 表 + 联合随机包络」混合表示，但 kind 选择条件里 scalar 表被 `1 <= horizon <= 8000` 门控、joint 表被 `1 <= horizon <= 5000` 门控，而**全部 20 个训练实例 T=10000**，两个条件恒为假 → 所有 item 都退回 envelope（`target=h*mean`、`spread=√h*deviation` 的线性时间缩放）。真正的时间非线性（`V_h = V_{h-1} + E[(R−ΔV_{h-1})_+]`）未被利用。

3. **评估超时仍是搜索瓶颈**：g006–g011 有 12+ 个新 presolve 变异因 `evaluate_pair` 超时被判 all_attempts_crashed（block/network/spectral/capacity 等复杂模型），dispatch 已提速后瓶颈在 presolve 本身。

## 决策

提交 2 条 tag（decision=tag）：

1. **presolve / 为满 horizon 启用 online Bellman 表**：放宽 scalar/joint 的 horizon 门控，让 T=10000 时也能用精确时间感知表。
2. **presolve / 加密早期时间网格与局部库存节点**：在 Bellman 表启用后，把 h 较小处与当前库存附近的网格加密，提升插值精度。
