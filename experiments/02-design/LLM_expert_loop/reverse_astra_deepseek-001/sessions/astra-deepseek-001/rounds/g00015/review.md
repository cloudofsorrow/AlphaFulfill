# Expert review — g015（第二轮，深入分析修订）

## 结论摘要

cost 在 112291.69 已停滞 8 代（g008–g015），regret=1.00317（高于 DLP 约 0.317%）。上一轮意见（纯运行时方向）未触及成本面；本轮深入分析后给出成本侧修订意见。

## 深入分析证据

1. **逐实例 DLP gap 无单一结构性病灶**：按实例对比最优个体（id=244）与 DLP 下界，最大 gap 为 basic_017(+1463, 1.45%)、basic_011(+1066)、basic_008(+1046)；但单 seed 噪声大（basic_001/006/009 实测低于下界），且高 gap 实例的 fictitious(150/61/88) 与 split(1239/1354/1890) 都很低，无“过度使用 fallback/过度拆单”的明显病灶。总 gap 6708.6（0.30%）。

2. **Bellman 表整表替换已被证伪**：g011 的 enable-online-bellman 方向在 g012–g015 的实际结果——大多数变异 300s 超时崩溃（全 10000 期递归），两个成功的表启用变体 112292.79（id=465）与 112294.17（id=346）均略差于 envelope 最优 112291.69。原因：scalar/joint 表只基于单 item reward 分布，丢失了 envelope 面拟合中的跨 item/跨设施联合校准。

3. **剩余可修的两处近似**：
   - 对偶拟合的熵平滑温度偏高 → 稀缺性价格偏钝（g005 收紧对偶已带来 -62 cost，说明此杠杆有效且未耗尽）；
   - envelope 的 intercept 用 `target=h*mean` 线性外推，而真实延续需求盈余 A_h 随 h 凹增并在边际达到最大 reward 后饱和（对有限 reward 分布必有限收敛）。线性外推的偏差经 min_f 面选择传导到机会成本的有限差分。

## 决策（修订）

1. **sharper-dual-lower-temperature**：温度减半 + sweeps 翻倍，换取更锐利的价格。
2. **saturate-envelope-horizon-mean**：用提前收敛的在线 Bellman 递归打包每 item 的 V_h 收敛曲线，替换 dispatch 中线性 `h*mean`，保留 envelope 联合斜率不动（只修时间维，不重蹈 Bellman 表丢联合校准的覆辙）。
3. **retain-dispatch-decode-cache**：保留上一轮 dispatch 静态数组缓存（运行时侧，服务评估预算）。

> 注：本文件为分析记录；正式的 feedback.json 提交被包装器拒绝（"review already committed with different feedback"——每次审核点只允许提交一次）。是否以操作者手段重置 g015 审核后重新提交，见给操作者的说明。
