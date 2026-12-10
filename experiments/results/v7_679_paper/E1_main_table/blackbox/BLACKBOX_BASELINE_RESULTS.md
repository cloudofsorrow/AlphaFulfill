# 黑盒学习 Baseline：复现结果、失败经验与论文 Insight

更新时间：2026-09-23  
范围：PPO-FC（L36）、HDPO-FC（L38）及重新设计的 PPO Matrix v2。本文只汇总已经落盘的结果；推断与实验事实分开标注。

## 1. 结论摘要

1. **HDPO 已经立住，PPO 没有。** 在学习方法共用的 10 instances × 5 arrival streams 上，HDPO-H3 为 `1.0876 ± 0.0139`，优于 Myopic `1.0978 ± 0.0209`；PPO-G12 为 `1.1054 ± 0.0158`，仍劣于 Myopic。
2. **PPO 的失败不能只归因于 Horizon=10,000。** 匹配完整 episode 数的 `H={200,500,1000,2000}` 实验中，PPO 在四个 Horizon 上都输给相应 Myopic；因此“长 Horizon 是困难来源之一”成立，但“缩短 Horizon 就能解决”已被现有实验否定。
3. **旧 PPO 确有实现与建模问题，但修复它们仍不足以得到强策略。** 已确认的问题包括 critic 聚合受 action mask 污染、并行环境共享可变状态、value clipping 写法错误、实例信息压缩过度，以及后期引入了不符合本任务要求的自回归解码。三项早期修复能显著稳定训练，但完整信息、同时矩阵动作、独立 Actor/Critic 的 Matrix v2 仍明显落后于 Myopic。
4. **HDPO 的关键不是更长训练轨迹，而是足够多且稳定的梯度更新。** H1 的 full-BPTT 只有约 125 个更新；H2 的 TBPTT 发生 NaN；H3 在数值保护后用 window=500 得到 5,000 个梯度步，最终打赢 Myopic。
5. **当前最强证据支持的是“优化/信用分配与结构归纳偏置不匹配”，不是普通监督学习式过拟合。** PPO 多次出现训练 instance 上也打不过 Myopic、验证策略模式跳变、单实例 validation 与多实例 test 差约 0.03、更多步数不改善 test 等现象。instance 异质性和 checkpoint 选择偏差存在，但不足以单独解释结果。

## 2. 主结果与口径

### 2.1 论文中可用的历史主表

| baseline | DLP ratio | 性质 | 证据 |
|---|---:|---|---|
| v7_00679（我们的演化算法，E1） | **1.0245** | 目标方法 | 5 instances × 10 streams；E1 正式报告 |
| DPFC | **1.0804** | LP 系 | 学习 baseline 的 10×5 测试集 |
| HDPO (L38, H3) | **1.0876** | 学习类，已立住 | `run_h3/checkpoint_best.pt` |
| HDPO (L38, H4 best) | 1.1181 | 复现实验，未改进 | `run_h4/checkpoint_best.pt` |
| Myopic | **1.0978** | 贪心 | 学习 baseline 的 10×5 测试集 |
| PPO (L36, G12) | **1.1054** | 学习类，已关闭 | `dbg_g12_lrdecay/checkpoint_best.pt` |

**重要口径警告。** 上表每行都是 50 个运行，但 v7 E1 是 5 instances × 10 arrival streams，而 PPO/HDPO 表是 instance seeds `92002..92011` × arrival seeds `{147,505,973,1681,2857}`。二者不是同一组 50 个 paired runs；现阶段可以作为相邻 benchmark 展示，不能写成 v7 对 PPO/HDPO 的逐样本显著性比较。若论文需要统一配对检验，应补跑其中一边，使 instance/arrival seed 完全一致。

来源：

- v7 E1：`report/v7-679_E1-E4实验结果报告.md`（E1 表：`1.0245`，50 runs）。
- PPO G12：`static/data/models/ppo_fc/dbg_g12_lrdecay/eval_10x5.json`。
- HDPO H3：`static/data/models/hdpo_fc/run_h3/eval_10x5.json`。

### 2.2 PPO Matrix v2：本轮 H=10,000 完整信息实验

| checkpoint / 测试集 | PPO Matrix v2 | Myopic | DPFC | 独立性 |
|---|---:|---:|---:|---|
| best / 历史学习 baseline 10×5 | 1.4364 ± 0.1105 | 1.0978 | 1.0804 | seeds 92002..92005 与本轮 validation 重叠，不是严格 test |
| final / 历史学习 baseline 10×5 | **1.3927 ± 0.1083** | 1.0978 | 1.0804 | 同上 |
| best / 严格 held-out 10×5 | 1.4113 ± 0.0714 | 1.0916 | 1.0664 | seeds 92012..92021；与 train、validation、历史 test 均不重叠 |
| final / 严格 held-out 10×5 | **1.3605 ± 0.0590** | 1.0916 | 1.0664 | 同上 |

训练事实：

- 53 updates，`1,736,704` 个**订单决策 transition**；这里不是 1,000 万个订单，一个 episode 的日历 Horizon 才是 10,000。
- 128 个 persistent environments，每个 update 每个环境前进 256 个订单；batch=`32,768`。
- 训练池 512 instances；268 个 instance 被启动，140 个完整 episode 结束。因此实际完整覆盖率是 `140/512=27.34%`，不是计划中用 transition/期望到达数估计的 39.8%。训练停止时尚有 128 条活跃但未完成的 episode。
- validation 最好值 `1.4821 @ update 50`，相同 validation 上 Myopic=`1.0912`、DPFC=`1.0727`。序列为 `1.8329, 1.8502, 1.6884, 1.7919, 1.7204, 1.7570, 1.7077, 1.6342, 1.5616, 1.4821`。
- 末期仍在改善，没有“后期训练崩掉”的证据；但与基线差距过大，当前预算下不能称为接近收敛。
- final checkpoint 在两套 10×5 上都优于 validation 选出的 best checkpoint（历史集改善 0.0438，严格 held-out 改善 0.0507）。这与末期训练曲线仍向下相符，也说明 5-instance×2-stream validation 的 checkpoint 排序噪声不小。
- 即使用表现更好的 final，严格 held-out 仍比 Myopic 高 `0.2689`，所以本轮不是“略输”而是尚未学到可接受策略；不能把差距解释成单纯的 test 波动。
- joint entropy 从约 `4.61` 降到 `3.49`；KL 始终较小，末期约 `8.1e-4`，clip fraction 末期约 `0.25%`。这更像学习率衰减后更新趋弱，不像 PPO clip 导致的爆炸。
- logged explained variance 从 `0.994` 上升到 `0.9999`，**不能据此宣称 critic 已解决**：value-rate 目标中大量由剩余时间/总尺度解释，EV 可能被容易预测的尺度项主导，未直接测出 action-sensitive 的 inventory marginal value。

训练配置与设计审计见 `static/src/base_algorithm/ppo_matrix_v2/H10000_TRAINING_PLAN.md` 和 `DESIGN.md`；原始训练记录见 `static/data/models/ppo_matrix_v2/h10000_full_seed0/`。

## 3. PPO 复现实验谱系

### 3.1 所有已完成统一 10×5 评测

下表均取各运行的 best checkpoint。除短 Horizon 四行外，其余测试集均为 `92002..92011 × 5 streams`，Myopic=`1.0978`、DPFC=`1.0804`。

| run | PPO regret ± instance SD | 主要变化 | 结论 |
|---|---:|---|---|
| `abl_a3_pool64` | 1.1139 ± 0.0239 | 64-instance pool | 早期最好，但仍输 Myopic |
| `abl_b1_mix8_h128` | 1.1203 ± 0.0240 | 8 env, h128 | batch 内混合无收益 |
| `abl_b2_mix8_h256` | 1.1218 ± 0.0236 | 8 env, h256 | 加宽无收益 |
| `abl_b3_mix8_h512` | 1.1314 ± 0.0276 | 8 env, h512 | 更差 |
| `abl_b4_mix16_h256` | 1.1378 ± 0.0220 | 16 env | 更多混合更差 |
| `abl_b5_mix1_h256` | 1.1255 ± 0.0195 | 单 env, h256 | 容量对照失败 |
| `abl_b6_mix8_h256_pool256` | 1.1507 ± 0.0193 | 小池重复 | 重复采样无收益 |
| `abl_d1_basketfeat` | 1.1239 ± 0.0343 | 自回归 + basket 特征 | 可见性补丁未救活自回归 |
| `ord_e1_small` | 1.1210 ± 0.0240 | 同时矩阵动作，1M | 未收敛但 test 较差 |
| `ord_e2_big` | 1.1232 ± 0.0252 | 同时矩阵动作，4M | val 改善但 test 不动 |
| `ord_e3_h256` | 1.1362 ± 0.0301 | 矩阵动作 + h256 | 容量更差 |
| `dbg_g7_pool10k` | 1.1185 ± 0.0194 | 修正 γ/λ/value clip，10M | 训练健康，泛化差 |
| `dbg_g9_pool10k_20m` | 1.1179 ± 0.0231 | G7 训练 20M | 步数翻倍无 test 收益 |
| `dbg_g10_pool10k_multival` | 1.1063 ± 0.0164 | 多 instance validation | 明显改善 checkpoint 选择 |
| `dbg_g11_h256` | 1.1189 ± 0.0223 | G10 + h256 | 容量复审仍失败 |
| `dbg_g12_lrdecay` | **1.1054 ± 0.0158** | G10 + LR decay | 历史 PPO 最好；只比 G10 好 0.0009 |
| `stable_v4_5m_seed0` | 1.1191 ± 0.0214 | 32 env、短 rollout、GAE、asymmetric critic、KL/LR/entropy 控制 | 稳定性增强但性能无突破 |
| `full_horizon_v2_seed0` | 1.1273 ± 0.0256 | 完整 episode MC、γ=λ=1 | 高方差完整回报无收益 |

短 Horizon 实验改变的是实例生成器中的 `H=T×theta` 及相应库存，不是把 H=10,000 的参数直接截断：

| Horizon | PPO | Myopic | DPFC | PPO − Myopic |
|---:|---:|---:|---:|---:|
| 200 | 1.4296 | 1.2364 | 1.2671 | +0.1932 |
| 500 | 1.3110 | 1.1797 | 1.2004 | +0.1313 |
| 1,000 | 1.3484 | 1.1564 | 1.1658 | +0.1920 |
| 2,000 | 1.3173 | 1.1367 | 1.1339 | +0.1806 |

四组都使用 1,024 个完整训练 episodes（32 env × 32 updates）。绝对 regret 随 H 改变是正常的，因为库存离散性和有限样本效应也改变；关键比较是同一 H 下 PPO 与匹配 Myopic 的差。四组皆为正，说明 Horizon 长度不是唯一瓶颈。

### 3.2 未进入最终 10×5 表、但影响判断的探针

- 修复前 pilot：50 万步约 `1.2135`，继续到 2M 退化至约 `1.358`；critic loss 曾在 2 万至 15 万间振荡。
- A0：三处基础修复后，单一 test instance 上首次达到约 `1.1050`；但后来发现单实例选择偏差。
- A4/A5/A6：更多步数、更长 rollout、10k 池均未突破；A6 在约 65 万步最好，约 2M 后持续退化。
- C1/C2：固定单 instance、只变化 arrival stream，PPO 仍输 Myopic；说明不能把失败全部归咎于跨-instance 泛化。
- G0–G5 单实例算法探针：`γ=.999, λ=.995, value_clip=0, entropy=.01` 的 G4 首次在训练 instance 上达到 `1.0893`，优于该 instance Myopic `1.0954`；但 G2 的 `γ=1, λ=.995` 崩到约 `1.999`，G5 降低 entropy 后早熟。
- G13：value-rate critic 的旧实现探针 validation=`1.1212`，未送测；G14 Myopic reward centering 长期约 `1.124`，提前终止。

完整逐次记录见 `static/data/models/ppo_fc/ABLATIONS.md`。旧 `ppo_fc` 已在 `DEPRECATED.md` 明确冻结，只用于复现。

## 4. PPO：实现错误、训练问题与数据问题如何区分

### 4.1 已确认的实现/定义错误

| 问题 | 为什么错 | 修复后证据 |
|---|---|---|
| critic 对 action-feasibility mask 后的 FC 聚合 | `V(s)` 被当前动作可行集/动作结构污染 | 与需求压力特征、reward scaling 一起修复后，critic loss 大幅下降；单项贡献未独立消融 |
| 并行槽共享缓存的可变 env | 多条“独立”轨迹交错修改同一库存 | 已改为只缓存 immutable instance、每 episode 新建 env；代码测试支持，未做单项性能消融 |
| value clipping 先求 scalar MSE 再取 max | 不等价于逐样本 clipped value loss | 已修复；后续关键 G 系列直接关闭 value clip，单 instance 学习明显改善 |
| 状态只保留当前 region 切片和 `c_mean/c_std/b_mean` 等摘要 | 不同成本、需求、库存 instance 会映射成相近 observation，不满足跨-instance 策略所需的充分信息 | 代码审计确定；Matrix v2 保留所有矩阵元素，但短预算仍未获得好性能 |
| 后期逐商品 autoregressive `used_fc` | 与本任务要求的“一次输出整单 item×FC 决策矩阵”不一致 | 订单级同时矩阵 E 系列和 Matrix v2 均已恢复；性能未因此突破，说明它是定义错误但不是唯一性能瓶颈 |
| Actor/Critic 表征耦合或 critic 信息不足 | 高方差 value loss 可扰动 policy 表征，且 value 无法区分完整 instance | stable_v4 使用更完整 critic；Matrix v2 使用完全独立参数且二者均看完整状态。仍失败，排除了“只改这项即可”的解释 |

### 4.2 训练算法层面的困难

- **信用分配尺度失配。** H=10,000 约有 8,500 个订单。`λ_GAE=.95` 的主要权重只覆盖约 20 个订单，`.995` 约 200 个订单；更远库存机会成本只能靠 critic bootstrap。完整 Monte Carlo 又把未来 arrival 噪声灌入每个早期动作，full-horizon v2 的结果没有改善。
- **joint action 的 PPO ratio 更脆弱。** 一张订单多个 item 的 log-prob 相加；订单越大，ratio 方差越大。统一 clip=.2 对不同 basket size 的实际约束不等价。
- **确定性部署与随机训练有缝隙。** PPO 优化 stochastic policy，而评测用 simultaneous argmax。logits 接近时，轻微更新可改变整单 deterministic assignment，表现为 validation 策略模式跳变。
- **学习率 schedule 只能治震荡，不能创造正确梯度。** G12 消除了后期反弹，但只比 G10 提升 0.0009；Matrix v2 末期 KL/clip fraction 已很小，LR 可能反而过早进入“学得动但很慢”的区间。
- **best-checkpoint 方差。** 单 validation instance 产生约 0.03 的 val–test gap；改成 3-instance validation 后 G10/G12 从约 1.118 提升到 1.105–1.106，但仍未过 Myopic。
- **样本预算与完整覆盖不是同一概念。** Matrix v2 的 174 万 transitions 看似约 204 个 episode-equivalents，但实际只完成 140 条 episode，且 512 个池中 72.7% 从未完成一次。对长期 depletion behavior 的监督仍很稀。

### 4.3 数据/生成层面的困难

- 不同 instance 的成本矩阵、需求结构和库存紧张位置差异很大；单个共享神经策略需要同时识别 instance，再学习动态机会成本。
- 短 H 会改变按 `H×lambda` 生成的库存分布，不能把短 H 实验当作单纯的序列截断；它同时改变问题统计难度。
- 现有训练每个 episode 使用新的 arrival stream，噪声很大；但固定 instance 探针仍失败，所以“合成数据组合导致普通过拟合”不是充分解释。

## 5. HDPO 复现实验谱系

| run | 训练方式 | 更新/梯度步 | validation / 10×5 | 结论 |
|---|---|---:|---:|---|
| H1 | full-trajectory BPTT，batch 8，lr=1e-3 | 125 updates | val 1.1145；test **1.1223 ± 0.0180** | 内存约 15.6GB，但梯度步严重不足 |
| H2 | TBPTT=500，按 window 更新，batch 4，lr=3e-4 | 5,000 planned | val 约 1.9452 | update≈70 后 NaN；失败运行，不作为 baseline |
| H3 | H2 + 数值保护/NaN 哨兵 | 5,000 steps，0 NaN skip | val best 1.0776；test **1.0876 ± 0.0139** | 赢 Myopic 7/10、赢 DPFC 3/10；正式 HDPO baseline |
| H4 | batch 8、20M 期、τ 下限 0.12、lr 3e-4→1e-4、5-instance validation | 5,000 steps，0 NaN skip | val best 1.1031；best **1.1181 ± 0.0223**；final **1.1118 ± 0.0200** | 未超过 H3/Myopic；延长预算与 schedule 未解决长期优化问题 |

H3 的训练预算为 10M calendar periods，`tau: 0.5→0.05`，wall-clock 约 3.71 小时，峰值 RSS 约 2.67GB，dispatch 约 0.48ms/order。H1→H3 的关键提升与“梯度步从 125 增至 5,000 且数值稳定”同时发生，因此最强证据支持 TBPTT/window stepping + 数值保护这个组合；不能从当前实验中严格区分每一项的独立因果贡献。

### 5.1 HDPO 已修复的问题

- **成本归一化改变目标。** 旧版分别用 `c/c_max` 与 `b/b_max` 后相加，会改变 variable cost 与 fixed box cost 的相对权重；canonical 数据上约把箱费压低 4.7 倍。现改用共同 `cost_scale=max(c,b)`，只改变数值尺度，不改变目标。
- **TBPTT 数值爆炸。** H2 曾出现参数 NaN，修复版加入有限性检查、NaN step skip 与更稳的门控计算；grad-norm 峰值从约 23,483 降到约 973 的量级。
- **整单固定费不可微。** 用 `1-exp(-u/tau)` 近似 `1[u>0]`，并将 tau 从 0.5 退火到 0.05。软目标、硬记账与整数解码探针接近，说明当前主要瓶颈不是 decoder gap。

### 5.2 HDPO 在本问题上的固有限制

- **10,000 步可微仿真链很长。** full-BPTT 图大、内存高、每个 optimizer step 昂贵；TBPTT 降低内存并增加更新频率，但切断了跨 window 的真实梯度。
- **软代理目标有偏。** 平滑箱费在训练时允许“少量开仓”，部署时必须整数 argmax；tau 太大偏差大，太小梯度尖锐且容易数值不稳。
- **离散库存边界导致梯度失真。** soft allocation 可以在多个 FC 间分数化分配，真实系统是离散选择；缺货/虚拟仓切换附近尤其不光滑。
- **无 critic、无显式探索。** 优点是直接优化仿真成本，避免 PPO 的 value bias；缺点是完全依赖可微 surrogate、预采样轨迹和初始化，跨 instance 泛化仍需足够覆盖。
- **H3 只证明一个 seed/config 有效。** 目前没有 3 个训练随机种子的重复，因此可以称“复现 baseline 成立”，不宜宣称训练方差已充分刻画。

完整运行记录见 `static/data/models/hdpo_fc/RUNS.md`。

## 6. 两类黑盒方法的共同 Insight

### 6.1 为什么 Myopic 很难打

Myopic 在这个生成机制下并不是一个弱随机基线：库存按期望需求加安全量生成，运输成本与箱费对当前订单立即可见，许多状态下即时合单/最低成本选择已经接近正确。学习方法必须从噪声轨迹中识别相对较小的长期库存机会成本，收益信号远弱于每单即时成本。结果是：一个“看起来会学习”的策略仍可能只学会比随机好、却比 Myopic 差的分配规则。

### 6.2 PPO 与 HDPO 的差异说明了什么

- PPO 通过 score-function gradient + critic 传递长期影响，不要求 simulator 可微，但梯度方差和 value bias 在 8,500-step order sequence 上都很严重。
- HDPO 直接穿过 simulator 反传，避开 critic；在本项目中最终优于 Myopic，说明**问题不是完全不可学习**。但它依赖可微近似，并以 TBPTT 引入了另一种长期偏差。
- 因而当前证据更支持：PPO 的失败来自其梯度估计与本任务长时库存机会成本不匹配，而非“神经网络没有看到足够信息”这一单一原因。

### 6.3 文章里可以写的边界

**实验支持：** HDPO-H3 优于 Myopic；PPO 多种动作表示、容量、数据池、rollout、LR schedule、critic 参数化与 Horizon 设置均未超过 Myopic；多实例 validation 可缓解但不能消除泛化差距。  
**代码审计支持：** 旧 PPO observation 不充分、并行 env 共享、critic/value clip 和成本归一化存在问题；新版本已修正。  
**尚待验证：** PPO 是否在远大于当前预算、基于 imitation/DLP potential 的初始化、按 basket-size 调整 trust region、或专门的 inventory shadow-price critic 下能够赶上 Myopic；这些不能由当前负结果排除。

## 7. 可直接用于论文的 Discussion 草稿

> We reproduced two learning-based fulfillment baselines under the same multi-item, fixed-box-cost environment. The differentiable-policy approach (HDPO) achieved a DLP ratio of 1.0876 and outperformed the myopic policy (1.0978), whereas the strongest PPO variant reached only 1.1054. Extensive PPO ablations over network capacity, action factorization, instance mixing, rollout length, learning-rate scheduling, critic parameterization, and training budget did not reverse this ranking. Shortening the horizon to 200–2,000 periods also failed to close the matched-horizon gap to Myopic, indicating that the 10,000-period horizon is an important but not exclusive source of difficulty. Our diagnostics suggest that PPO must estimate a small long-run inventory opportunity-cost signal through a high-variance score-function gradient and an imperfect value baseline, while deterministic argmax deployment further amplifies small logit changes. HDPO avoids the critic by differentiating through a smoothed simulator, but requires truncated backpropagation and careful temperature/numerical control. These results highlight that successful transfer depends less on generic model capacity than on whether the learning objective preserves the inventory dynamics and fixed-cost structure of the target fulfillment problem.

使用这段文字时应加上两项限制：PPO/HDPO 目前各自只有一个最终训练 seed；v7 E1 与学习 baseline 的 50-run 网格尚未完全统一。

## 8. 复现索引

- 项目与场景：`static/v7.md`
- PPO 全部历史消融：`static/data/models/ppo_fc/ABLATIONS.md`
- PPO H=10,000 修复说明：`static/src/base_algorithm/ppo_fc/CHANGES_FULL_HORIZON.md`
- PPO 稳定性方案：`static/src/base_algorithm/ppo_fc/STABILITY_EXPERIMENT.md`
- PPO 短 Horizon 方案：`static/src/base_algorithm/ppo_fc/HORIZON_DIAGNOSTIC.md`
- 旧 PPO 冻结说明：`static/src/base_algorithm/ppo_fc/DEPRECATED.md`
- Matrix v2 设计：`static/src/base_algorithm/ppo_matrix_v2/DESIGN.md`
- Matrix v2 本轮配置：`static/src/base_algorithm/ppo_matrix_v2/H10000_TRAINING_PLAN.md`
- Matrix v2 曲线与失败诊断：`static/src/base_algorithm/ppo_matrix_v2/PPO_MATRIX_V2_DIAGNOSIS.md`
- Matrix v2 本轮原始记录：`static/data/models/ppo_matrix_v2/h10000_full_seed0/`
- Matrix v2 历史 10×5（best/final）：`eval_legacy_e1_10x5_best.json`、`eval_legacy_e1_10x5_final.json`
- Matrix v2 严格 held-out 10×5（best/final）：`eval_strict_heldout_10x5_best.json`、`eval_strict_heldout_10x5_final.json`
- HDPO 运行记录：`static/data/models/hdpo_fc/RUNS.md`
- HDPO H3 正式结果：`static/data/models/hdpo_fc/run_h3/eval_10x5.json`
- PPO G12 正式结果：`static/data/models/ppo_fc/dbg_g12_lrdecay/eval_10x5.json`
- v7 E1–E4 正式报告：`report/v7-679_E1-E4实验结果报告.md`

## 9. 后续若只做最有信息量的实验

1. 先统一 v7、PPO、HDPO 的同一 50-run grid，得到合法 paired comparison。
2. HDPO-H3 重复 3 个训练 seeds，报告 mean±SD 与失败率；这是巩固已立住 baseline 的最低成本证据。
3. PPO 不再做普通加步数/加宽网络。若继续，只做能识别机制的实验：Myopic/DPFC imitation warm start；显式预测 inventory shadow price 的 critic；按 basket size 归一 joint log-ratio；以及确保每个训练 instance 至少完成一次 episode 的覆盖对照。
4. 将训练曲线同时报告固定 train-grid 与 held-out-grid regret；`avg_order_cost` 不能跨 instance 当作 train regret。
