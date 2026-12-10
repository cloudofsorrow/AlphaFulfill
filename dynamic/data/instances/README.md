# Dynamic Instances Catalog

本目录是所有动态 presolve/dispatch 测试实例。每个子目录是一个自包含的
`DynamicInstance`（模型与文件格式见
`docs/DYNAMIC_INSTANCE.md`），由 `scripts/generate_dynamic_instances.py` 生成。

全部实例派生自静态底座
`static/data/test_instances/test_balanced_10r_5f_20i_s2001`
（10 regions / 5 facilities / 20 items / 26 order types / T=10000，
初始总到达率 0.9），`seed_change=0`、`seed_order=0`（评估时应使用更多
seed_order）。例外：`gauntlet_100x1000` 派生自同种子的 θ=1000 变体
`test_balanced_10r_5f_20i_s2001_theta1000`（T=100000，库存重标定 ×9.63，
lam/成本逐位一致）。

## 实例总览

### 标准压力测试：gauntlet_100x1000（十段全能基准，累积式）

固定、确定性的基准实例：horizon=100000 均分 10 段 × 10000 期，每段 10 个
变化点（共 100，保持 n=T 惯例），每段一种 regime。**累积式设计**：段间
不重置，每段从上段结束状态继续演化——冻结先验的偏差随时间累积，
自适应机制的收益在 region/总量口径下明确可测（见实验 F）。

需求模型：`lam_t = initial.lam × city_scale[i] × mix_shift[i]`。
`city_scale` 是全城等比缩放标量（量变、结构不变）；`mix_shift[:, r]`
是 region r 内逐订单类型的系数（region 段的缩放 / mix 段的结构迁移）。

**高信噪比选择**：主目标 region2（初始份额 ~10.5%），region 涨幅 ×2.5；
combined 段同时动 region1（~15.1%，×2.0）与 region4（~6.6%，×0.33）。

**分段表**（同时记录在 `meta.json` 的 `dynamic_segments`，画图/分段归因用；
p = 段内相对进度 ∈[0,1)，段内 10 个变化点、间隔约 1000 期）：

| 段 | 区间 | regime | 变化内容（累积！city 从段 3 起保持 0.70） |
|---|---|---|---|
| 0 | [0, 10000) | static | 基线保持：所有系数恒为 1（总量恒 0.90） |
| 1 | [10000, 20000) | city_rise | city_scale = 1.00+0.08p：全城等比放大至上限，总量 0.90→0.97 |
| 2 | [20000, 30000) | city_fall | city_scale = 1.08−0.38p：从高位跌穿基线至 0.70，总量 0.97→0.63 |
| 3 | [30000, 40000) | region_rise | mix_shift[:,2] = 1.0+1.5p：region2 线性走强至 ×2.5 |
| 4 | [40000, 50000) | region_fall | mix_shift[:,2] = 2.5−2.0p：region2 从高位跌至 ×0.5 |
| 5 | [50000, 60000) | region_step_up | t=55000 region2 阶跃 ×0.5→×2.5 |
| 6 | [60000, 70000) | region_step_down | t=65000 region2 阶跃 ×2.5→×0.5 |
| 7 | [70000, 80000) | region_sine | region2 × (1+1.0·sin(2πp))：0~2× 完整振荡一周 |
| 8 | [80000, 90000) | mix_shift | region2 订单类型比例迁移（α=0.9p），region2 总量守恒，纯结构漂移 |
| 9 | [90000, 100000) | combined | region1 ×(1+1.0p)→×2.0 / region4 ×1/(1+2p)→×0.33 / region2 比例迁移（α→0.9），三管齐下 |

mix 段的 source/target 类型划分（各 13 个）由 `seed_change=0` 固定，
记录在 `meta.json` 的 `dynamic_source_types` / `dynamic_target_types`。

### 主测试床：hetero 家族（交错、累积、此消彼长）

每个变化点独立采样动什么，系数逐点累积；变化明细见各实例
`meta.json` 的 `dynamic_change_log`。

| 实例 | 构成（权重） | 幅度 | 考验什么 |
|---|---|---|---|
| `hetero_100` | region_total 0.65 / order_mix 0.25 / city_fall 0.10 | 0.5 | 综合基准：多 region 涨跌交错 + 比例调整 |
| `hetero_region_100` | region_total 1.0 | 0.5 | 纯 region 总量此消彼长 |
| `hetero_mix_100` | order_mix 1.0 | 0.5 | 纯 order-type 比例调整（region 总量守恒） |

### 极端场景（2026-07-29 新增）：逼出 regime 专精差异

| 实例 | 构成 | 幅度 | 考验什么 |
|---|---|---|---|
| `hetero_extreme_100` | region 0.7 / mix 0.2 / city 0.1，系数界 [0.1, 8] | 1.5 | 剧烈摆动：单 region 最高 2.5×/次的涨跌，region 可跌去 90%+；上涨侧常撞 0.99 到达率上限（文档化行为） |
| `city_collapse_40` | city_fall 0.8 / region 0.2，40 个变化点，city_floor=0.3 | 1.0 | 全城需求早期大幅跳水（最深 ~0.38×），随后 region 层面部分恢复的"崩塌-重构"轨迹；库存由稀缺转过剩再反复 |
| `mix_churn_100` | order_mix 1.0 | 1.0 | order-type 比例剧烈搅动（region 0 份额 L1 偏移达 1.67），region 总量严格守恒；库存结构与订单结构持续错配 |
| `hetero_rapid_200` | region 0.65 / mix 0.25 / city 0.10，200 个变化点（min_gap=25，平均 50 期一变） | 0.8 | 高频变化：segment_len=200 内平均含 4 次变化，考验固定周期更新的滞后代价与适应速度 |

### 受控消融：pattern-based（单一模式曲线）

生成时一次选定目标，全部变化点沿一条 pattern 曲线演化；
每步幅度 = 总幅度 / n_changes 均分，再乘 `(1 + 0.02·U(-1,1))` 的
微弱随机抖动（`jitter=0.02`，step 模式除外）。

> 注意：`city_total` 系列的 amplitude 取 **0.08** 而非 1.0。底座实例
> 初始总到达率 0.9，全城需求最多涨到 `MAX_ARRIVAL_MASS=0.99`（×1.1）；
> amplitude=1.0 时有效需求在前 ~10% 时间触顶后被截断钉死在 0.99，
> 后 90% 完全不动（旧版实例的实际问题）。0.08 保证全程渐进不触顶。

| 实例 | change_type | pattern | amplitude |
|---|---|---|---|
| `city_rise_100` / `city_fall_100` / `city_sine_100` | `city_total` | rise / fall / sine | 0.08 |
| `region_rise_100` / `region_fall_100` / `region_step_up_100` / `region_step_down_100` / `region_sine_100` / `region_symmetric_100` | `region_total`（target = region 8，占比 ~5%） | rise / fall / step_up / step_down / sine / symmetric | 1.0 |
| `mix_shift_100` / `mix_sine_100` / `mix_symmetric_100` | `region_mix`（region 总量守恒，只动订单比例） | rise / sine / symmetric | 1.0 |

## 使用建议

- **主实验**：hetero 家族 + 极端场景（共 7 个），配对 seed_order ≥ 8；
- **快速基准**：`gauntlet_100x1000` 单实例十段 regime，按段对比算法优劣；
- **泛化检验**：训练/测试用不同 `seed_change` 重新生成同 preset 实例，
  或留出某一变化形态（如训练不含 order_mix）；
- pattern-based 实例仅用于受控消融（单一变量变化时的对比）。

## 生成命令

```bash
cd dynamic
BASE=../static/data/test_instances/test_balanced_10r_5f_20i_s2001

# 主测试床
python scripts/generate_dynamic_instances.py --base $BASE --preset hetero         --n-changes 100 --change-seed 0 --seed-order 0 --name hetero_100
python scripts/generate_dynamic_instances.py --base $BASE --preset hetero_region  --n-changes 100 --change-seed 0 --seed-order 0 --name hetero_region_100
python scripts/generate_dynamic_instances.py --base $BASE --preset hetero_mix     --n-changes 100 --change-seed 0 --seed-order 0 --name hetero_mix_100

# 极端场景
python scripts/generate_dynamic_instances.py --base $BASE --preset hetero_extreme --n-changes 100 --change-seed 0 --seed-order 0 --name hetero_extreme_100
python scripts/generate_dynamic_instances.py --base $BASE --preset city_collapse  --n-changes 40  --change-seed 0 --seed-order 0 --name city_collapse_40
python scripts/generate_dynamic_instances.py --base $BASE --preset mix_churn      --n-changes 100 --change-seed 0 --seed-order 0 --name mix_churn_100
python scripts/generate_dynamic_instances.py --base $BASE --preset hetero_rapid   --n-changes 200 --min-gap 25 --change-seed 0 --seed-order 0 --name hetero_rapid_200
```

`python scripts/generate_dynamic_instances.py --list-presets` 查看全部 preset。

## 可视化

每个实例目录下的 `visualization.html`（Chart.js 自包含）由以下命令生成，
可拖动时间轴观察各 region 总量曲线与 order-type 分布的演化：

```bash
python scripts/visualize/visualize_instance.py --instance data/instances/<name>
```

## 注意

- `changes.json` 是 ground truth，算法不可见；算法只能通过
  `InstanceView` 看到初始状态 + 已观察到达历史（详见
  `docs/DYNAMIC_INSTANCE.md` §6）。
- 上涨方向的大幅变化可能使总到达率超过 0.99 的 `MAX_ARRIVAL_MASS`
  上限而被等比截断（`demand_at` 的文档化行为），
  `hetero_extreme_100` 中较常见。
