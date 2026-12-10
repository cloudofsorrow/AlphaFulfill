# Runtime dynamic benchmark

四个指标共用同一组静态底座：`small_few`、`small_many`、`large_few`、
`large_many`。默认使用现有 `static/data/instances/basic_set/basic_081`–`basic_100`。
完整保留底座的初始需求、订单类型、库存、成本与 horizon，不重新生成底座，
不把初始到达率改成 0.7。已有 basic 测试集的既往使用记录不因动态包装而清零。

动态实例 = 静态底座 + 变化轨迹；订单流是该实例的一次随机实现。
默认每档 **20 底座 × 5 个 change seed × 1 个 order seed = 100 次模拟**，
四档共 400 次 / 算法 / 部署模式。seed 数量不是生成器限制，可以任意显式指定。

## 动态场景生成

生成器版本：`mixed-demand-v2`，实现于 `src/scenarios/benchmark.py`。
v2 将 large 因子从 2.0 改为 3.0；事件抽样与 small 的需求轨迹不变。
旧运行保留原 manifest 与源码快照，不覆盖。复现实验必须区分 v1/v2。

需求分解为 `lambda(q,r,t) = a(t) * p(r,t) * w(q|r,t)`。
三种基础事件分别更新全城到达率 `a`、区域份额 `p`、区域内订单类型份额 `w`。
每次仅更新一个分量，其他分量保持当前值，因此不同变化在完整轨迹中共同起作用。
变化目标始终相对于初始分布定义，避免累乘漂移到极端。

| 参数 | small | large |
|---|---:|---:|
| 权重因子 f | 1.5 | 3.0 |
| 抽样指数 u | U(-1,1) | U(-1,1) |
| 未归一化权重乘数 | exp(u log(f)) | exp(u log(f)) |

- 区域：`p_target(r) ∝ p_initial(r) * exp(u_r log(f))`，归一化后全城总量不变。
- 订单结构：`w_target(q|r) ∝ w_initial(q|r) * exp(u_qr log(f))`，
  每个区域分别归一化，所有区域的订单总量不变；原始零概率支持保持为零。
- 总量：令 `m = exp(u log(f))`，
  `a_target = 0.99*a_initial*m / (0.99-a_initial+a_initial*m)`。
  这是对 `a/0.99` 的 odds 做有界变换，不是对初始订单率做对称百分比缩放。
  对 basic 的 `a_initial=0.9`，small 的目标范围约 `[0.861,0.928]`，
  large 约 `[0.762,0.958]`。总量始终小于 0.99，不靠截断产生轨迹。
  输入总到达率须严格在 `(0,0.99)` 内。

| 参数 | few | many |
|---|---:|---:|
| 主要变化事件 | 6 | 18 |
| 每种基础事件出现次数 | 2 | 6 |

前 10% horizon 保持初始需求。将 `[0.1T,0.9T)` 等分成 N 个桶，在每个桶
中央 50% 的区间内均匀抽样一个变化时点；三种事件的平衡列表随机打乱。
每次事件以 0.5 概率为突变，以 0.5 概率为渐变。渐变时长为距离下一事件的一半，
最后一次事件使用 horizon 末端计算；用最多 20 个阶梯增量近似线性过渡，精确到达目标。
`n_events` 为 6/18，`n_coefficient_knots` 还包括渐变插值点，两者不能混用。
方向由当前状态与随机目标决定，因此上涨、下降、反转和恢复不增加新的指标类别。
库存不在变化点重置，整条轨迹独立评估。

当前 basic_081–100 的总时长完全继承静态底座：`base_T=100`、`theta=100`，
所以实际 `T=10000` 个原子时间步。每期零或一个订单，不是 10000 个订单；
静态到达率 0.9 对应期望 9000 个订单。动态生成不会延长 horizon 或补充库存。
主要变化位于第 1000–9000 期，每个采样桶宽约 1333（few）或 444（many）期。
这也是相邻主要事件的期望间隔。以 8,000 期采样窗口为分母，每 500 期平均有
0.375（few）或 1.125（many）次主要事件。6 和 18 是固定事件数。

### 两类 seed 与复现

- `--change-seeds`：需求轨迹；默认 `0 1 2 3 4`。
- `--order-seeds`（旧参数 `--seeds` 的别名）：实际到达随机性；默认 `0`。
- 变化 RNG 为 PCG64，SeedSequence 由 change seed 和静态底座内容 SHA-256 派生。
  底座路径、迭代顺序和其他算法的随机数消耗不参与种子计算。
- 同一底座、change seed、frequency 在 small/large 下使用相同事件时点、种类、
  形状和基础随机抽样，只改变幅度。
- benchmark 使用连续的独立 arrival/dispatch RNG；改变 presolve 更新周期不会
  改变订单流。已有落盘动态实例的旧入口仍保持原来的分段 RNG 语义。
- 复现需要相同的底座内容、生成器版本、参数和 seeds；运行入口保存源码与环境版本，
  每条轨迹保存 SHA-256 用于核对。不会把事件或未来需求写入算法可读的初始 metadata。

## 跨场景比较指标

对每个底座、档位、变化 seed 和订单 seed，分别计算两项指标：

1. **成本指数**为算法总履约成本除以同一轨迹、同一订单流上的 Myopic JS Frozen
   总成本，再乘 100。Frozen 和 Represolve 共用同一个分母。100 代表持平，
   93 代表比参照低 7%。CSV 的 `normalized_cost` 保存未乘 100 的比值。
2. **虚拟仓单位率**为虚拟仓发出的商品单位数除以全部履约商品单位数。
   CSV 的 `virtual_unit_rate` 保存 0 到 1 的比例。

每个档位内先对同一轨迹的订单 seed 等权平均，再对同一底座的轨迹等权平均，
最后对底座等权平均。两项指标均越低越好。运行失败、无效参照或分母为零的情况
保留在逐次记录中，相应的档位指标记为 N/A。重算失败后可沿用上一次成功的策略，
这类失败在 `failed_updates` 单独记录。

Frozen 在第 0 期初始化一次。Represolve 在第 0 期初始化，之后于第 500、1000、
…、9500 期重算，使用当前库存、剩余期数与最近 1000 期的已观测订单。
估计器为 `blend`，初始先验强度为 50，单次 presolve 限时 10 秒，COPT 使用 1 线程。

## 运行

在 AlphaFulfill 根目录执行。无需先生成动态文件，不调用 LLM。

正式 baseline 批跑固定使用现有 basic 测试集的前十个底座 `basic_081–090`。
变化 seed 和订单 seed 分别为 `0 1 2 3 4`。四档每档有 50 条变化轨迹和 250 条
订单流，共 200 个场景任务、22,000 条算法运行记录。每个场景任务评估 11 个已注册
baseline 的两种部署和五个订单 seed。运行计划和静态底座快照保存在结果目录。

```bash
python dynamic/scripts/run_baseline_panel.py --workers 32 \
  --out results/04-boundary/R-dynamic-transfer/baseline-panel-v2-20261119
```

`summary.md` 和 `summary.csv` 是四档表格，`scenario_results.csv` 是逐场景、逐订单 seed
的源表，`scenarios/` 保存原始模拟报告和日志。文件在批跑期间定期更新，
`summary.json` 的 `complete` 字段指明是否已覆盖全量场景。中断后用同一命令继续，
已通过完整性检查的场景可以复用。

结果分两部分存放。Baseline 表只收录批跑计划中的 11 个已注册 baseline。
后续实验方法的汇总表和源表放在独立的结果目录，包括原始 Human expert 主干的
个体 435（`our_method`）及实际评估的 Astra 分支个体。
个体 435 的源码和来源校验记录在 `static/src/base_algorithm/our_method/`。

用现有 baseline 计划和底座快照，独立运行个体 435 的动态评测：

```bash
python dynamic/scripts/run_baseline_panel.py --workers 8 \
  --our-method-against results/04-boundary/R-dynamic-transfer/baseline-panel-v2-20261119 \
  --out results/04-boundary/R-dynamic-transfer/our-method-435-v2-20261119
```

```bash
# 仅检查全部 400 条轨迹，保存小型 manifest，不运行策略。
python scripts/run_dynamic.py run_v7_dynamic --benchmark --plan-only \
  --output-dir runs/pilot/dynamic-benchmark-plan-001

# 20 个底座 × 每档 5 条轨迹 × 固定一个订单 seed；四档分别报告。
python scripts/run_dynamic.py run_v7_dynamic --benchmark \
  --change-seeds 0 1 2 3 4 --order-seeds 0 \
  --algorithms base:myopic_js base:dpfc \
  --modes frozen,represolve --segment-len 500 \
  --estimate-window 1000 --estimator blend --prior-strength 50 \
  --solver-threads 1 --output-dir runs/pilot/dynamic-benchmark-001

# 固定一条变化轨迹，换五个到达 seed，也通过同一入口实现。
python scripts/run_dynamic.py run_v7_dynamic --benchmark \
  --change-seeds 0 --order-seeds 0 1 2 3 4 \
  --algorithms base:myopic_js --modes frozen \
  --output-dir runs/pilot/dynamic-arrival-repeats-001

# 开发小跑可以显式缩小底座范围；默认不会使用 basic_001–080。
python scripts/run_dynamic.py run_v7_dynamic --benchmark \
  --base-instances basic_081 --change-seeds 0 --order-seeds 0 \
  --algorithms base:myopic_js --modes frozen \
  --output-dir runs/pilot/dynamic-benchmark-smoke-001
```

可用 `--base-instances-dir` 替换静态面板目录，用 `--base-instances` 指定名字。
`--tiers` 可以选择四档的子集，用于诊断；正式四档比较使用同一底座与 seed 集合。
默认 benchmark 更新间隔为 500 期，估计器为 `blend`、窗口 1000、先验强度 50，
求解器线程数 1。旧落盘实例入口仍默认 `window` 与求解器自动线程数。
`--n-update-points` 与 `--segment-len` 二选一。

程序逐实例生成和评估，内存中不保留整套需求数组。managed 入口只复制静态底座，
保存生成配方、源码与环境；`--plan-only` 的 `benchmark_manifest.json` 或实际运行的
`report.json` 记录事件与轨迹哈希，不保存 `changes.json`。

`report.json` 的 `benchmark.summary` 按档位报告归一化成本、虚拟仓单位率、模拟次数和失败率。
每次模拟先计算 `算法总成本 / 同轨迹同订单 seed 的 Myopic JS Frozen 总成本`，
再依次对订单 seed、同底座的变化轨迹和底座等权平均。两种部署共享同一个参照，
Myopic JS Frozen 为 1.0，越低越好。独立的服务指标为虚拟仓发出的商品单位占比，
先在每次模拟内求比例，再按相同层次汇总。失败或无效参照会令该档相应指标为 null。
逐实例成本、运营计数和重算记录保留在报告原有字段中。

如需调试单实例落盘格式，可运行：

```bash
python scripts/run_dynamic.py generate_dynamic_instances \
  --base static/data/instances/basic_set/basic_081 \
  --benchmark-tier small_few --change-seed 0 \
  --output-dir /tmp/dynamic-export
```

旧 pattern/hetero/gauntlet 生成器和旧实例仍可使用。新四档协议不依赖旧 preset 的
默认 amplitude，也不把其上限截断结果纳入新 Benchmark。

## 幅度敏感性诊断

固定底座与变化 seed，对比无变化对照及因子 1.5、2、3 的 6/18 次变化，
每种配置在相同订单 seeds 上评估 DPFC Frozen 与每 500 期重算。
此诊断不会扩充主 Benchmark 的四个档位，也不根据算法结果筛选变化 seed。

```bash
python dynamic/scripts/analyze_benchmark_amplitude.py \
  --base static/data/instances/basic_set/basic_081 --change-seed 0 \
  --order-seeds 0 1 2 3 4 \
  --output-dir runs/pilot/dynamic-amplitude-sensitivity-001
```

输出包括输入/源码快照、逐 seed 指标、期望订单与库存压力诊断，以及 PNG/PDF 图。
`cost_per_order` 跨需求轨迹仍受订单组合影响；判断自适应价值应使用同轨迹的配对
Frozen/Represolve 差异，并参考静态环境下重算自身带来的收益。
