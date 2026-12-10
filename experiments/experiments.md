# v7-679 论文实验项目设计

状态：**第一阶段方案已确认；开始实现 E1–E4。E5 及额外机制实验暂缓。**

本文件是后续静态与动态实验的唯一设计入口。正式实现前先冻结场景、算法、指标、随机性、计时和统计口径；后续任何改动都应同时更新本文件和结果 manifest，避免“看到结果后再调整实验定义”。

## 1. 研究目标与可回答的问题

实验围绕以下研究问题组织，而不是简单堆积实例：

- **RQ1：主效果。** 在三篇 baseline 共享的经典多商品履约场景中，v7-679 的成本、DLP regret、计算时间和 consolidation 表现是否优于完整 baseline panel？
- **RQ2：规模稳定性。** 当 horizon、最大订单大小、地区数和真实设施数增大时，679 的成本质量与计算量怎样变化？相对 DPFC、DILATE 和 Amil-$\nu^*$ 的优势是否稳定？
- **RQ3：机制归因。** 679 的效果有多少来自流体 LP dual、库存短缺惩罚、显式剩余时间和订单级 beam search，而不只是某一组参数或测试实例？
- **RQ4：突发非平稳需求。** 不重新 presolve 时，679 使用当前库存 $S(t)$ 和剩余时间 $t$ 的机制能否缓解 horizon 最后 20% 的需求突变？
- **RQ5：进化证据。** 679 的祖先链上，哪些变异真正带来了 held-out 成本或速度改善？演进是否体现出可解释的算法设计方向？
- **RQ6：动态再求解。** 定期 presolve 且需求需要估计时，679 相对 frozen policy、真实需求 oracle 和 DPFC/DILATE/Amil 的表现如何？该问题暂缓到静态实验完成后。

最终希望支持的论文式结论必须分别对应上述问题。单个主表不能同时证明泛化性、可扩展性、机制有效性和非平稳鲁棒性。

## 2. 项目目录与预期产物

后续实现建议全部收敛到本目录：

```text
experiments/
├── experiments.md                 # 本设计文件，位于个体项目目录上一层
├── run_v7_679_paper.py            # 统一入口，支持 all 或单独 E1/E2/E3/E4
├── v7_679_paper/                  # 公共实现模块与配置
├── configs/                       # 冻结后的 YAML/JSON 实验配置
│   ├── main_table.yaml
│   ├── scale_grid.yaml
│   ├── nonstationary.yaml
│   ├── lineage.yaml
│   └── dynamic_represolve.yaml
├── manifests/                     # 实例、算法源码、环境、seed 的不可变清单
├── results/v7_679_paper/
│   ├── E1_main_table/             # 每个 En 独立的 raw/aggregate/logs
│   ├── E2_scaling/
│   ├── E3_lineage/
│   └── E4_late_shift/
├── figures/                       # PDF + PNG，数据与绘图配置可追溯
├── tables/                        # CSV + Markdown/LaTeX 表
└── README.md                      # 实现后的一键运行入口
```

实例仍保存在 `static/data`，建议分为：

```text
static/data/paper_common_instances/    # 公平主表的共享场景
static/data/paper_native_instances/    # 作者参数重构，用于外部效度附表
static/data/scale_instances/           # 规模网格；由 manifest 生成
static/data/nonstationary_instances/   # 分段需求场景
```

不建议命名为单一的 `ma_instance` 或 `amil_instance`，因为主表必须让所有算法面对同一实例。作者原生复刻可以继续用 `paper_native_instances` 中的 profile 名称区分。

## 3. 统一符号：避免 `T` 与 `theta` 混淆

当前 instance generator 中总模拟期数为

$$
H=T_{base}\theta.
$$

论文有时直接把总 horizon 记为 $T$，项目中又常把 fluid-scaling factor 记为 `theta`。所有新结果字段统一使用：

- `base_horizon`：$T_{base}$；
- `scale_theta`：$\theta$；
- `horizon_periods`：真正运行的 $H=T_{base}\theta$；
- 图表横轴显示 `horizon H`，不单独写含义不明的 `T` 或 `theta`。

规模实验默认固定 `base_horizon=1000`，使用
$\theta\in\{1,10,100,1000\}$，对应
$H\in\{10^3,10^4,10^5,10^6\}$。库存必须随 $H$ 重新生成，才能构成论文理论使用的 fluid scaling；不能只延长模拟期而保持库存不变。

## 4. 公平比较协议

### 4.1 实例随机性与到达随机性分离

每个结果由两层 seed 标识：

- `instance_seed`：控制订单类型、到达概率、备货矩阵和库存；
- `arrival_seed`：只控制给定实例上的订单到达流与算法舍入随机数。

同一个 `(scenario, instance_seed, arrival_seed)` 上，所有算法收到完全相同的订单流。随机算法使用算法专属 RNG 子流：

$$
seed_{policy}=hash(arrival\_seed, algorithm\_id),
$$

从而既保证可复现，又避免一个算法多抽一次随机数后改变其他算法的到达流。到达流应预生成并共享，不能让 dispatch RNG 与 arrival RNG 共用同一个可变状态。

第一阶段完整性实验默认：

- 5 个 `instance_seed`，生成后保存为 5 个确定实例；
- 每实例 10 个 `arrival_seed`；
- 共 50 个 paired runs/算法/场景；
- 先完成 5×10，不自动扩到论文的 30×30 或 30×100。

这里的 instance seed 只在生成阶段使用。实例一旦落盘，实验运行只读取这些固定目录，不会重新抽样或因为算法不同而生成不同 instance。

### 4.2 算法冻结与源码哈希

这里的 `run` 指一次普通实验执行，不是 evolve run，也不修改进化记录。每次实验执行保存：

- algorithm id、显示名称和实现入口；
- presolve/dispatch 文件 SHA-256；
- instance manifest SHA-256；
- git commit 与 dirty diff 摘要；
- Python、NumPy、SciPy、Gurobi 版本；
- CPU 型号、线程数、内存上限和操作系统；
- solver status、gap、迭代数、变量数、约束数和峰值内存（可取得时）。

正式结果运行后，不允许原地修改算法源码并继续向同一 raw 文件追加；源码变化必须生成新的 `run_id`。

### 4.3 DLP 下界

`regret_vs_dlp` 定义为每个 simulation run 的

$$
R_{a,r}=\frac{C_{a,r}}{C_{DLP}},
$$

然后对 paired runs 求均值。不要先平均成本再除平均 DLP，尤其不能跨不同实例把绝对成本直接相加。

DLP 是期望成本下界，因此单条随机路径上出现 $R<1$ 并非代码错误；正式结论应基于跨 seed 的期望估计和置信区间。

用于**评估分母**的 DLP 求解时间不计入任何算法时间。若算法自身需要求 DLP，例如 Independent、DPFC、DILATE 和 ForceOpen，则它内部那次 DLP 求解必须计入该算法的离线时间。不能因为多个算法共享同一个数学 DLP 就只给其中一个计费。

### 4.4 计时协议

离线时间拆成：

- `offline_solve_sec`：LP/MIP 或 679 presolve 的核心实例相关计算；
- `offline_policy_build_sec`：DPFC partition、policy closure、artifact 校验等；
- `offline_total_sec`：两者合计；
- `metric_dlp_sec`：只用于算分母，单列且不进入算法离线时间。

在线时间记录：

- `dispatch_total_sec`；
- `dispatch_ms_per_order`；
- `dispatch_p50_ms`、`dispatch_p95_ms`、`dispatch_p99_ms`；
- 按订单大小分层的 `dispatch_ms_by_order_size`。

正式 runtime 测试要求：

1. 单进程、solver threads 固定为 1；
2. 禁止并行算法同时竞争 CPU；
3. 先进行不计时 warm-up；
4. presolve 每个实例独立重复 3 次，主表报 median，同时保留全部重复；
5. dispatch 延迟使用每单原始样本或分层计时，不能只靠整个仿真墙钟减法；
6. import 和首次 Python 字节码编译不计入算法 presolve，另存 `cold_start_sec`；
7. 若正式成本仿真为并行运行，runtime 必须在单独的串行 timing pass 中测量。

### 4.5 超时、OOM 与失败

默认资源上限在配置中显式设置，例如：

- presolve timeout：小场景 300 s，大场景 3600 s；
- 单 worker 内存：可配置，建议 32 GB；
- artifact 上限：64 MB，若放宽必须记录；
- solver status 非 optimal 时保存 incumbent、bound 和 gap。

超时/OOM 是 scalability 结果，表中写 `TIMEOUT`/`OOM`，不得静默删除，也不得用成功子样本均值冒充完整均值。成功率应单列。

### 4.6 统一执行入口

实验脚本必须同时支持全部执行和单项执行：

```text
python experiments/run_v7_679_paper.py generate --experiment all
python experiments/run_v7_679_paper.py run --experiment all
python experiments/run_v7_679_paper.py report --experiment all

python experiments/run_v7_679_paper.py generate --experiment E2
python experiments/run_v7_679_paper.py run --experiment E2
python experiments/run_v7_679_paper.py report --experiment E2
```

并提供 `all` 子命令依次执行 generate、run、report。共同参数至少包括 `--instance-seeds`、`--arrival-seeds`、`--algorithms`、`--processes`、`--timeout-sec`、`--resume` 和 `--dry-run`。`--resume` 只跳过主键和源码/实例哈希完全匹配的成功记录。

## 5. 指标定义

### 5.1 主指标

- `mean_cost`：同一标准场景中的平均总成本；只在 horizon、实例规模与货币单位相同的行间比较。
- `regret_vs_dlp`：成本除以相同实例的 DLP 下界，是跨实例主要质量指标。
- `dispatch_ms_per_order`：只含在线 dispatch。
- `offline_total_sec`：算法可用于派单前的全部实例相关计算。

### 5.2 Consolidation 与库存指标

用户提出的“每单真实 FC 数”是合理指标，定义为

$$
\mathrm{real\_fc\_per\_order}
=\frac1N\sum_{o=1}^N
\left|\{k>0:\text{订单 }o\text{ 实际使用 }k\}\right|.
$$

但它不能单独使用：全走 dummy 的算法得到 0，看起来反而最好。因此主表同时报告：

- `split_order_rate_any`：使用中心总数（包括 dummy）大于 1 的订单比例；
- `packages_per_order_all`：每单使用中心总数，包括 dummy；
- `real_fc_per_order`：每单真实 FC 数；
- `multi_item_consolidation_rate`：多商品订单中仅用一个中心的比例；
- `fictitious_unit_rate`：dummy units / 总 units；
- `fictitious_order_rate`：至少一个商品走 dummy 的订单比例；
- `ending_inventory_rate`：真实库存剩余量 / 初始真实库存量。

正文主表空间有限时保留 `split_order_rate_any`、`real_fc_per_order`、`fictitious_unit_rate`；完整指标放附录。

### 5.3 统计报告

每个主指标保存 mean、standard deviation、standard error 和 95% CI。算法比较使用 paired difference：

$$
\Delta R_r=R_{679,r}-R_{baseline,r}.
$$

CI 使用按 `instance_seed` 为一级、`arrival_seed` 为二级的 hierarchical bootstrap。显著性检验仅作辅助，使用 paired permutation 或 Wilcoxon signed-rank，并对多 baseline 比较做 Holm 校正。正文优先报告效应量和 CI，不只报告 p-value。

### 5.4 结果存储格式

每个 En 目录采用同一层级：

```text
E1_main_table/
├── manifest.json
├── raw/
│   ├── seed_results.csv
│   ├── timing_repetitions.csv
│   └── failures.jsonl
├── aggregate/
│   ├── instance_summary.csv
│   ├── algorithm_summary.csv
│   └── paired_comparisons.csv
├── tables/
├── figures/
└── logs/
```

`seed_results.csv` 一行对应一个 algorithm × fixed instance × arrival seed，至少包含：

```text
run_id, experiment, scenario, instance_name, instance_seed, arrival_seed,
algorithm_id, algorithm_source, source_sha256, instance_sha256,
horizon_periods, n_regions, n_real_facilities, n_items, max_order_size,
cost, dlp_cost, regret_vs_dlp, n_arrivals, n_units,
split_order_rate_any, packages_per_order_all, real_fc_per_order,
multi_item_consolidation_rate, fictitious_unit_rate, fictitious_order_rate,
ending_inventory_rate, dispatch_total_sec, dispatch_ms_per_order,
offline_solve_sec, offline_policy_build_sec, offline_total_sec,
status, error_type, created_at
```

E4 追加 `shock_type`、`shock_time`、`pre_cost`、`post_cost`、`post_cost_per_order`、`post_fictitious_unit_rate`。E3 追加 `individual_id`、`parent_id`、`generation`、`origin`、`mutation_label`、`delta_cost` 和 `delta_cost_ratio`。

manifest 保存的是实验可复现信息，不是进化历史修改：一次实验命令、所用个体源码、固定实例列表、seed、环境版本和配置组成一个只读快照。

## 6. E0：实现一致性与最小正确性测试

任何正式实验前必须通过：

1. 所有策略返回完整商品分配，真实库存不为负；
2. 实际成本由统一 simulator 重算，算法内部自报 cost 不作为结果；
3. 固定 seed 下 arrival stream 在所有算法间逐期一致；
4. Independent/IPFC 的经验边际在大量单订单抽样下接近 DLP marginal；
5. DPFC、DILATE、ForceOpen 的经验边际同样通过容差检查；
6. 在线箱费等于每个订单实际使用中心集合上的 $\sum b_{kj}$；
7. 679 artifact schema、shape、finite value 和 fallback 分支有测试；
8. 同一配置重复运行得到完全相同的非 runtime 输出；
9. 小型实例上用枚举或 MIP 得到当前订单精确最优，核对各 dispatch 的成本计算；
10. 结果长表主键 `(experiment, scenario, instance_seed, arrival_seed, algorithm, repetition)` 唯一。

## 7. E1：完整主表

### 7.1 为什么不存在唯一“论文标准场景”

三篇论文沿用相近的美国城市—FC—多商品框架，但数值规模不同：

| 来源               |               地区 | 真实 FC |              商品 |                                 horizon | 最大订单 | 重复设计                    |
| ------------------ | -----------------: | ------: | ----------------: | --------------------------------------: | -------: | --------------------------- |
| Jasin & Sinha base | 常用 10；扩展到 99 |  常用 5 | base 20；扩展数百 | 常用约$10^4$，另做 $10^2$–$10^5$ |     1–7 | 30 类实例/序列设计          |
| Ma Setup 1         |                 10 |       5 |                20 |                                $10^5$ | 2、5、10 | 30 instances × 30 streams  |
| Ma Setup 2         |                 99 |      10 |               100 |                                $10^6$ |       10 | 30 × 30                    |
| Amil               |                 10 |       5 |                20 |                                $10^3$ |     2、5 | 30 instances × 100 streams |

因此需要一个共享交集作为公平主表，作者原生参数另做附表，不能把 Ma 的 $T=10^5$ 和 Amil 的 $T=10^3$ 成本混在同一列。

### 7.2 共享主场景 `canonical_10city_5fc_20item_n5`

推荐冻结为：

- 10 个需求地区；
- 5 个真实 FC，加 1 个 dummy；
- 20 个商品；
- 最大订单大小 5；每个 size 生成 5 个非空订单类型，共 25 个；
- 总 horizon $H=10{,}000$；
- 每期总到达率使用生成器中明确的固定值，建议 0.95，保留正的 `lam0`；
- 地区需求按人口权重，订单 size/type 权重按论文式 Dirichlet 生成；
- 每个真实 FC—item 以 $p_{stock}=0.75$ 备货，并保证每件商品至少一个真实 FC 备货；
- binomial/newsboy 库存，$z_{safety}=0.5$；
- shipping cost 使用共同公式：固定箱费 8.759，单位成本
  $0.423+0.000541\times distance$；
- dummy variable cost 使用真实候选中的最大成本乘 2；dummy 箱费的具体设置写入 manifest；
- 城市和 FC 位置来自公开仓库 CSV，选择规则固定，不按算法改变。

主表只使用 $q_{max}=5$，不额外生成 N2 或 N10。$q_{max}\in\{2,5,10\}$ 的变化统一放到 E2，避免主表与规模实验重复。

### 7.3 主表算法行

正式行如下：

1. `V7-679`；
2. `Myopic-JS`：每单按当前库存选择商品级最近/最低 variable cost 的真实 FC；
3. `Myopic-MaRepo`：Ma 仓库的固定 nearest-stocking 版本，放附表，避免两个不同 Myopic 被混称；
4. `Independent (IPFC)`；
5. `DPFC (JS)`；
6. `DILATE (Ma)`；
7. `ForceOpen (Ma)`；
8. `Amil-$\nu=0$`；
9. `Amil-$\nu=0.01$`；
10. `Amil-$\nu=0.1$`；
11. `Amil-$\nu=1$`；
12. `Zhao-Myopic`（2026-10-09 新增）：Zhao–Wang–Xin (2025) RDC–FDC 两层网络 Myopic policy 的一般网络适配——dummy facility 对应 RDC（无限库存），真实 FC 对应 FDC 层，每单对即时总成本（变动成本 + 实际使用中心箱费）做精确最小化（枚举真实 FC 使用子集），无需求预测、无离线 LP。实现于 `static/src/base_algorithm/zhao_wang_xin/`。

Ma 仓库中的 `JS` 与 Jasin DPFC 都指向同一类相关舍入。主表只保留经交叉测试确认的一个 canonical `DPFC (JS)`，避免重复占两行；两份实现的边际分布与成本分布一致性作为 E0 测试，而不是主结果。

### 7.4 Amil-$\nu^*$ 的选择

主表必须展示四个 $\nu$，不能只显示最优者。后续 E2–E5 为控制计算量只带一个 Amil 版本时：

1. 用 E1 五个固定实例的结果选择最低平均 regret 的 $\nu$；
2. 若 regret CI 重叠，选择离线/在线更快或更简单的较小 $\nu$；
3. 冻结为 $\nu^*$；
4. E2/E4 使用各自固定实例和 arrival streams，不从 E1 重用结果；
5. 正文写明 $\nu^*$ 是预先选择的超参数，不称为 oracle-best。

可在附录额外报告“每个场景事后最优 $\nu$”，但必须标为 oracle tuning upper benchmark。

### 7.5 主表列

推荐正文表：

| Algorithm | Cost | Regret/DLP | Offline s | Dispatch ms/order | Split rate | Real FC/order | Dummy unit rate |
| --------- | ---: | ---------: | --------: | ----------------: | ---------: | ------------: | --------------: |

主表每格只显示 mean，不显示 95% CI；不确定性区间保留在 aggregate 数据和补充材料中。cost 只在该固定场景内部比较。`packages_per_order_all`、consolidation rate、ending inventory 和 runtime quantiles 放附录。

## 8. E2：规模稳定性与计算增长

### 8.1 实验对象

- 主角：V7-679；
- 标准评比：DPFC、DILATE、冻结后的 Amil-$\nu^*$；
- Myopic 可作为无 presolve 的 runtime anchor，但不进入所有图；
- ForceOpen 若 E1 明显优于 DILATE，则加入，否则留在附录。

### 8.2 两阶段设计

全因子网格会极其昂贵，因此分为：

**E2a：单因素/低阶交互扫描**

- 地区 $J\in\{10,30,99\}$；
- 真实 FC $K_{real}\in\{3,5,10\}$；
- 最大订单大小 $q_{max}\in\{2,5,10\}$；
- horizon $H\in\{10^3,10^4,10^5,10^6\}$；
- 商品数随地理规模取 $I\in\{20,50,100\}$，但主分析固定 I，避免同时变化无法归因；
- 其余变量固定在主场景基准。

先做 one-factor-at-a-time，再补 $H\times q_{max}$ 和 $K\times q_{max}$ 两个理论最重要的交互。

**E2b：论文正文大型二维网格**

固定：

- $J=99$；
- $K_{real}=10$，另有 dummy；
- $I=100$；
- $p_{stock}=0.75$；
- 每个 order size 10 个订单类型；
- 论文共同 shipping cost。

行取 horizon
$H\in\{10^3,10^4,10^5,10^6\}$，列取
$q_{max}\in\{2,5,10\}$。

cd /Users/crimson/Desktop/Working/Online-Fulfillment

conda run -n ai python -u experiments/run_v7_679_paper.py generate --experiment E2

conda run -n ai python -u experiments/run_v7_679_paper.py run 
  --experiment E2 
  --algorithms v7_00679 dpfc dilate 
  --arrival-seeds 147 505 973 1681 2857 4697 5508 6827 8388 9672 
  --processes 6 
  --resume

conda run -n ai python -u experiments/run_v7_679_paper.py report --experiment E2

生成两张 679 主表：

并行执行按 `instance_seed` 分批：先完整补齐全部 18 个场景的一个
instance seed，再进入下一个；每批内部按 `instance × algorithm` 并行。
只有主进程写结果文件，因此 `--resume` 可安全复用已经完成的逻辑主键。
并行 pass 用于成本与 regret；论文正式 runtime 仍使用 4.4 节规定的独立串行
timing pass，不能直接采用并行竞争下的 wall-clock 时间。

**表 A：mean regret vs DLP**

| Horizon\$q_{max}$ | 2 | 5 | 10 |
| ----------------- | -: | -: | -: |
| $10^3$          |   |   |    |
| $10^4$          |   |   |    |
| $10^5$          |   |   |    |
| $10^6$          |   |   |    |

**表 B：dispatch ms/order**，行列完全相同。离线时间另做表 C，因为它主要随 LP 维度而非模拟 horizon 线性增长，但库存尺度和数值条件仍可能影响求解。

每格默认 5 个 instance seeds × 10 个 arrival seeds；若方差或 CI 过宽再扩到 10×10。`--n-instance-seeds` 和 `--n-arrival-seeds` 必须可配置。

### 8.3 折线图

至少四张：

1. 横轴 $\log_{10}H$，纵轴 regret/DLP，每条线一个算法；按 $q_{max}$ 分面；
2. 横轴 $\log_{10}H$，纵轴 dispatch ms/order；按 $q_{max}$ 分面；
3. 横轴 $q_{max}$，纵轴 regret/DLP；按 horizon 分面；
4. 横轴 $q_{max}$，纵轴 offline total seconds，y 轴对数尺度。

线为 mean，阴影为 95% CI。若方法 TIMEOUT/OOM，曲线在该点终止并用专门符号标注，不能用 0 或上一点填补。

### 8.4 规模实验的可行性风险

- Amil method LP 对 $q_{max}$ 指数增长，$q_{max}=10$ 很可能 OOM；这本身是论文已强调的结果。
- DPFC 当前 partition 预计算虽然不是枚举 $K^q$，但在 $Q\times J\times K\times q^2$ 上会变重。
- 679 的聚合 LP 变量约随 $QJ Kq$ 增长，并求两个 LP；99×10×100 场景应先只生成模型并记录变量数，再决定完整求解。
- $H=10^6$ 的主要负担是 simulation calls；先在 $10^5$ 估计每算法总时间，再生成资源预算。

## 9. E3：679 祖先链与演进线

### 9.1 已解析的主祖先链

当前单父代主链为：

```text
19 → 30 → 50 → 94 → 131 → 174 → 268 → 312 → 435 → 652 → 679
```

对应 generation 为 0、1、2、4、6、8、10、12、15、18、19。没有出现在链中的 generation 表示该血统当代未被替换，不应插值成一个虚构个体。

### 9.2 两套轨迹

1. **历史训练轨迹**：直接使用每个 `result.json` 中当时的 cost/regret/runtime，体现进化系统当时看到的 fitness；
2. **统一重评轨迹**：所有祖先重新跑相同的 `canonical_10city_5fc_20item_n5` 固定实例与相同 arrival streams，用于排除历史评估配置变化。

正文以 held-out 轨迹为结论依据，历史轨迹作为进化过程记录。

### 9.3 变异标签

每一条边保存：

- `origin`：init、presolve mutation、dispatch mutation、human-tag mutation；
- 父子个体 id 与 generation；
- 生效的 human/consistency tag；
- presolve/dispatch 哪个文件发生改变；
- 结构化语义标签，例如 `shadow-cap calibration`、`horizon contract`、`LP simplification`、`candidate pruning`、`beam search`；
- 代码行数、artifact 大小、LP 次数、candidate/beam 上限变化。

语义标签必须来自 prompt/tag 与代码 diff 双重核对，不能只依据 `origin` 猜测。

### 9.4 改善量

对父代 $p$ 和子代 $c$ 使用直接的 child-parent 变化，不做符号反转：

$$
\Delta C_{p\to c}=C_c-C_p,
\qquad
\Delta C\%_{p\to c}=\frac{C_c-C_p}{C_p}\times100\%.
$$

负值表示成本下降，正值表示成本上升。Dispatch 时间变化同样使用
$(t_c-t_p)/t_p$，负值表示加速。

同时报告：

- regret change；
- dispatch speedup $t_p/t_c$；
- presolve speedup；
- 从 19 到当前节点的累计改善；
- paired 95% CI，判断小 delta 是否超过随机噪声。

图使用双面板：上面是 cost/regret 轨迹，下面是 online/offline runtime；每个节点注释变异方法。不要只画训练最优包络，因为 652→679 是以少量成本回退换取显著 presolve 简化的 trade-off。

## 10. E4：最后 20% 非 i.i.d. 需求突变，冻结 presolve

### 10.1 核心设定

- 先按训练分布 $\lambda^0$ 在 $t=0$ presolve 一次；
- $0\le t<0.8H$ 使用 $\lambda^0$；
- $0.8H\le t<H$ 突然切到 $\lambda^1$；
- 所有算法均不重新 presolve；
- 679 仍接收真实当前库存 $S(t)$ 和绝对时刻 $t$；
- 所有算法共享同一 piecewise arrival stream。

### 10.2 不能只做一种 shock

至少包含：

1. `volume_up`：总到达率上升，例如 0.60→0.90，mix 不变；
2. `volume_down`：总到达率下降，例如 0.90→0.60；
3. `single_to_multi`：总到达率与地区质量不变，把概率质量从单商品移到大订单；
4. `multi_to_single`：反向 mix shock；
5. `hot_item`：把概率质量移向含某个稀缺商品的订单，总到达率不变；
6. `region_shift`：需求从一个地区迁移到另一个地区，总到达率不变。

概率变化后必须满足 $\lambda_t\ge0$ 且
$\lambda_{0,t}+\sum_{qj}\lambda_{qj,t}=1$。mix/region shock 应保持总到达率，才能把“需求构成变化”与“需求量变化”分开。

### 10.3 比较对象

- V7-679；
- DPFC；
- DILATE；
- Amil-$\nu^*$。

第一阶段不构造 `no-scarcity`、`fixed-time` 或 `terminal-fix` 等 679 改写版本。实验框架保持 dispatcher 接口可替换，未来若确认需要做机制消融，可以注册新算法而不改变 baseline 和实例。

### 10.4 指标与正确的分母

主跨算法指标：

- full-horizon total cost；
- full-horizon regret vs **piecewise-demand DLP**，其需求容量为
  $0.8H\lambda^0+0.2H\lambda^1$；
- 最后 20% 的 cost/order、dummy unit rate、split rate 和 real FC/order；
- shock 前库存向量 $S(0.8H)$、最终剩余库存和关键 item 的库存轨迹；
- pre-shock 与 post-shock 分段累计成本曲线。

不能直接把“最后 20% 成本”除以初始全周期 DLP，也不能用各算法不同的 $S(0.8H)$ 求出不同 DLP 后再把这些 ratio 当作完全可比。若要衡量 re-presolve 的价值，应从每个算法自己的 $S(0.8H)$ 分叉出 frozen/re-presolve 两个 counterfactual，并做算法内 paired comparison。

### 10.5 预期能检验的现象

679 的 penalty 同时依赖当前库存和剩余时间。第一阶段只观察原算法在不同 shock 下是否更晚耗尽关键真实库存、是否减少 shock 后 dummy 使用，以及订单 mix 变化时 consolidation 是否稳定。由于不做 679 内部消融，即使观察到优势，也只能写成“与该机制一致的证据”，不能写成对 $S(t),t$ 因果贡献的证明。

## 11. E5：定期 presolve 的动态需求实验（暂缓）

实现基于 `dynamic/experiments/dyna_step/exp_a_sub_simple.py`，但正式接入 679 时必须保留该脚本已经验证的关键协议：

- fixed change points 与 jittered change points；
- estimated demand 与 true current-regime demand 使用相同更新网格；
- frozen policy 作为 L0/DPFC0 anchor；
- period seed 保证逐期 paired arrivals；
- estimator 使用“最近若干 periods”而非“最近若干 arrival records”；
- v7 adapter 必须把绝对时刻转换为 artifact epoch 内的相对 $t'=t-t_0$，并传入剩余子问题 horizon；否则 679 的 `rate_horizon-t` 会被重复减去 $t_0$。

### 11.1 正式 modes

对 679、DPFC、DILATE 和 Amil-$\nu^*$：

- `Frozen`：只在 $t=0$ presolve；
- `Periodic-Estimated@P`：每 $P$ 期用历史估计需求重新 presolve；
- `Periodic-True@P`：相同 $P$，使用当前 regime 真实需求，作为信息 oracle；
- `ChangePoint-True`：在真实 change point 更新，作为上界式 oracle；
- 可选 `ChangePoint-Detected`：需求检测器触发更新，用于更现实的政策。

更新间隔建议先使用现有 $P\in\{500,1000,2000\}$，再按 horizon 比例归一化。

### 11.2 额外动态指标

- cost/regret；
- dispatch 时间；
- 每次 presolve 时间、总 presolve 时间和 amortized total ms/order；
- 更新次数；
- 每个 change point 后的 adaptation regret；
- estimated-vs-true information value；
- 变化检测延迟；
- 每段 dummy rate 和库存轨迹。

动态实验中只报 dispatch 时间会偏袒高频 re-presolve；必须同时报告

$$
\mathrm{amortized\_ms/order}
=\frac{\mathrm{dispatch\_sec}+\sum_u\mathrm{presolve\_sec}_u}
{N_{arrivals}}\times1000.
$$

## 12. E6：暂缓的 679 特色实验

本节不在第一阶段实现。待进一步审查 679 后，再决定是否保留机制消融、beam gap 和箱费强度实验。

### 12.1 机制消融

最少四行：

- 679-full；
- expected LP only：不加入单个 multinomial scenario dual；
- no scarcity penalty：只做即时运输成本 + 箱费 beam search；
- no joint search：保留 penalty，但逐商品贪心。

可再测试 beam width
$B\in\{1,4,14,32,\infty\}$ 和每商品候选数
$C\in\{2,6,12,K\}$，画 cost–runtime Pareto frontier。这能直接说明 14/12 是否合理，而不是偶然常数。

### 12.2 Beam search 当前订单最优性 gap

从仿真中分层抽取订单状态 $(q,j,S,t)$，用精确枚举或小 MIP 求

$$
\min_\sigma
\sum_i(c_{\sigma(i),ij}+penalty_{\sigma(i),i})
+\sum_{k\in used(\sigma)}b_{kj}.
$$

报告 679 beam 的 per-order objective gap、匹配精确解比例、gap 随订单大小/候选数的变化。这是证明“速度来自可控近似，而非成本计算错误”的强诊断。

### 12.3 箱费强度实验

用 $\beta_b\in\{0,0.5,1,2,4\}$ 乘所有真实与 dummy 箱费。$\beta_b=0$ 是无 consolidation coupling 的控制组；箱费越大，订单级联合搜索应越有价值。报告 cost decomposition：variable、real fixed、dummy fixed、dummy premium。

### 12.4 受控后期库存 checkpoint（暂缓）

这里不延长完整 horizon 后直接缩放初始库存。正确设计是：

1. 对完整固定 instance 在 $t=0$ 做一次 presolve；
2. 取 $t_0=0.8H$，只观察剩余 $H_{seg}=0.2H$；
3. 为所有算法设置完全相同的受控 checkpoint 库存

   $$
   S^{checkpoint}_{ki}(\rho)
   =\max\left\{0,
   \operatorname{round}\left(\rho\frac{H_{seg}}H S^0_{ki}\right)
   \right\};
   $$
4. 不重新 presolve，679 按绝对时刻 $t_0+s$ dispatch；
5. 所有算法重放同一段到达流；
6. 使用条件于 $S^{checkpoint}$、$H_{seg}$ 和原需求分布的 segment DLP 作共同参考。

再扫描 $q_{max}\in\{2,5,10\}$ 与库存倍率 $\rho$。这相当于人为进入一个“后期库存较紧”的共同状态，研究相同剩余库存、相同到达流下的派单响应，而不是把前 80% 各算法不同的库存决策混入结果。

679 的进化训练使用 20 个 basic instances 的平均，不是本文的 paper-style instances。因此第一阶段不再单列训练分布外实验；E1/E2 本身已经是与训练场景不同的外部测试。也不再安排 item-DLP、method-LP 与精确 pattern LP 的松弛严格性比较。

## 13. 论文原生附表：不能遗漏但不应污染主表

为回应 reviewers 对复现真实性的疑问，建议保留三个独立附表：

1. **Jasin-native**：horizon sweep、IPFC/DPFC/Myopic、纯 shipment-count；
2. **Ma-native**：Setup 1/2、五算法、真实 FC/order、$p_{carry}$ 和 $n_{max}$ sweep；
3. **Amil-native**：$\nu$ sweep、30×100、非 i.i.d. selective protection、LP size/runtime 表。

这些表的目的不是再次证明 679 最好，而是证明 Python baseline 没有因统一场景改造而失真。作者原始 RNG 或已失效数据无法完全恢复时，标题必须写 `parameter reconstruction`，不能写 bit-for-bit reproduction。

## 14. 当前已经能够得出的结论

根据现有 8 个有效 `test_instances` 和 3 个论文参数重构实例、每实例 10 个 arrival seeds，目前只能形成以下**预备性结论**：

1. 在共享测试实例上，679 的平均 regret/DLP 为约 1.0022，低于当前主入口 DPFC、DILATE 和 Amil-$\nu=0$；
2. 在 3 个论文参数重构实例上，679 的平均 regret/DLP 约 1.0456，也低于这三个入口；
3. 679 的在线时间高于这些舍入 baseline，但仍在百分之一毫秒量级；
4. 679 在最终种群中是成本质量与速度的明显 knee point，691/699 代表更快 presolve、较高 regret 的取舍；
5. 代码审计没有发现在线箱费重复计算、容量方向错误或“梯度上升用反”等明显 OR 原理错误。

当前**不能**声称：

- 679 普遍支配论文方法；
- 对 99 城市、10 FC、$q_{max}=10$ 或 $H=10^6$ 仍保持优势；
- 对非 i.i.d. demand 更鲁棒；
- 优势确实来自 time/inventory penalty；
- 结果在统计上显著；
- 679 具有论文 baseline 那样的 competitive ratio 或渐近保证。

原因是 baseline panel 不完整、实例 seed 太少、缺少 CI/paired test、Amil 未调 $\nu$、缺少机制消融和规模/非平稳实验。

## 15. 推荐的论文实验叙事

如果上述实验成立，最有力而且不过度承诺的叙事是：

1. **主效果**：在完整经典 baseline panel 上，679 以更高在线计算量换取更低经验 DLP regret；
2. **可扩展性**：其在线 beam width 固定，因此 dispatch 随订单大小近似线性增长；离线 LP 是主要规模瓶颈；
3. **机制**：LP-calibrated scarcity penalty 改善稀缺库存分配，订单级 beam search 改善高箱费场景 consolidation；
4. **鲁棒性**：即使 artifact 冻结，实时 $S(t),t$ 反馈在 late shock 下仍提供部分自适应，但不能替代重新估计需求；
5. **动态价值**：周期性 re-presolve 进一步适应需求漂移，收益必须与额外离线计算一起衡量；
6. **边界**：方法是经验 heuristic，没有 Ma/Amil 的 worst-case 理论保证，在极大订单或末期 future-floor 处存在可解释的近似风险。

这样的结论比单纯报告“679 cost 最低”更完整，因为同时回答效果、速度、机制、稳定性、动态适应和局限性。

## 16. 实施顺序与阶段验收

### Phase 1：统一测量层

- 注册完整算法 panel；
- 扩展 simulator/order record，加入真实 FC 数和 dummy-order 指标；
- 分离 arrival RNG 与 policy RNG；
- 实现统一 raw schema、manifest、CI 和 timing pass；
- E0 全部通过。

验收：小实例每个算法均可复现；共享 arrival hash 相同；计时字段和成本字段完整；无重复主键。

### Phase 2：E1 主表

- 生成 `canonical_10city_5fc_20item_n5` 的 5 个固定实例；
- 正式运行 5×10；
- 从四个 Amil 行中选择后续实验使用的 $\nu^*$；
- 输出正文表、附表和 paired CI。

验收：所有 11 行都有成功率、成本、regret、在线/离线时间和库存/consolidation 指标；失败行明确记录。

### Phase 3：E2 scale

- 先模型规模 probe；
- E2a 单因素；
- 再运行 99×10 的 E2b 网格；
- 生成两张矩阵表和四张折线图。

验收：每格 seed 数、成功率和 CI 可见；TIMEOUT/OOM 被保留；runtime 在隔离 pass 中取得。

### Phase 4：E3 祖先链

- 记录历史训练轨迹；
- 对全部祖先做统一固定实例、相同 arrival streams 的重评；
- 核对每条边的 mutation/tag/code diff；
- 输出 cost/regret 与 online/offline runtime 演进线。

验收：held-out 重评是正文主轨迹；历史轨迹仅作为过程信息；每个 delta 使用相同 paired runs。

### Phase 5：E4 非平稳 frozen presolve

- 六类 late shock；
- 679、DPFC、DILATE、Amil-$\nu^*$ 比较；
- piecewise DLP 与分段轨迹。

验收：能区分 volume、mix、item 和 region shock；结论有库存/惩罚轨迹支持。

### Phase 6：E5 动态再求解

- 在现有 `exp_a_sub_simple.py` 协议上接入 679、DILATE、Amil；
- estimated/true/frozen 同网格；
- 报 amortized total runtime。

验收：epoch-relative time adapter 有 probe 测试；需求估计窗口按 periods；动态 cost 与更新成本均可追溯。

## 17. 第一阶段已冻结的决定

1. 实验实现放在 `experiments/`，结果放在 `experiments/results/v7_679_paper/En_*`；
2. 统一脚本支持 `--experiment all` 和单独 E1/E2/E3/E4；
3. 第一阶段使用 5 个固定 instance seeds × 10 个 arrival seeds；
4. E1 只使用 $q_{max}=5$，N2/N10 放入 E2；
5. E3 正文使用统一重评轨迹，历史轨迹同时保存；
6. E4 不加入修改版 679；
7. 训练外泛化和 LP 松弛严格性不单独立项；
8. 受控后期库存 checkpoint、E5 动态再求解和其他 679 机制实验暂缓；
9. E2 生成代码覆盖完整参数网格，报告阶段允许按正文需要筛选，但 raw 数据不得删减；
10. 正式开始顺序为：生成实例 → 固定结果格式 → 实现并运行 E1–E4。
