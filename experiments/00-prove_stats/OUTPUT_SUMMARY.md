# T2–T3 指标汇总（GPT-5.5 / GPT-6.1-sol）

测试目标阈值：`myopic_js` 在 `basic_081, basic_090, basic_100`、seeds `[111,202,303]` 上平均成本 `118520.20695`。测试筛选按训练成本不差于终代最差训练成本；终代成员全部纳入。T2 的 p/r 为运行过程里可观测的操作级计数，不是独立 run 概率。

| 模型 | 指标 | 分子 / 分母 | 结果 | 解释/口径 |
|---|---|---:|---:|---|
| GPT-5.5 | T2 Presolve 改进率 p | 52 / 274 | 18.98% | 训练集成本优于父代（初始化对固定 baseline）；合并已记录的完整/中断轨迹 |
| GPT-5.5 | T2 Dispatch 改进率 r | 32 / 256 | 12.50% | 固定 Presolve 的 Dispatch mutation 优于父策略；操作级合并计数 |
| GPT-5.5 | T2 P+D 搜索块 q（测试阈值） | 29 / 274 | 10.58% | 任一适配结果测试成本低于阈值；未测块按未成功计，故为保守下界；29 个有测试结果的块中 29 个成功 |
| GPT-5.5 | T2 历史个体胜过终代最差比例 | 37 / 342 | 10.82% | 最新完整 run；筛选后测试 38 个历史个体，37 个胜过终代最差成员；342 是所有非终代个体数，未入测者按未胜过计 |
| GPT-5.5 | T2 每代测试最优被丢弃比例（当前定义） | 4 / 17 确认；2 轮未知 | 23.53%–35.29% | 每代新生成个体中测试最优者是否进入该代 survivor；15/17 轮可判定，4 丢弃、11 保留 |
| GPT-5.5 | T3 单次 P+D 块 q_A | 29 / 274 | 10.58% | 与上面 q 相同，阈值成功块；调用成本下界 1369/274=5.00 次/块，成功块 145/29=5.00 次/成功块 |
| GPT-5.5 | T3 单次 whole-policy q_W | 30 / 738 | 4.07% | 测试阈值成功的完整策略候选 / whole-policy 调用；未测候选按失败，保守下界；1 次 API 调用/尝试 |
| GPT-6.1-sol | T2 Presolve 改进率 p | 23 / 52 | 44.23% | 训练集可观测改进；排除当前仍在运行、快照不完整的 run |
| GPT-6.1-sol | T2 Dispatch 改进率 r | 10 / 120 | 8.33% | 同上，操作级合并计数 |
| GPT-6.1-sol | T2 P+D 搜索块 q（测试阈值） | 28 / 52 | 53.85% | 未测块按未成功计的保守下界；28 个有测试结果的块中 28 个成功 |
| GPT-6.1-sol | T2 原始收缩保留率 R | 1 / 1 | 100% | 仅 1 个可匹配收缩轮，样本很小 |
| GPT-6.1-sol | T2 历史个体胜过终代最差比例 | 110 / 187 | 58.82% | 最新完整 run；筛选后测试 113 个历史个体，110 个胜过终代最差成员；187 是所有非终代个体数 |
| GPT-6.1-sol | T2 每代测试最优被丢弃比例（当前定义） | 5 / 17 | 29.41% | 17/17 轮可判定；每代新生成测试最优者有 5 轮没有进入该代 survivor |
| GPT-6.1-sol | T3 单次 P+D 块 q_A | 28 / 52 | 53.85% | 与上面 q 相同；调用成本下界 257/52=4.94 次/块，成功块 137/28=4.89 次/成功块 |
| GPT-6.1-sol | T3 单次 whole-policy q_W | 36 / 827 | 4.35% | 测试阈值成功完整策略 / whole-policy 调用；未测候选按失败，保守下界；1 次 API 调用/尝试 |

## T3 固定 API 预算的发现概率和最佳测试成本

下面的 Q(B) 是“独立 run 数 / 该配置 run 数”，不是把同一轨迹的个体当作独立重复。最佳成本来自当前已评估候选样本，且预算截点依据调用日志。各提示词/配置分开列，不能跨配置直接当成严格方法对照。空值表示该预算前没有已发现阈值内候选。测试阈值同上。

| 模型 | 配置 | 方法 | API预算 B | 成功 run / 总 run | Q(B) | 截止预算最佳测试成本 |
|---|---|---|---:|---:|---:|---:|
| GPT-5.5 | medium updated prompt | Two-stage | 50 | 0/2 | 0% | — |
| GPT-5.5 | medium updated prompt | Two-stage | 100 | 1/2 | 50% | 110497.0688 |
| GPT-5.5 | medium updated prompt | Two-stage | 200 | 2/2 | 100% | 110497.0688 |
| GPT-5.5 | medium updated prompt | Two-stage | 300 | 2/2 | 100% | 110497.0688 |
| GPT-5.5 | medium updated prompt | Two-stage | 400 | 2/2 | 100% | 110495.2422 |
| GPT-5.5 | medium updated prompt | Free | 50 | 0/1 | 0% | — |
| GPT-5.5 | medium updated prompt | Free | 100 | 0/1 | 0% | — |
| GPT-5.5 | medium updated prompt | Free | 200 | 1/1 | 100% | 110581.0942 |
| GPT-6.1-sol | updated prompt paired | Two-stage | 50 | 0/2 | 0% | — |
| GPT-6.1-sol | updated prompt paired | Two-stage | 100 | 1/2 | 50% | 110462.8857 |
| GPT-6.1-sol | updated prompt paired | Two-stage | 150 | 2/2 | 100% | 110443.6370 |
| GPT-6.1-sol | updated prompt paired | Two-stage | 200 | 1/1 | 100% | 110463.0044 |
| GPT-6.1-sol | updated prompt paired | Two-stage | 250 | 1/1 | 100% | 110461.9933 |
| GPT-6.1-sol | stream paired | Free | 50 | 0/1 | 0% | — |
| GPT-6.1-sol | stream paired | Free | 100 | 0/1 | 0% | — |
| GPT-6.1-sol | stream paired | Free | 200 | 1/1 | 100% | 110431.7982 |
| GPT-6.1-sol | stream paired | Free | 300 | 1/1 | 100% | 110431.7982 |
| GPT-6.1-sol | stream paired | Free | 400 | 1/1 | 100% | 110431.7982 |

说明：GPT-5.5 与 GPT-6.1-sol 的 Q(B) 轨迹数很少，特别是 Free 多为 1 条，因此比例只作描述，不宜解读为稳定概率。固定预算表由 `fixed_budget_discovery.csv` 当前评估快照提取；更换候选测试样本后最佳成本可能变化。
