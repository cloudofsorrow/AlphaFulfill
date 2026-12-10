# 三条演化路径的独立测试集对比

入口：`compare_test_populations.py`。不调用生成模型、checker 或其他 API，不修改原 run、种群、checkpoint 或演化评测缓存。

## 本次固定口径

- 三组：Human expert（解压后的历史 run）、Astra basic（r005）、Astra OM deep（r005-cost-002）。
- 测试实例：`static/data/instances/basic_test20` 按目录名排序取前 5 个，即 basic_081–basic_085。
- 每个实例 seed=111、222，共 10 次测试；三组使用相同实例与 seed。P 对每个实例构建 Artifact，D 使用原生 V7 仿真接口。
- DLP：`static/src/base_algorithm/jasin_sinha/dlp.py` 的确定性期望需求 LP，取 `solve_dlp(instance).optimal_cost`，包含库存容量、逐件成本和箱费耦合；每个实例一个分母，两个 seed 共用。
- 每个候选的指标是 10 个 `cost / DLP` 的算术平均。每代选择该代存活种群中平均 regret 最小的一个候选，记录其 ID 和平均 cost。不是平均 cost / 平均 DLP，也不是每个测试分别挑赢家。
- 点是当代种群的最小值，不是历史累计最小值，所以允许曲线回升。测试集只用于这里的事后比较，不把赢家或分数反馈给 evolve；这种“测试集选优”曲线也不代表按训练指标预选个体后的无偏泛化估计。

## 如何还原当代种群

两组 Astra 取每代第一个 `checkpoint_phase=generation_complete` checkpoint，跳过 working 状态，忽略后续尚未完成代。Human 历史 run 没有逐代 checkpoint，使用 `consistency/gen_XXX.json` 中的完整审核对象清单；仅在少一个对象且有唯一匹配的 trusted baseline 时补回它。每代都核对原记录中的种群人数及有限训练 cost 的极小值和极大值；不把生成过但已淘汰的个体纳入。Human 的 g016–g018 曾保留训练 cost=inf 的个体，它们仍是当代成员并参加独立测试；原 generation_stats 的 cost 范围不含这些 inf，核对时采用相同口径。

`population_membership.json` 保存成员 ID、还原方法、源文件路径及 SHA256；`code/` 保存实际重测代码。前 10 代（含 g000）共有 318 条成员记录：Human 105，Astra basic 104，Astra OM deep 109；代码去重后是 98 个 P/D 对、980 次真实仿真。Human 入选对象的 result 内源码与对应 .py 文件已核对一致。

## 执行和扩展代数

在 AlphaFulfill 根目录执行：

```bash
PY=/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python
LOOP=experiments/02-design/LLM_expert_loop

"$PY" "$LOOP/compare_test_populations.py" \
  --max-generation 10 --workers 12 \
  --output "$LOOP/analysis/test_comparison_first10"
```

`--max-generation 10` 表示 g000–g010。后续改为 19 即比较至 g019；尚不存在的完整代记录为 missing_generation，不伪造、不延长曲线。使用相同输出目录可复用已有候选测试缓存；修改代数不会使旧测试失效。也可以指定新输出目录，独立保留一份结果。

完整 g000–g019 结果保存在 `analysis/test_comparison_full19`，保留此前 first10 目录。完整面板共有 617 条种群成员记录、194 组不同代码，三条路径各 20 个代点。192 组完成全部面板，共 1920 次成功仿真；Human 的 2 组历史失效代码在首次测试出错，未以部分均值参与选优。初次扩展复用 first10 的 98 组完整结果，仅新增 96 组。此时仅调整了种群核对逻辑以兼容历史 inf 成员；原生 evaluator、测试面板、seed、超时和指标都未改变。`test_comparison_full19/provenance/cache_reuse.json` 保存逐项复用记录，旧评测脚本另存于 provenance，并核对了除种群验证函数外的 AST 完全相同。

重新生成完整数据与新版图表：

```bash
"$PY" "$LOOP/compare_test_populations.py" --max-generation 19 --workers 12 \
  --output "$LOOP/analysis/test_comparison_full19"
"$PY" "$LOOP/plot_test_comparison.py" \
  --input "$LOOP/analysis/test_comparison_full19/generation_best.csv" \
  --output-stem "$LOOP/analysis/test_comparison_full19/regret"
```

其他参数：`--seeds 111 222`、`--instance-count 5`、`--timeout-seconds 600`（每个候选完整面板的墙钟上限）、`--prepare-only`（只核对种群及生成清单）、`--retry-failed`（重测失败候选）。可重复使用 `--run '名称=/绝对路径/run'` 替换默认三组。

无需重测，重新生成采用加强对数显示和审核标线的主图：

```bash
"$PY" "$LOOP/plot_test_comparison.py" \
  --input "$LOOP/analysis/test_comparison_first10/generation_best.csv" \
  --output-stem "$LOOP/analysis/test_comparison_first10/regret"
```

只放大 g005 之后的曲线：

```bash
"$PY" "$LOOP/plot_test_comparison.py" \
  --input "$LOOP/analysis/test_comparison_first10/generation_best.csv" \
  --min-generation 5 \
  --output-stem "$LOOP/analysis/test_comparison_first10/regret_late_zoom"
```

默认纵向位置按 `log10(regret - 1)` 映射，刻度仍显示原始 regret，突出接近 DLP=1 区域的小差异。CSV 指标没有改变。这是平移后的对数显示，不是普通 `log(regret)`，图中有明确标注。使用 `--y-scale log` 可恢复普通对数轴；`--log-reference` 可配置平移参考值，默认 1。若任何值不高于参考值，程序拒绝作图并提示换尺度，不截断或修改数据。

`--review-generations 5 11 15 18` 指定审核代末，默认即这四个节点。当前图仅显示范围内的 g005，竖虚线正好位于该代格线；建议影响从下一代开始。完整代数图会自动显示其余节点。评测脚本自身仍保留原普通对数图；评测后用独立绘图入口生成新版主图，以保持已有评测源码指纹和测试缓存有效。

## 输出与故障处理

- `generation_best.csv`：每组每代一个点，含最佳候选 ID、平均 regret/cost、种群人数、成功/失败数。
- `candidates.csv`：所有当代成员的 10 次平均指标。
- `tests.csv`：逐成员、逐实例、逐 seed 的 cost、DLP、regret 和耗时。相同代码跨代复用测试，但此表按实际种群成员展开。
- `regret.png` / `regret.svg`：三条曲线；新版重绘采用明确标注的 `log10(regret - 1)` 显示，刻度标原 regret，竖虚线标审核代末。不会通过换底数声称放大曲线。
- `protocol.json` / `dlp.json`：测试配置、DLP 分母、代码与测试输入指纹。每次仿真的原始记录在 `traces/`，候选级结果在 `cache/`。
- `progress.json` / `evaluation.log`：已完成数量、失败数和运行日志。阶段中 CSV 会更新，但 pending 代不会画成正式点。

只有 10 次全部成功且数值有限的候选才能参与该代取最小值。失败候选不使用部分测试均值，不补造成本；CSV 保留错误和已完成测试。整代都失败则不画该代的点。失败不会打断其他候选的评估。

相同 P/D 代码在同一测试协议下只评估一次。缓存键包含源码/接口指纹、完整测试输入哈希、seed、超时和执行配置；测试结果缓存与 evolve 原缓存分开。BLAS 线程设为 1，DLP 分母计算单线程，候选测试随机预处理种子固定为 0；原生候选逻辑、求解精度和评价语义不改。

两条 Astra 线共享最初的五代；Human 是独立的历史演化线，初始种群不相同，历史标签曾影响生成名额。因此这张图是三条实际演化路径的描述性对比，不能把全程差异全部归因于专家身份或 prompt。
