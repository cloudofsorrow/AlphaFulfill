# Evolve T2–T3 指标提取

`extract_evolve_stats.py` 扫描 `results/02-design/R-two-stage-search` 下有 `summary.json` 的叶子运行，输出：

- `output/run_metrics.csv`：每条轨迹的 p、r、P+D 搜索块 q、whole-policy 单次 q 的分子分母，以及运行/API 调用信息。
- `output/presolve_blocks.csv`：每个 Presolve 搜索块及其 Dispatch 适配个体、父代训练成本和改进判定。
- `output/api_calls.csv`：按 `llm_raw/*/meta.json` 记录的实际调用及 phase/status。
- `output/candidate_roster.csv` 和 `.json`：归档个体、父子关系、来源调用 ID、训练集成本与错误状态。
- `output/arm_metrics.csv`：按模型和方法汇总操作级比例；其中轨迹数与 API 操作数分别列出，不能把同轨迹操作解释为独立重复。

运行示例：

```bash
conda run -n fulfill python experiments/00-prove_stats/extract_evolve_stats.py
```

阈值不应随意填写。`q`、`q_A`、`q_W` 只有在预先固定且对两种方法一致的目标成本下才有意义。若未提供 `--good-cost-threshold`，程序保留分子分母并将阈值成功率留空。p/r 当前按每条运行自身训练评价记录计算；不同运行的训练实例规模不一致时，只能在同设置内比较。

## 测试集成本、预算曲线和保留率

`evaluate_candidates.py` 先冻结合法且已有可执行代码/训练评估结果的候选名单，然后在 `basic_test20` 的固定抽样 `basic_081`、`basic_090`、`basic_100` 上用 seed 111、202、303 评估。测试筛选阈值是每条轨迹最后归档种群（已完成运行的终代种群；未完成运行的最后 checkpoint）中最差个体的训练成本；只测试训练成本不高于该阈值的历史个体，并始终包含该种群中的候选。这样筛选出历史上训练表现已够格参与末轮选择的候选。当前先从 2,971 个可执行候选筛到 512 个（减少 82.8%），再对每条轨迹保留整个最后归档种群，并从历史合格候选中按训练成本取前 5 个；最终评估名单为 258 个。这个历史候选名单是有偏的代表性抽样，不是随机样本。记录位于 `test_evaluation-filtered-20261105/`，每条运行的 managed evaluation 子目录保留逐实例、逐 seed 结果、输入面板快照、调用参数和日志。`myopic_js` 是同一小面板上的参考策略，其三实例平均成本将作为统一目标阈值。测试完成后运行 `finalize_test_metrics.py` 生成测试成本指标。 可复用命令如下：

```bash
conda run -n fulfill python experiments/00-prove_stats/evaluate_candidates.py \
  --seeds 111 202 303 --processes 8 --out-dir experiments/00-prove_stats/test_evaluation-<run-id>
conda run -n fulfill python experiments/00-prove_stats/finalize_test_metrics.py \
  --evaluation-dir experiments/00-prove_stats/test_evaluation-<run-id>
```

中断后用相同参数附加 `--resume`，程序复用冻结名单并跳过已完成轨迹。

该三实例估计只代表预先抽取的小测试面板，不等同于完整 20 实例结果。成本指标先对三个 seed 求实例内平均，再对三个实例等权平均；同一 seed 仅控制模拟随机流，不使不同个体成为独立轨迹。每个候选单独保留测试成本，不把不同个体混成一个算法。另报告每条轨迹最多五个历史候选的均值，并与最终种群均值分开。

待测试成本全部完成后，使用 `finalize_test_metrics.py` 将逐实例成本并回候选表，生成测试集阈值 q、T3 固定预算发现曲线和 T2 轮次保留率。固定预算的 Q 分母是该模型/方法下有可观察轨迹的独立运行数；预算内每条轨迹最多计一次成功。由于测试候选进一步采用代表性抽样，Q(B) 是被测候选中观察到的发现率下界，不等同于完整搜索轨迹的真实发现概率。保留率按 checkpoint 人群变化重建候选集，并限定在通过训练筛选且抽样到的候选中；它是样本内留存指标，不代表全体历史个体的精确 R。只有保留集和淘汰集都能匹配到测试成本时才计入有效轮次。

当前轮次级指标是：对每一代新生成的候选，在训练阈值筛选后的测试样本中找出测试成本最低者；若该个体没进入**当轮筛选后留下的种群**，就记一次丢弃。分母是演化总轮数，每轮最多记一次，初始化代 0 不计。它比较当轮 survivors，不比较终代种群。GPT‑5.5 为确认丢弃 4/17 轮（训练筛选导致 2 轮未知，故区间为 23.53%–35.29%）；GPT‑6.1‑sol 为 5/17 轮（29.41%，17 轮都有测试和 survivor 记录）。逐代明细见 `test_evaluation-unretained-threshold-20261105/generation_best_retention_by_round.csv`，汇总见同目录 `generation_best_retention_summary.md`。计算会读取检查点与 parent-branch event logs，可用 `finalize_generation_best_retention.py` 重算。

## 可观测性限制

- 旧运行没有对每轮全部候选统一做 held-out 评估，测试成本必须由这里的事后评估补齐。
- 如果 checkpoint 缺失，或 checkpoint 没有可重建的逐轮种群，相关轮次不进入 R 的分母。
- 部分历史 run 使用了不同提示、训练面板、预算和种群规模。报告默认按模型拆分，但正式 A/W 比较还须按 prompt/config 版本与相同预算分层，不能把所有记录合并成一个因果对比。
- `basic_test20` 是此前保留的测试数据。既然它现在用于终选/阈值设定，后续论文中应称为本次 held-out 评估面板；不要再把它当未触碰的最终 blind test。
