# AlphaFulfill

AlphaFulfill 用结构化程序进化搜索在线履约策略，并允许专家在搜索检查点审阅和引导后续生成。一个候选策略由 **presolve（离线信息构造）+ artifact（信息接口）+ dispatch（在线订单分配）**组成；所有候选共享同一履约模拟器、成本约束和库存约束。

本仓库面向合作者和后续开源复现，按论文的方法、实验设计与结果章节组织代码和证据。发布内容包括最终图表及经过核对的运行证据。

> **证据边界**：当前结果主要是单条轨迹、单个选中策略或事后评估的探索性结果。训练面板、反复用于筛选的面板和独立终测必须区分。下文明确标出哪些结果可以重跑、哪些只能重算汇总、哪些原始材料仍待补。

12 月补充实验的运行记录、主表、压力测试、用量审计和最终逐代图收录在 [补充实验归档](experiments/results/v7_679_paper/DECEMBER_EXPERIMENTS.md)。

## Codex 续跑与逐代结果

原版和 Minimal 统一采用同一停止规则。完成 g15 后，从 g16 开始计数，连续 3 代未刷新最低训练成本才结束。原版从 g07 续到 **g29**，Minimal 从 g10 续到 **g22**。两组继续使用各自原有的任务材料、训练实例和评估器。

| Codex 版本 | 测试集 | 最终四线图 | 运行报告 |
| --- | --- | --- | --- |
| Minimal，54 个候选 | Basic／High 120 组合／Max 600 组合 | [Basic](experiments/02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/basic/population_regret_four_runs.svg) · [High](experiments/02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/high/population_regret_four_runs.svg) · [Max](experiments/02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded/max/population_regret_four_runs.svg) | [g22 报告](experiments/01-capability/E-autonomous-agent-baseline/codex-context-minimal-patience3-001/final/REPORT.md) |
| 原版，63 个候选 | Basic | [Basic](experiments/02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-original-codex/population_regret_four_runs.svg) | [g29 报告](experiments/01-capability/E-autonomous-agent-baseline/codex-original-patience3-001/final/REPORT.md) |

四线图展示各代种群个体在同一面板上的最低平均 Cost / DLP。每档使用 5 个实例和相同的 10 个到货 seeds。逐代汇总、逐 seed 数据、实例版本和回放入口见 [补充实验归档](experiments/results/v7_679_paper/DECEMBER_EXPERIMENTS.md#codex-续跑与规模回放)。

## 图表与运行溯源

[实验来源与归档核对](experiments/results/v7_679_paper/run_evidence/README.md)把最终图表、逐次数据、输入及评估协议、运行归档和候选原件串起来。#679、#435、#513 和 #531 可按运行名和候选编号直接定位。Astra 主干和有效专家分叉均有可索引的候选账本及调用包。

## 仓库导航

| 路径 | 内容 |
| --- | --- |
| `static/src/scenarios/` | 静态实例生成、读取与面板格式 |
| `static/src/base_algorithm/` | Myopic、DPFC、Zhao、Amil 等履约策略及公开的策略输出 |
| `static/src/evolve_v7/` | Two-stage P+D 进化、prompt、评估、种群和 consistency checker |
| `static/src/evolve_free/` | Free whole-policy 生成对照 |
| `experiments/00-prove_stats/` | GPT 搜索操作、候选测试、固定 API 预算和 T4 统计 |
| `experiments/v7_679_paper/`、`experiments/results/v7_679_paper/` | E1 静态主表原始代码与结果，以及补充的 E2–E4 历史材料 |
| `experiments/01-capability/E-autonomous-agent-baseline/` | Kimi Code 自主策略开发工作区、轨迹与最终策略 |
| `experiments/02-design/LLM_expert_loop/` | 专家外循环、共同分叉、绘图和干预方向编码 |
| `dynamic/` | 动态需求生成、Frozen/Represolve 部署与动态批量评估 |
| `static/data/` | 论文使用的静态实例和开发面板 |
| `results/04-boundary/R-dynamic-transfer/` | 动态实验计划、逐条结果和四档汇总 |
| `scripts/` | 搜索、恢复、分支、终选、审计和运行管理入口 |
| `protocol/`、`EXPERIMENT_GUIDE.md` | 工程执行协议；属于历史运行说明，不替代各论文实验的实际计划 |

## 环境与最小检查

在仓库根目录执行：

```bash
python -m pip install -r static/requirements.txt -r requirements-api.txt
python scripts/check_bundle.py
python scripts/run_v7.py --smoke --n-instances 1 \
  --output-dir runs/pilot/baseline-001
```

静态和动态 LP 的默认后端是 **COPT**（`coptpy>=8.0.7,<9`），需要可用的 COPT 许可证。Kimi 自主策略使用 SciPy/HiGHS，不依赖 COPT。不要把许可证文件提交到仓库。

模型调用通过环境变量配置，源码不保存 URL 凭据或 API key：

```bash
export LLM_API_URL="https://your-openai-compatible-endpoint/v1"
export LLM_API_KEY="..."
export LLM_API_MODEL="..."

export LLM_DEEPSEEK_URL="https://api.deepseek.com"
export LLM_DEEPSEEK_API_KEY="..."
export LLM_DEEPSEEK_MODEL="deepseek-v4-pro"
```

`scripts/run_v7.py` 和 `scripts/run_dynamic.py` 会设置项目导入路径，不需要额外修改 `PYTHONPATH`。API 连通性检查会发出真实且可能计费的请求：

```bash
python scripts/test_api.py --model deepseek-v4-pro --use-config
```

## 公共任务、数据与评价口径

### 静态履约模型

- 实例生成与读取：[`static/src/scenarios/jasin_sinha.py`](static/src/scenarios/jasin_sinha.py)。包括城市/仓库、订单类型、需求率、库存、变动成本和固定箱费。
- 模拟器：[`static/src/base_algorithm/jasin_sinha/simulator.py`](static/src/base_algorithm/jasin_sinha/simulator.py)。每期最多一个订单；实仓库存有限，虚拟仓无限；每个实际使用的仓库都计一次当单固定箱费。
- DLP 参照：[`static/src/base_algorithm/jasin_sinha/dlp.py`](static/src/base_algorithm/jasin_sinha/dlp.py)。`Cost/DLP` 是相对期望成本松弛的描述性比值，不是实际到货轨迹上的最优差距。
- 通用静态比较器：[`static/scripts/eval/compare_individuals_baselines.py`](static/scripts/eval/compare_individuals_baselines.py)，输出逐 seed、逐实例和聚合 CSV，并记录拆单率、虚拟仓单位率、离线时间与每单 dispatch 时间。

### 面板不能混用

| 用途 | 实例 | arrival/order seeds | 说明 |
| --- | --- | --- | --- |
| 静态运营主表 E1 | `static/data/paper_common_instances/`，instance seeds 41001–41005 | 147、505、973、1681、2857、4697、5508、6827、8388、9672 | 5 个 canonical 实例 × 同一组 10 条配对到货流 |
| V7/T4 训练、Kimi 开发 | `static/data/instances/basic_20/`，basic_001–020 | 111 | 同一面板反复开发和选择，不是独立终测 |
| GPT 阈值与固定预算 | basic_081、basic_090、basic_100 | 111、202、303 | Myopic-JS 阈值 118520.20695；面板被反复筛选使用 |
| Human/Astra 共同分叉 | basic_081–085 | 111、222 | 每候选 5×2 次完整模拟，再取当代幸存种群最小值 |
| 动态需求 | basic_081–090 | change seeds 0–4；order seeds 0–4 | 每档 10×5×5=250 次/策略/部署模式 |

basic 系列与 E1 的生成参数不同：basic 使用随机城市、4 个实仓、26 种订单、fixed 需求、Poisson 风格库存和 0.9 到货率；不要套用 E1 的参数。instance seed、arrival/order seed 和动态 change seed 是三类不同随机性。

## Methodology

### One Decision Object: Presolve, Artifact, and Dispatch

- 接口与编译：[`static/src/evolve_v7/interface.py`](static/src/evolve_v7/interface.py)。`presolve(inst)` 生成 artifact；`dispatch(q,j,S,rng,artifact,t,T)` 返回当前订单的完整分配。
- Artifact 规范化、随机化与指纹：[`static/src/evolve_v7/artifacts.py`](static/src/evolve_v7/artifacts.py)。
- 候选可见的命名空间：[`static/src/evolve_v7/namespace.py`](static/src/evolve_v7/namespace.py)。
- 模拟前的分配规范化和模拟器中的库存修复是安全层，不应被解释为原始策略始终正确。

### The Inner Loop: Structured Program Evolution

- 主引擎：[`static/src/evolve_v7/eoh/evolution.py`](static/src/evolve_v7/eoh/evolution.py)。
- 搜索入口：[`scripts/run_v7.py`](scripts/run_v7.py) → [`static/src/evolve_v7/run_eoh_v7.py`](static/src/evolve_v7/run_eoh_v7.py)。
- Prompt 与初始基线：[`static/src/evolve_v7/prompts.py`](static/src/evolve_v7/prompts.py)、[`static/src/evolve_v7/baselines.py`](static/src/evolve_v7/baselines.py)。
- P 变异后生成多个 D adapter；D-only 变异保持父代 P 不变。父代选择、去重与锦标赛：[`static/src/evolve_v7/population.py`](static/src/evolve_v7/population.py)。
- 真实/随机/错配 artifact 的反事实评估：[`static/src/evolve_v7/evaluator.py`](static/src/evolve_v7/evaluator.py)。该检验只探测 artifact 是否被使用，不证明其经济语义正确。
- 自动 consistency 标签：[`static/src/evolve_v7/consistency_checker.py`](static/src/evolve_v7/consistency_checker.py)。checker 调用独立于 generator 的 `--max-api-calls` 预算。

### The Outer Loop: Expert on the Loop

- 通用审阅包、标签、同源 replay：[`scripts/export_review_packet.py`](scripts/export_review_packet.py)、[`scripts/record_review.py`](scripts/record_review.py)、[`scripts/prepare_replay.py`](scripts/prepare_replay.py)、[`scripts/run_replay.py`](scripts/run_replay.py)。
- 实际 Astra/Human 分叉工作流：[`experiments/02-design/LLM_expert_loop/README.md`](experiments/02-design/LLM_expert_loop/README.md)。
- 专家事件影响后续 prompt、父代优先级和搜索槽位，不重写历史评价。当前工程工具不等同于完整、不可篡改的人类行为审计系统。

### A Short Fulfillment Example

论文静态运营案例是历史 guided DeepSeek run 的 **个体 00679**，公开快照位于：

- [`our_method_e1/presolve.py`](static/src/base_algorithm/our_method_e1/presolve.py)：近似 order-flow fluid relaxation 与一个需求情景，生成 `preferred_rate`、`shadow_cap` 和 `rate_horizon`。
- [`our_method_e1/dispatch.py`](static/src/base_algorithm/our_method_e1/dispatch.py)：artifact 引导的有界 beam search，逐单计入实际使用仓库的固定箱费。
- [`our_method_e1/provenance.json`](static/src/base_algorithm/our_method_e1/provenance.json)：历史来源、训练面板、训练成本和源码 SHA-256。

动态实验使用的是同一历史主干终代种群中的**另一个策略 00435**，见 [`our_method/`](static/src/base_algorithm/our_method/) 及其 [`provenance.json`](static/src/base_algorithm/our_method/provenance.json)。两者不能互换。

## Experimental Methods and Results

以下顺序与论文第 6、7 章一致。

### 1. Operating Value of a Selected Framework Output

**设置与代码**

- 选中策略：上述 [`our_method_e1/`](static/src/base_algorithm/our_method_e1/)。
- 数据：[`paper_common_instances/manifest.json`](static/data/paper_common_instances/manifest.json)，5 个固定实例 × 10 条配对到货流，实例和到货流等权。
- 通用对比器：[`compare_individuals_baselines.py`](static/scripts/eval/compare_individuals_baselines.py)。
- 传统 baseline 注册：[`base_algorithm/benchmark.py`](static/src/base_algorithm/benchmark.py)；具体实现位于 [`jasin_sinha/`](static/src/base_algorithm/jasin_sinha/)、[`zhao_wang_xin/`](static/src/base_algorithm/zhao_wang_xin/)、[`amil_makhdoumi_wei/`](static/src/base_algorithm/amil_makhdoumi_wei/) 和 [`ma/`](static/src/base_algorithm/ma/)。
- 原实验统一入口与冻结配置：[`experiments/run_v7_679_paper.py`](experiments/run_v7_679_paper.py)、[`experiments/v7_679_paper/config.py`](experiments/v7_679_paper/config.py)。
- 原实例生成包装器：[`experiments/v7_679_paper/instances.py`](experiments/v7_679_paper/instances.py)；统一评估与聚合：[`evaluation.py`](experiments/v7_679_paper/evaluation.py)。
- HDPO-H3 推理与训练源码：[`static/src/base_algorithm/hdpo_fc/`](static/src/base_algorithm/hdpo_fc/)；主表 best checkpoint：[`run_h3/checkpoint_best.pt`](static/data/models/hdpo_fc/run_h3/checkpoint_best.pt)。
- PPO-G12 best checkpoint 与训练记录：[`dbg_g12_lrdecay/`](static/data/models/ppo_fc/dbg_g12_lrdecay/)。**PPO 原始策略、模型和训练源码仍缺失**；HDPO 训练入口引用的旧 `static.src.base_algorithm.ppo_fc.train.build_instance` 也仍缺失。

**论文结果与原始证据**

| Policy | Mean cost | Cost/DLP | Split (%) | Fallback units (%) | Dispatch (ms/order) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected AlphaFulfill output | 109735 | 1.0245 | 37.64 | 1.39 | 0.0481 |
| Myopic-JS | 117534 | 1.0971 | 47.89 | 0.18 | 0.0022 |
| Zhao-Myopic | 115771 | 1.0801 | 39.90 | 2.63 | 0.0179 |
| DPFC | 116473 | 1.0864 | 40.91 | 2.96 | 0.0025 |
| Amil (ν=0) | 112753 | 1.0530 | 39.04 | 2.22 | 0.0084 |
| HDPO-H3 | 117031 | 1.0917 | 43.54 | 0.18 | 0.4823 |
| PPO-G12 | 118130 | 1.1027 | 47.35 | 0.18 | 0.0815 |

**原始证据与复现入口**

- 运行网格与环境：[`E1_main_table/manifest.json`](experiments/results/v7_679_paper/E1_main_table/manifest.json)。原 manifest 的命令只是 `zhao_myopic_pair --resume` 的追加记录，不是生成全部结果的完整 shell 历史。
- 非学习算法：[`raw/seed_results.csv`](experiments/results/v7_679_paper/E1_main_table/raw/seed_results.csv)（650 条完整配对记录）、[`aggregate/algorithm_summary.csv`](experiments/results/v7_679_paper/E1_main_table/aggregate/algorithm_summary.csv)（13 个算法）和 [`tables/main_table.csv`](experiments/results/v7_679_paper/E1_main_table/tables/main_table.csv)。
- HDPO-H3/PPO-G12：[`blackbox/seed_results.csv`](experiments/results/v7_679_paper/E1_main_table/blackbox/seed_results.csv)（两种算法各 50 条）和 [`blackbox/summary.json`](experiments/results/v7_679_paper/E1_main_table/blackbox/summary.json)。
- DLP 便捷索引：[`aggregate/dlp_reference.csv`](experiments/results/v7_679_paper/E1_main_table/aggregate/dlp_reference.csv)；原始精度以逐 seed CSV 的 `dlp_cost` 为准。
- 其他历史结果：[`experiments/results/v7_679_paper/`](experiments/results/v7_679_paper/) 还保留 E2 scaling、E3 lineage 和 E4 late-shift；它们不属于当前论文五组主实验，运行所需输入与历史条件需分别核对。

**High／Max 主表扩展**

- 论文运营比较补测 High 120 和 Max 600，每档 5 个实例 × 10 个配对到货 seeds。含成本、Cost/DLP、离线耗时、在线 Dispatch 毫秒/单和运营指标。[运营主表 CSV](experiments/results/v7_679_paper/E1_main_table/tables/main_table.csv) · [论文 LaTeX 表](experiments/results/v7_679_paper/E1_main_table/tables/main_table_case_120_600.tex) · [逐轨迹 CSV](experiments/results/v7_679_paper/E1_main_table/raw/scale120_600_operating_seed_results.csv)
- 四档补充主表保留 E1、Basic 的历史结果，加入同一批新版 High／Max。Amil 展示 canonical E1 选出的 ν=0。[四档主表](experiments/results/v7_679_paper/E1_main_table/tables/main_table_appended.md) · [补充逐轨迹 CSV](experiments/results/v7_679_paper/E1_main_table/raw/scale120_600_supplement_seed_results.csv) · [复现说明](experiments/results/v7_679_paper/E1_main_table/replay/SCALE_120_600.md)

以下命令在新的输出目录重跑非学习算法面板，不覆盖原始证据；需要 COPT，但不调用 LLM：

```bash
export ALPHAFULFILL_RESULT_ROOT=runs/pilot/v7_679_paper-e1
python experiments/run_v7_679_paper.py run --experiment E1
python experiments/run_v7_679_paper.py run --experiment E1 \
  --algorithms zhao_myopic_pair --resume
python experiments/run_v7_679_paper.py report --experiment E1
unset ALPHAFULFILL_RESULT_ROOT
```

本次整理已用原始 41001/147 配对记录对公开版 00679 做实际模拟，成本 `119056.163527912708` 与原始结果一致；报表重算的浮点末位差异最大为 `1.82e-12`。HDPO/PPO 需要另行安装 PyTorch，基础 requirements 不强制安装该依赖。当前环境没有 PyTorch，因此只核验了 checkpoint 容器完整性，没有执行张量反序列化或模型推理；PPO 源码缺失也使 [`blackbox_e1.py`](experiments/v7_679_paper/blackbox_e1.py) 不能作为完整双模型重跑入口。

### 2. Autonomous Policy Development with Kimi Code

完整工作区位于 [`kimi-K3.1-Pro-high/`](experiments/01-capability/E-autonomous-agent-baseline/kimi-K3.1-Pro-high/)：

- 任务与信息边界：[`TASK.md`](experiments/01-capability/E-autonomous-agent-baseline/kimi-K3.1-Pro-high/TASK.md)。
- 独立评估器：[`evaluate.py`](experiments/01-capability/E-autonomous-agent-baseline/kimi-K3.1-Pro-high/evaluate.py)。
- 探索记录：[`exploration/NOTES.md`](experiments/01-capability/E-autonomous-agent-baseline/kimi-K3.1-Pro-high/exploration/NOTES.md)；每次评估的代码、输入和 `result.json` 保存在 `exploration/evaluations/`。
- 最终策略与报告：[`final/policy.py`](experiments/01-capability/E-autonomous-agent-baseline/kimi-K3.1-Pro-high/final/policy.py)、[`final/REPORT.md`](experiments/01-capability/E-autonomous-agent-baseline/kimi-K3.1-Pro-high/final/REPORT.md)。最终策略 SHA-256 为 `50b26b2c76e986544abcb9b7515ca0afc34aede0cd1b145e96a55a744b44b696`。

最终策略每 25 期用当前库存和剩余 horizon 重求 DLP，以容量对偶为库存影子价格，并精确枚举当单实仓子集。best observed development cost 为 **113550.42818061184**；最终交付复评得到完全相同的成本。全部结果都来自 basic_20、seed 111，没有独立测试。

当前工作区未证实包含完整 Agent 会话轨迹；模型身份的独立验证、完整 API/工具预算、调用数、token、总搜索墙钟时间和来源 commit 也待补。现有复评可以验证最终代码与训练面板分数，但不能替代这些过程审计材料。

复评命令：

```bash
cd experiments/01-capability/E-autonomous-agent-baseline/kimi-K3.1-Pro-high
python evaluate.py final/policy.py --label final-verification
```

### 3. Two-Stage versus Free Policy Generation

- Two-stage：[`static/src/evolve_v7/`](static/src/evolve_v7/)。
- Free whole-policy：[`static/src/evolve_free/engine.py`](static/src/evolve_free/engine.py)、[`scripts/run_free_policy.py`](scripts/run_free_policy.py)。一次调用生成完整策略，不使用 P/D artifact 通道。
- 原始轨迹统计：[`experiments/00-prove_stats/extract_evolve_stats.py`](experiments/00-prove_stats/extract_evolve_stats.py)。
- 候选筛选与评估：[`evaluate_candidates.py`](experiments/00-prove_stats/evaluate_candidates.py)、[`finalize_test_metrics.py`](experiments/00-prove_stats/finalize_test_metrics.py)。
- 派生结果：[`output/`](experiments/00-prove_stats/output/)、[`test_evaluation-filtered-20261105/summary.md`](experiments/00-prove_stats/test_evaluation-filtered-20261105/summary.md)、[`fixed_budget_discovery.csv`](experiments/00-prove_stats/test_evaluation-filtered-20261105/fixed_budget_discovery.csv) 和 [`candidate_test_costs.csv`](experiments/00-prove_stats/test_evaluation-filtered-20261105/candidate_test_costs.csv)。

200 次 generator API 调用时：

| Model | Two-stage best cost | Free best cost | Runs with hit (T/F) |
| --- | ---: | ---: | ---: |
| GPT-5.5 | 110497.0688 | 110581.0942 | 2/2 vs. 1/1 |
| GPT-6.1-sol | 110463.0044 | 110431.7982 | 1/1 vs. 1/1 |

一个 P+D block 约需 5 次调用，Free 每次尝试 1 次调用，因此不能直接比较单次命中率。不同模型标签的 prompt、配对方式和可用 run 数也不完全一致；该表不是严格单因素结构消融。批量原始 `results/02-design/R-two-stage-search/` 不发布，重算原始统计需要相应本地运行档案；上述小型派生表已随仓库保留。

### 4. Human and AI Experts at Shared Branch Points

- 共同种群评估与绘图：[`compare_human_branch_tree.py`](experiments/02-design/LLM_expert_loop/compare_human_branch_tree.py)、[`plot_human_branch_tree.py`](experiments/02-design/LLM_expert_loop/plot_human_branch_tree.py)。
- 无专家控制分支入口：[`run_evolution_controls.py`](experiments/02-design/LLM_expert_loop/run_evolution_controls.py)。
- 逐代结果与完整性：[`generation_best_cost.csv`](experiments/02-design/LLM_expert_loop/analysis/human_branch_tree_with_evolution/generation_best_cost.csv)、[`verification.json`](experiments/02-design/LLM_expert_loop/analysis/human_branch_tree_with_evolution/verification.json)、[`branches.json`](experiments/02-design/LLM_expert_loop/analysis/human_branch_tree_with_evolution/branches.json)。
- 原图：[`cost_branch_tree.pdf`](experiments/02-design/LLM_expert_loop/analysis/human_branch_tree_with_evolution/cost_branch_tree.pdf)。
- 干预编码：[`expert_study/results/codebook.md`](experiments/02-design/LLM_expert_loop/expert_study/results/codebook.md)、[`report.md`](experiments/02-design/LLM_expert_loop/expert_study/results/report.md)、[`overlap.csv`](experiments/02-design/LLM_expert_loop/expert_study/results/overlap.csv)；提取、判分和验证脚本为同目录的 `extract.py`、`score.py`、`verify.py`。

| Fork | Shared start | Human g019 | Independent Astra | Astra + human insight | Evolution |
| --- | ---: | ---: | ---: | ---: | ---: |
| g005 | 108282.71 | 108110.81 | 108110.24 (g018) | 108178.50 | 108280.14 (g015) |
| g011 | 108170.54 | 108110.81 | 108163.29 (g018) | 108118.90 | 108161.41 (g016) |
| g015 | 108100.64 | 108110.81 | 108100.64 | 108100.64 | 108100.64 |

评估覆盖 300 个不同 P/D 对，297 个完整、3 个失败，得到 98 个完整代点。Human 与独立 Astra 在 G005/G011 的成功方向集合在三档阈值下均不重合（Jaccard=0）；G015 双方均无合格方向。只有一条历史主干和每个分支一次实现，不能据此推断普遍的人机等价或因果效果。

共同分叉的候选原件、事件和调用数据见[运行归档](experiments/results/v7_679_paper/run_evidence/README.md)。重算需将相应运行恢复至分析指定的路径。完整逐代的现成绘图数据和训练计时已归档。

```bash
LOOP=experiments/02-design/LLM_expert_loop
python "$LOOP/compare_human_branch_tree.py" \
  --with-evolution-controls --max-generation 19 --workers 12 \
  --output "$LOOP/analysis/human_branch_tree_with_evolution"
python "$LOOP/plot_human_branch_tree.py" \
  --output "$LOOP/analysis/human_branch_tree_with_evolution"
```

### 5. Fixed-Policy Evaluation under Dynamic Demand

- 协议与运行说明：[`dynamic/README.md`](dynamic/README.md)。
- `mixed-demand-v2` 生成器：[`dynamic/src/scenarios/benchmark.py`](dynamic/src/scenarios/benchmark.py)。
- 未来不可见视图与需求估计：[`dynamic/src/scenarios/dynamic_instance.py`](dynamic/src/scenarios/dynamic_instance.py)。
- Frozen/Represolve、连续配对随机流和分层平均：[`dynamic/src/evolve_2sevolve/adaptation_runner.py`](dynamic/src/evolve_2sevolve/adaptation_runner.py)。
- 固定策略 00435：[`static/src/base_algorithm/our_method/`](static/src/base_algorithm/our_method/)。
- 批量入口：[`dynamic/scripts/run_baseline_panel.py`](dynamic/scripts/run_baseline_panel.py)。

四档为 small/few、small/many、large/few、large/many；幅度因子 1.5/3.0，主要事件数 6/18。Frozen 只在第 0 期 presolve；Represolve 每 500 期用当前库存、剩余 horizon 和最近 1000 期历史重算，`blend` 先验强度 50，presolve 限时 10 秒，COPT 单线程。策略代码不在线演化。

成本指数为 `100 × 当前策略成本 / 同轨迹同 order seed 的 Myopic-JS Frozen 成本`；先对 order seeds、再对 change trajectories、最后对 bases 等权平均。

| Regime | Cost Frozen | Cost Represolve | Virtual units Frozen | Virtual units Represolve |
| --- | ---: | ---: | ---: | ---: |
| Small/few | 92.38 | 92.61 | 5.08% | 5.73% |
| Small/many | 92.42 | 92.70 | 5.05% | 5.73% |
| Large/few | 91.45 | 91.68 | 6.36% | 7.41% |
| Large/many | 91.71 | 92.15 | 5.86% | 7.15% |

完整结果：

- Baseline：[`summary.md`](results/04-boundary/R-dynamic-transfer/baseline-panel-v2-20261119/summary.md)、[`plan.json`](results/04-boundary/R-dynamic-transfer/baseline-panel-v2-20261119/plan.json)、[`scenario_results.csv`](results/04-boundary/R-dynamic-transfer/baseline-panel-v2-20261119/scenario_results.csv)（22,000 条记录）。
- AlphaFulfill 00435：[`summary.md`](results/04-boundary/R-dynamic-transfer/our-method-435-v2-20261119/summary.md)、[`plan.json`](results/04-boundary/R-dynamic-transfer/our-method-435-v2-20261119/plan.json)、[`scenario_results.csv`](results/04-boundary/R-dynamic-transfer/our-method-435-v2-20261119/scenario_results.csv)（2,000 条记录）。

两组均为 200/200 场景任务完成。全部 11 个 baseline 及失败/N/A 单元保留在汇总中。静态底座此前已用于开发，因此新动态轨迹不等于未见底座上的独立终测。完整批跑不需要 LLM，但计算量较大：

```bash
python dynamic/scripts/run_baseline_panel.py --workers 32 \
  --out results/04-boundary/R-dynamic-transfer/baseline-panel-v2-20261119
python dynamic/scripts/run_baseline_panel.py --workers 8 \
  --our-method-against results/04-boundary/R-dynamic-transfer/baseline-panel-v2-20261119 \
  --out results/04-boundary/R-dynamic-transfer/our-method-435-v2-20261119
```

## Appendix A: GPT Search-Operation Diagnostics

统计定义和来源见 [`experiments/00-prove_stats/README.md`](experiments/00-prove_stats/README.md) 与 [`OUTPUT_SUMMARY.md`](experiments/00-prove_stats/OUTPUT_SUMMARY.md)。`p/r` 是相对各自参考父代的训练成本改进率；`q_A/q_W` 使用共同的 118520.20695 阈值，未测试块或候选按失败计。

| Metric | GPT-5.5 | GPT-6.1-sol |
| --- | ---: | ---: |
| P improvement `p` | 52/274 (18.98%) | 23/52 (44.23%) |
| D-only improvement `r` | 32/256 (12.50%) | 10/120 (8.33%) |
| P+D threshold hit `q_A` | 29/274 (10.58%) | 28/52 (53.85%) |
| Free threshold hit `q_W` | 30/738 (4.07%) | 36/827 (4.35%) |

这些是同轨迹内 pooling 的操作级比例，不是独立 Bernoulli 成功概率。GPT-5.5 合并完整和中断轨迹，GPT-6.1-sol 排除快照不完整的进行中 run；配置和样本量不同，不作显著模型排名。

本地保留原始 runs 时，可重新提取：

```bash
python experiments/00-prove_stats/extract_evolve_stats.py \
  --good-cost-threshold 118520.20695
python experiments/00-prove_stats/finalize_test_metrics.py \
  --evaluation-dir experiments/00-prove_stats/test_evaluation-filtered-20261105
```

## Appendix B: Within-Run Expert-Guidance Diagnostics

该诊断使用 guided DeepSeek-v4-pro 历史 run 的 g000–g019 记录，训练面板为 basic_20、seed 111。专家引导调用同时受到 active human tag 的父代优先级和 prompt 内容影响；普通调用没有当前轮 human/consistency 引导。P block 的 `q` 要求 4 个 D adapter 中最佳 random gap 严格大于 0.009。

| Metric | Expert guided | Ordinary | Difference (pp) |
| --- | ---: | ---: | ---: |
| P improvement `p` | 18/92 (19.57%) | 5/47 (10.64%) | +8.93 |
| D-only improvement `r` | 11/96 (11.46%) | 9/42 (21.43%) | −9.97 |
| P-block learnability `q` | 79/91 (86.81%) | 32/46 (69.57%) | +17.25 |
| Guided P calls / all direct P calls | 92/152 (60.53%) | — | — |
| Guided D calls / all direct D calls | 96/153 (62.75%) | — | — |

P 提取失败计入 `p`；10 个 D-only 结果从 `evolve.log` 恢复；未完成的 g020 排除。另有 4 个 g005 历史 P 块缺少现存个体文件，但其聚合成本、random gap 和 learnability 仍保留在 `presolve_history.json`。该结果不是专家/无专家独立运行对照，不能估计专家的因果增量。

**统计脚本与重算结果**

- 统计入口已补回并迁移到 [`experiments/00-prove_stats/expert_guidance_stats.py`](experiments/00-prove_stats/expert_guidance_stats.py)。
- 本次从本地原始 run 重新生成的结果：[`t4_expert_guidance/summary.md`](experiments/00-prove_stats/t4_expert_guidance/summary.md) 和 [`stats.json`](experiments/00-prove_stats/t4_expert_guidance/stats.json)。全部分子、分母、调用比例及档案恢复计数均与论文记录一致。
- 历史 run 的现存记录已整理到[证据包](experiments/results/v7_679_paper/run_evidence/deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify)。

```bash
python experiments/00-prove_stats/expert_guidance_stats.py RUN_DIR \
  --json experiments/00-prove_stats/t4_expert_guidance/stats.json
```

补充包未包含独立的原始统计 JSON 或日志；上述 JSON 是本次明确标注的重新生成结果。4 个 g005 历史 P 块个体文件和 10 个被覆盖的 D-only 原始结果文件仍未恢复，但不影响现有汇总重算。

## 结果状态与后续补证

| 实验 | 当前可用材料 | 状态 |
| --- | --- | --- |
| 静态运营主表 | E1 数据、00679、传统 baseline、原始逐 seed 结果、HDPO/PPO checkpoint 与配对结果 | 非学习面板可对账重跑；PPO 源码和 HDPO 训练依赖的旧 `ppo_fc` 仍缺，学习模型推理未验证 |
| Kimi Code | 独立工作区、逐步评估、最终策略与复评结果 | 可重跑训练面板；无独立测试，完整 Agent 过程审计仍缺 |
| Two-stage vs. Free | 两种引擎、统计脚本、候选级与预算级派生 CSV | 可重算已保留汇总；完整重跑需本地原始轨迹 |
| Human/Astra 分叉 | 逐代 CSV、代码、评审、调用账本、图和协议 | 可从公开数据重画图和核对候选来源 |
| 动态需求 | 固定策略、生成器、运行计划、逐条 CSV 和汇总 | 材料最完整，可按计划重跑 |
| T4 within-run | 统计脚本、重新生成的 Markdown/JSON 和历史运行证据 | 汇总已复算一致，少量历史个体原件仍缺 |

新增实验时请保留实际 `plan/manifest`、数据与 arrival/change seeds、代码哈希、失败记录和逐次结果；不要只保存最佳策略。原始 `runs/`、`sessions/`、checkpoint、`llm_raw/` 默认不进入 Git，公开汇总前必须检查凭据、私有 endpoint 和本机路径。

工程运行细节见 [`EXPERIMENT_GUIDE.md`](EXPERIMENT_GUIDE.md) 与 [`protocol/`](protocol/)。其中部分文件描述早期 Formal V1 计划；若与本文各实验的实际计划或结果清单不同，以具体实验的冻结配置和结果文件为准。
