# Standard 实验执行指导（代码与结果口径）

> 当前实验按用户 2026-10-21 决定：basic_001–020 训练、eval seed 111、无验证集；Gemini/GPT/Grok 串行且请求并发上限 10/4/10。详见 [当前执行配置](protocol/FORMAL_V1.md)；后续实验顺序、自由策略、打标和 checkpoint 复跑见 [后续流程](protocol/FOLLOWUP_WORKFLOW.md)。

本文件区分 pilot 与正式运行。核心 20 代搜索、5/10/15 代专家节点、早停和终选口径已经冻结在 [Formal V1](protocol/FORMAL_V1.md)。先读 [README.md](README.md) 完成环境和 API 检查。所有命令从项目根目录执行；`E-*` 是实验计划，`R-*` 是其结果槽，`runs/pilot/` 只放诊断与探索，不进入论文表格。

## 0. 现在的可执行边界

| 层级与实验 | 已有入口 | 现在能做 | 正式结果前缺什么 |
| --- | --- | --- | --- |
| `E-backbone-portability` | `scripts/run_capability_nohuman.sh` | Gemini/GPT/Grok no-human 已排队 | 等待轨迹完成；basic_20、seed 111、无 validation |
| `E-operational-value` | `scripts/lock_training_selection.py`、baseline 对比器 | 最后三代并集训练侧终选；支持 V7/自由策略 | 先锁定策略，再事后评估 basic_081–100 |
| `E-autonomous-agent-baseline` | `scripts/prepare_harness_workspace.py` | 准备白名单任务/训练材料及隔离方案 | 实际 Harness、模型、预算、OS 沙箱与 runner 待定 |
| `E-two-stage-search` | `scripts/prepare_free_policy_plan.py`、`scripts/run_free_policy.py` | 自由整策略 no-human 对照代码已实现 | 后续再运行；本轮未启动 |
| `E-expert-outer-loop` | `scripts/export_review_packet.py`、`scripts/prepare_replay.py` | 指定代末审阅包、反馈/keep 配对分支 | 实际专家打标与各自 5/10/15 代反馈链 |
| `E-pivotal-branch-repair` | `scripts/prepare_replay.py`、`scripts/run_replay.py`、`scripts/compare_replays.py` | 反馈完整替换、断点复跑和配对轨迹导出 | 扰动内容与事件抽样规则待定 |
| `E-dynamic-transfer` | `scripts/run_dynamic.py` | 动态 baseline/部署 pilot | 固定静态策略、转移协议与独立动态测试面板 |

原则：论文主线先看运营价值，再看两阶段搜索与专家外循环是否改善获得有效策略的概率。动态是可选边界研究。单次示例算法是主表中的一个可解释策略实例，不是独立算法论文。各实验的结果槽已在 `results/` 创建；本包没有迁移历史实验结果。

## 1. 场景、随机数与封存

静态目录应长这样：`PANEL/<instance-name>/meta.json` 与 `arrays.npz`。V7 的 `--train-instances-dir`/`--val-instances-dir` 读取**直接子目录**；评估脚本的 `--suite LABEL=DIR` 也按直接子目录读取。当前训练用 basic_001–020、事后测试用 basic_081–100，二者不重叠；当前不设验证集。若以后新增验证面板，再要求它与其他 split 的实例种子不重叠。模拟到达种子固定为 111。`--eval-seeds` 是**模拟流 seed，不是搜索 seed**。当前 V7 验证只评估每代当前最优个体，不是全候选的 terminal-selector。[现有协议缺口](protocol/README.md)

仅用于调试时，可基于复制的 common-model 参考实例生成同一地理/模型设定、不同随机 seed 的面板：

```bash
python scripts/generate_static_panel.py \
  --reference static/data/paper_common_instances/canonical_10city_5fc_20item_n5_s41001 \
  --out-dir static/data/panels/pilot_train \
  --seeds 52001 52002 52003 --name-prefix pilot_train
python scripts/generate_static_panel.py \
  --reference static/data/paper_common_instances/canonical_10city_5fc_20item_n5_s41001 \
  --out-dir static/data/panels/pilot_validation \
  --seeds 53001 53002 --name-prefix pilot_validation
```

生成器从参考 `meta.json` 取城市、仓、需求/库存设定，并写出每个新实例及 `manifest.json`（参考文件和输出文件 SHA-256）。它要求**新空目录**，不会覆盖已有面板。上述 520xx/530xx 只是 pilot 建议，不是已批准的论文 seed；正式 seed、实例数、是否扩展城市/仓/商品维度须在看结果前冻结。现有 `paper_common_instances`、`paper_native_instances`、`test_instances` 都已有开发接触，不能改名充当封存终测集。

当前不采用 frozen_v1 新面板方案，直接使用上述 basic 训练/测试划分。下面的 panel 生成例子仅供其他 pilot 使用，不是本轮正式配置。**不要把测试目录传给搜索，也不要在测试上反复挑选个体。** 不同模型/消融臂共享同一训练面板与模拟 seed 111，逐实例保留结果。

## 2. 先跑服务器准入检查

```bash
python -m pytest -q
python scripts/check_bundle.py
python scripts/test_api.py --model gpt-5.5 --use-config
python scripts/test_api.py --model deepseek-v4-pro --use-config
python scripts/run_v7.py --smoke --n-instances 1 \
  --output-dir runs/pilot/server-baseline-001
```

新增 backbone 在正式搜索前还要执行容量检查：`scripts/test_backbone_capacity.py` 先查模型列表并做
单次 chat probe，再以 `max_tokens=40000`、`timeout=1200s` 回答复杂题，最后分别发出 5、10、20
个同步并发请求。完整命令与判定口径见 [Formal V1](protocol/FORMAL_V1.md)。

`fulfill` 环境已经安装 `coptpy 8.0.7`，小 LP 求解成功。服务器上必须**重新**检查 COPT 在正式场景尺寸下的许可证。若同名输出目录已有文件，换新名字；不要删旧结果。managed run 可从完整 checkpoint 恢复，并保留预算、缓存、种群、谱系及 Python/NumPy RNG 状态。

## 3. E-backbone-portability：静态 V7 自治搜索

### 3.1 可立刻执行的 pilot

先用完整 V7 提示词做每模型两次调用的启动检查；这不是正式搜索：

```bash
python scripts/run_v7.py --llm-smoke \
  --train-instances-dir static/data/panels/pilot_train \
  --val-instances-dir static/data/panels/pilot_validation \
  --model gpt-5.5 --stream --max-tokens 40000 \
  --llm-timeout-seconds 600 --llm-max-retries 5 \
  --output-dir runs/pilot/gpt55-001
python scripts/audit_run.py runs/pilot/gpt55-001 --require-generated-eval
python scripts/capture_provenance.py runs/pilot/gpt55-001 \
  --train-dir static/data/panels/pilot_train \
  --val-dir static/data/panels/pilot_validation

python scripts/run_v7.py --llm-smoke \
  --train-instances-dir static/data/panels/pilot_train \
  --val-instances-dir static/data/panels/pilot_validation \
  --model deepseek-v4-pro --stream --max-tokens 40000 \
  --llm-timeout-seconds 600 --llm-max-retries 5 \
  --output-dir runs/pilot/deepseek-001
python scripts/audit_run.py runs/pilot/deepseek-001 --require-generated-eval
python scripts/capture_provenance.py runs/pilot/deepseek-001 \
  --train-dir static/data/panels/pilot_train \
  --val-dir static/data/panels/pilot_validation
```

`--llm-smoke` 强制 `n_presolve_init=1`、dispatch 适配一次、`max_iters=0`、`max_api_calls≤2`、`eval_seeds=[101]`、checker 关闭；`--pop-size` 虽默认 6，但短跑不是容量 6 的真实进化。若候选被门槛淘汰，`audit_run.py` 仍会显示 `generated_evaluated_count=1` 与 `accepted_generated_count=0`，两者含义不可混用。

之后如需试跑一代完整分支，可用**明确标为 pilot** 的预算（会产生多次可能计费的长调用）：

```bash
python scripts/run_v7.py \
  --train-instances-dir static/data/panels/pilot_train \
  --val-instances-dir static/data/panels/pilot_validation \
  --model gpt-5.5 --disable-consistency-checker \
  --pop-size 6 --n-presolve-init 2 --dispatch-adapt-batch-size 2 \
  --presolve-offspring 2 --dispatch-offspring 2 \
  --max-iters 1 --max-api-calls 10 --eval-seeds 101 202 \
  --presolve-init-guidance guided --presolve-dispatch-context contract \
  --max-tokens 40000 --llm-timeout-seconds 600 --llm-max-retries 5 \
  --output-dir runs/pilot/gpt55-one-generation-001
python scripts/audit_run.py runs/pilot/gpt55-one-generation-001
```

把 `--model` 改为 `deepseek-v4-pro`、输出目录换新，即可测试第二模型。默认 GPT-5.5 推理强度为 `low`、DeepSeek 为 `high`；两者都默认流式。模型特定 payload/推理强度必须记录为实验条件，不能只写“换 backbone”。checker 若开启会另行调用 `--checker-model`，**不计** `--max-api-calls`；pilot 在上例关闭，正式比较时其开关与模型应对所有臂统一冻结。

### 3.2 Formal V1 no-human 批跑

当前 backbone 为 `gemini-3.1-pro-preview` → `gpt-5.5` → `grok-4`，每模型三条轨迹串行执行；请求并发上限依次为 10/4/10。共同参数为种群 6、最多 20 代、每代 2 个 presolve 与 2 个 dispatch mutation、新 presolve 配 2 个 dispatch adapter、generator 调用上限 200、固定 checker `deepseek-v4-pro`。训练 basic_001–020、eval seed 111、无 validation；第 15 代开始累计训练平均成本无有效改善次数，连续 3 代相对改善不足 0.1% 时早停。完整参数见 [Formal V1](protocol/FORMAL_V1.md)。

```bash
bash scripts/run_capability_nohuman.sh --dry-run \
  results/01-capability/R-backbone-portability/no-human-formal-v1
bash scripts/run_capability_nohuman.sh --smoke \
  runs/pilot/capability-backbones-smoke-001
bash scripts/run_capability_nohuman.sh \
  results/01-capability/R-backbone-portability/no-human-formal-v1
```

当前正式批跑直接使用现有 `basic_20`，无需生成面板或提供 validation。不同模型空响应、超时和重试保留在结果账本中，不删除失败 run。[详细计划](experiments/01-capability/E-backbone-portability/README.md)

## 4. E-operational-value：主表/运营指标

现成对比器可对**指定** V7 个体和 paper baseline 在同一套场景/到达 seed 上评估。`--run-dir` 和 `--out-dir` 必须显式给出；若选了 `--individual-ids` 却未给 run 目录会直接报错，避免误读旧本机路径。可在开发面板上做脚本校验：

```bash
python static/scripts/eval/compare_individuals_baselines.py \
  --run-dir runs/pilot/gpt55-one-generation-001 --individual-ids ID \
  --baselines myopic_js dpfc independent \
  --suite dev=static/data/panels/pilot_validation \
  --seeds 111 112 113 --processes 1 \
  --out-dir runs/pilot/compare-gpt55-001
```

默认终选池是“每个完成代的训练最优个体并集 + 最后一代完整种群”。`scripts/select_terminal.py` 会在显式提供的验证面板上重评此池并选最低验证成本；对没有内置验证集的历史 run，必须显式传 `--external-validation`。常规论文终测仍应先用训练侧锁定策略，再评估 basic_081–100；本次如明确把 basic_081–100 用作筛选面板，则结果必须标记为 test-as-validation，不能再称为独立终测。`scripts/stage_basic_test20.py` 只复制现有 basic_081–100，不能把 basic_set 根目录直接当作测试面板。完整命令见 [后续流程](protocol/FOLLOWUP_WORKFLOW.md)。

对比器输出 `seed_results.csv`、`instance_summary.csv`、`suite_summary.csv`、`aggregate_summary.csv`、`comparison.md`。报告均值之外还需保留运行时间、失败、拆单、虚拟仓等原始字段。`--processes 1` 减少计时噪声；程序会为每个实例求 DLP 指标，默认用 COPT，服务器须确认正式规模的 COPT 许可证。复制的 paper-native 场景可用 `static/scripts/eval/generate_paper_native_instances.py` 扩展 seed，但它是统一格式的重建，不是原论文随机流逐位复现。[详细计划](experiments/01-capability/E-operational-value/README.md)

## 5. 自治 agent baseline 与两项设计消融

### E-autonomous-agent-baseline（材料准备已实现，实际 runner 待接）

`prepare_harness_workspace.py` 准备中立任务、白名单源码和 basic_20 训练快照，不启动 agent。
实际 Harness、模型、预算及 OS 隔离方案见 [Harness baseline](protocol/HARNESS_BASELINE.md)。

### E-two-stage-search（自由策略对照代码已实现）

V7 两阶段臂保持原算法。新增独立 whole-Python-file engine，模型自由构造完整 Python 文件，输出沿用 dispatch
接口；保留相同 OR 方向提示，取消分阶段 mutation/适配、artifact 通道、learnability 门槛和 presolve 多样性配额。
保留问题信息、训练实例、种群与 generator 总预算；普通初始化 12 次、每代 8 次整程序候选。
这是 OR 设计整组消融，不作为单一因素因果结论。准备、dry-run 和以后执行见 [后续流程](protocol/FOLLOWUP_WORKFLOW.md)。

### E-expert-outer-loop（Formal V1）

在第 5、10、15 代检查点审阅 top 3 + 最多 2 个 checker 标记候选，盲化模型名，每轮限 30 分钟、至多 2 个结构化 tag；对照臂在相同 checkpoint 记录 `no_action`。两种决定都重置 post-intervention early-stop patience。用 `scripts/export_review_packet.py` 导出目标代的材料，用 `scripts/prepare_replay.py` 建立同源分支；正式差异仅是专家结构化 comment，不能额外改规则、手动改源码、增加 offspring 槽或合并 run。结果放 `results/02-design/R-expert-outer-loop/`。[详细计划](experiments/02-design/E-expert-outer-loop/README.md)

### E-pivotal-branch-repair（后续机制实验）

先固定干预前的 checkpoint，再从同一完整状态分出真实纠正、无反馈、注意力/配额匹配的中性反馈；候选节点可按 artifact 尺度、时间索引、fallback 成本等失败类型预注册。分支和事件记录工具已经具备，正式运行前仍需冻结 pivotal-event 抽样规则和中性意见内容。结果槽为 `results/03-mechanism/R-pivotal-branch-repair/`。[详细计划](experiments/03-mechanism/E-pivotal-branch-repair/README.md)

### 现有工程入口与剩余实验臂

| 入口 | 作用 | 当前状态 |
| --- | --- | --- |
| `prepare_free_policy_plan.py` / `run_free_policy.py` | 匹配预算的自由整程序 no-human 消融 | 代码就绪，未跑实验 |
| `export_review_packet.py` | 指定代的 top 3 + 最多 2 个 checker 标记候选 | 代码就绪，审阅包无后续代材料 |
| `prepare_replay.py` / `run_replay.py` | JSON 标签替换、同源分支与续跑 | 默认只准备/检查；显式 execute 才运行 |
| `compare_replays.py` | 按 generation 对齐轨迹、预算与对照差值 | 不调用模型或模拟器 |
| `lock_training_selection.py` | 最后三代并集，按训练均值锁定 | 无 validation；不读测试 |
| `select_terminal.py` | validation-only 终选 | 保留用于未来其他协议，不用于本轮 |
| `prepare_harness_workspace.py` | 中立任务、白名单源码、训练快照 | 只准备材料，实际 Harness/沙箱 runner 待定 |
| `stage_basic_test20.py` | 复制已有 basic_081–100 | 不生成新数据、不做评估 |

操作与结果目录见 [后续实验流程](protocol/FOLLOWUP_WORKFLOW.md)。人为修改规则、源代码或配额
不塞入“只替换专家 comment”的实验臂；源码工程版本迁移独立记录，并让配对分支共享同版。

## 6. E-dynamic-transfer：可选边界研究

新增的四档运行时 Benchmark 使用同一组 `basic_081–100`，每档默认 5 个变化 seed、
固定订单 seed=0，即每档 100 个动态实例。无需预先落盘动态数据，运行入口为
`python scripts/run_dynamic.py run_v7_dynamic --benchmark --algorithms base:myopic_js`。
仅验收生成可加 `--plan-only` 并省略算法参数。幅度/频率、两类 seed、复现约定和完整
命令见 [dynamic/README.md](dynamic/README.md)。四档协议保留底座原始需求和库存。

动态代码已能做独立部署 pilot，不能替代静态主表。现成场景与输出示例：

```bash
python scripts/run_dynamic.py generate_dynamic_instances \
  --base static/data/panels/pilot_train/pilot_train_s52001 \
  --preset region_rise --change-seed 62001 --n-changes 5 \
  --output-dir dynamic/data/instances --name pilot_region_rise
python scripts/run_dynamic.py run_v7_dynamic \
  --instances mini_rise_5x1000 --algorithms base:myopic_js \
  --modes frozen --seeds 0 --output-dir runs/pilot/dynamic-001
```

已有静态 V7 个体后，可加 `--algorithms v7dir:PATH_TO_INDIVIDUAL base:myopic_js`，比较 `--modes frozen,represolve`，固定 `--segment-len` 或 `--n-update-points`（二选一），以及 `--estimate-window`、`--estimator`、`--seeds`，输出 `report.json`。这些参数应先按业务问题冻结；`run_online_evolve` 是另一条在线再进化路径，不与 frozen/represolve 混报。正式结果放 `results/04-boundary/R-dynamic-transfer/`。[详细计划](experiments/04-boundary/E-dynamic-transfer/README.md)

## 7. 每次运行的组织和验收

正式 run 使用 `results/<level>/R-<experiment>/<arm>/<backbone>/<replicate>/` 的**唯一新目录**；每个目录只对应一组固定参数，不因失败覆盖。`--output-dir` 指向该目录。至少保留：

```text
run-dir/
  inputs.json                 # 训练/验证来源、实例名、模拟 seed、启动时代码哈希
  rules.md                    # 该 run 实际注入的规则
  summary.json               # 配置、存活种群、验证与搜索历史
  evolve.log
  llm_log.json
  llm_raw/                    # 每次 prompt、回复和出错诊断
  individuals/               # 包括被淘汰的候选代码与评估
  presolve_history.json
  audit.json                  # scripts/audit_run.py 生成
  provenance.json             # scripts/capture_provenance.py 生成
  consistency/               # 如启用 checker；另保留根目录 human_tags.json 等标签文件
```

每个 run 结束执行：

```bash
python scripts/audit_run.py RUN_DIR --out RUN_DIR/audit.json
python scripts/capture_provenance.py RUN_DIR \
  --train-dir TRAIN_DIR --val-dir VALIDATION_DIR
```

若未生成可评估候选，可用 `--require-generated-eval` 返回非零；若研究问题要求被接受的新策略，再用 `--require-accepted`。两者不是同一个成功标准。`provenance.json` 存代码/规则/数据哈希及包版本，不含 key；若 run 用内存生成场景，该脚本会拒绝冒用事后提供的训练目录。建议将完整 run 原样备份，聚合脚本只从这些只读原始目录抽取；另建 `R-*/aggregate/` 存汇总、统计代码和论文表，不覆盖原始结果。记录每个 arm 的失败/超时与全部 API 花费，不能只报告成功 run。

论文主表至少分开报：终测成本/相对 baseline、运营诊断（拆单、虚拟仓、箱数）、离线 presolve 时间与在线每单 dispatch 时间、策略是否使用 presolve artifact；框架效率另报每次 run 的通过率/最佳 validation 值/计算与人工成本。正式统计单位及置信区间方法须在封存前确定，不以本文件 pilot 的单个数字替代。
