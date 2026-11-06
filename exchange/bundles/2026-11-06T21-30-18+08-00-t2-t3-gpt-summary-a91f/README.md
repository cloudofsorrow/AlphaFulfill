# GPT-5.5 / GPT-6.1-sol T2–T3 汇总

## 目标与范围

将已整理的 T2、T3 指标汇总放入 AlphaFulfill 交换区，便于从其他计算环境获取。此 bundle 仅包含一份 Markdown 汇总表，不包含原始运行记录、测试成本明细、训练数据、评估代码或 checkpoint。

## 来源与导出

- 来源文件：`projects/AlphaFulfill/experiments/00-prove_stats/OUTPUT_SUMMARY.md`
- 导出时间：2026-11-06 21:30:18 +08:00
- 来源仓库：`projects/AlphaFulfill`
- 来源 commit：无；该仓库当前尚无 commit，且文件未提交。
- bundle 类型：派生汇总快照。

## 文件用途

- `files/OUTPUT_SUMMARY.md`：GPT-5.5 与 GPT-6.1-sol 的 T2/T3 指标表，包含操作改进率、搜索块成功率、个体/逐代保留指标，以及固定 API 预算发现结果。

表内测试阈值、筛选、样本量与不确定性说明见文件正文。需要重算或审计时，应回到源项目的 `experiments/00-prove_stats/`，本 bundle 不足以单独复现全部计算。
