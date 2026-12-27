# 2026-12-28 论文实验恢复包

与上级目录的原始运行证据一起使用。checkpoints.csv 索引 560 个现存 JSON 恢复点，均与运行事件中的 SHA-256 一致。前 552 个属于上级 export_plan.json 所列运行，末 8 个来自 astra-starts 的分叉起点和副本。历史 DeepSeek + Human 未产生原生 checkpoint，保留了 731 份候选评估、代码、训练日志和种群记录。Codex 按批次留存提交的脚本、评估与停止记录。

在仓库根目录使用 Python 3、Bash 和 zstd。省略 --output 只做校验。解压目标须为新目录。脚本合并上级证据包和本次增量，按索引校验所有文件。分卷自动拼接，缓存仅按字节保存，不执行反序列化。

```bash
d=experiments/results/v7_679_paper/run_evidence/restore_20261228
python "$d/restore.py" astra-deepseek-001 --output replay/astra-deepseek-001
python "$d/restore.py" human-astra-high-001-g005 --output replay/human-astra-high-001-g005
python "$d/restore.py" --help
```

- 每个具名运行的输出根目录含 individuals 和已有的 checkpoints、events.jsonl、缓存、调用及专家记录。恢复到原相对位置时参照上级 export_plan.json。专家工作区及控制记录位于 expert_session 和 expert_control。原配置中的服务器绝对路径及调用凭据需要在新环境配置。沿用旧证据包的脱敏范围，排除密钥、独立推理文件、供应商原始回包、进程锁和重复的运行镜像。
- astra-starts、figure-replays、codex-logs、baseline-replays 解压后采用仓库相对路径。它们补充原有目录中的分叉起点、绘图回放、Codex 评测日志、静态和动态评测记录。临时静态重测任务单列在 server-run。Codex 主表使用 codex-context-minimal-patience3-001 的 g19，g22 为停止位置。两个完整续跑的批次和个体在 experiments/01-capability/E-autonomous-agent-baseline 下。
- paper 保存 Overleaf 7165a62 两张正式 PNG、分叉绘图脚本和表图输入。三联图使用 experiments/02-design/LLM_expert_loop/plot_population_scale_triptych.py。PPO、HDPO 的训练、模型与配对回放见 ../../E1_main_table/learned_dispatch。Amil 原始复测和选参见 ../../dynamic_amil_20261228。
- verified_evidence.json 记录对原归档的独立校验。各包同名 .sha256 为新增文件清单。恢复工具不发起 API 调用。
