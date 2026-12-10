# 初始化、离线验证和工作台体验检查

日期：2026-11-11。Python：`/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python`。

## 实际完成

- 创建新的实验目录、包装器、角色模板、pilot 参数、单次工作台初始化工具。
- `deepseek-astra-pilot-001` 只做初始化和 advance 预览：ready，generation 0，executed=false，底层 run 尚未创建。generator/checker 计划为 deepseek-v4-pro；既有 API 设置未更改。
- `offline-walkthrough-001` 实际调用原 V7 runner/仿真器，完成 generation 2 → 一轮两条示例反馈 → resume 至 generation 3。检查真实 checkpoint、一次 human_review、累计逻辑调用计数、标签进入下一代 prompt、最终 run 完整性。
- 演练中 generator/checker 为本地替身，learnability 判定也被替换；阻断 Python socket 网络。真实模型 API 调用为 0，没有调用 Astra；不能将合成反馈、相同成本或成功完成解释为算法有效。

## 测试

```bash
/DATA/disk0/xutianyi/conda_envs/fulfill/bin/python -m pytest -q \
  experiments/02-design/LLM_expert_loop/tests/test_expert_loop.py \
  tests/test_experiment_management.py
```

结果：**47 passed**。日志见 `validation_logs/expert_and_checkpoint_tests.txt`。

覆盖初始化/预览不启动、重名拒绝、全部种群和训练数据导出、只读材料、反馈字段与候选范围校验、篡改/隐藏文件/链接拒绝、blocked/no_action、工作台伪造回执无效、两条标签一次提交、重复提交幂等、提交事件后中断恢复、回执后状态更新中断恢复、余额错误等待、worker 丢失、完成节点重新协调、journal 尾部恢复、日志脱敏、超时终止，以及真实后台 worker + 离线 runner。

扩大运行 `tests/test_followup_experiments.py` 时有三个自由整策略臂测试失败。没有加载新包装器测试，单独运行原有这三个测试仍同样失败：

```bash
python -m pytest -q tests/test_followup_experiments.py \
  -k 'resets_module_state or uses_only_whole_program or reserves_a_slot'
```

- `test_free_policy_resets_module_state_and_preserves_dispatch_contract`
- `test_free_engine_uses_only_whole_program_operators`
- `test_free_policy_injects_active_review_tags_and_reserves_a_slot`

日志见 `validation_logs/existing_free_policy_failures.txt`。本次没有修改自由策略臂或现有 V7 源码，也不把这三个失败宣称为已解决。它们不阻止当前 V7 pilot 的初始化、离线演练与 checkpoint 测试通过。

## 从 Expert 工作目录检查体验

实际读取了离线工作台的 RUNBOOK、packet/index、全部三名存活候选指标、训练摘要和提交回执：

1. RUNBOOK 给出绑定本次 session 和 Python 的可执行命令，不需要手工拼装原 runner 参数。
2. status 区分 ready/awaiting_review/finished；审核前 advance 拒绝继续，不会跳过审核。
3. index 给出候选名单、代数、checkpoint 哈希；population.json 便于一次比较全种群，按 ID 找到源码/trace。
4. 训练样例同时提供原始 npz/meta 和可读摘要，避免只能看二进制文件。
5. feedback.json 自动填好 review_id、代数、checkpoint，默认 blocked；专家必须明确做出决定。
6. receipt 标明反馈哈希、新 checkpoint 哈希及 code_and_metrics_unchanged；重复提交返回同一回执。
7. 下一阶段只需再次 advance；底层 --resume 参数、累计代数和预算由包装器管理。

结论：初始化、材料查看、反馈提交、继续演化的机械流程已走通。**尚未验证真实 DeepSeek 长请求、服务额度、真实 Astra 对话遵循指南的情况、专家意见质量，以及独立账户/OS 沙箱隔离。** 后续真实运行前只需授权该 pilot，不应将本轮离线状态误作真实付费实验已经开始。
