# HDPO (L38) 复现运行记录

场景迁移:Alvo et al. (arXiv:2306.11246) 的 HDPO → Jasin-Sinha multi-item fulfillment。
实现:`static/src/base_algorithm/hdpo_fc/`(GNN 二部图策略 + 可微模拟器 + 箱费光滑门控 1-exp(-u/τ) + 全轨迹/TBPTT BPTT)。
评测口径:与 ppo_fc 完全对齐(测试集实例 92002–92011 × arrival seeds 147/505/973/1681/2857,regret vs DLP;val 选 checkpoint 用 92012–92014 × 147/505/973,与测试集不重叠)。
参考线(10×5):myopic 1.0978 ± 0.021,DPFC 1.0804 ± 0.017,PPO 最好(G12)1.1054 ± 0.016。

## 关键教训(按时间序)

1. **H1**(全轨迹 BPTT,10M 期,113 个梯度步):val 1.1145,10×5 = 1.1223(0/10 赢 myopic)。
   诊断:梯度步数差论文(~8 万步)700 倍,严重欠训练。分解实验证明解码/门控无罪
   (软目标 1.1077 vs 硬记账 1.1115 vs 整数解码 1.1060,92002/seed147)。
2. **H2**(TBPTT 500 + 按段更新):u70 起参数 NaN、val 钉死 1.9452。
   修复:数值保护 + NaN 哨兵(跳步不写参数),修复后 grad_norm 峰值 23483→973。
3. **H3**(修复版,batch 4,lr 3e-4,window 500,按段更新,10M 期,5000 梯度步,τ 0.5→0.05):
   val best 1.0776 @ 8.8M 期。**10×5 测试集 = 1.0876 ± 0.014,赢 myopic 7/10、赢 DPFC 3/10**。
   首个打赢 myopic 的学习类 baseline。dispatch 0.48 ms/单。
   checkpoint: `run_h3/checkpoint_best.pt`;测试详情 `run_h3/eval_10x5.json`。
4. **H4**(batch 8,20M 期,5000 梯度步,τ 0.5→0.12,lr 3e-4→1e-4,5-instance validation):
   无 NaN，但 validation 最好仅 1.1031 @ 3.2M 期，末期 1.1063；未复现 H3 的 1.0776。
   正式 10×5 测试：best `1.1181 ± 0.0223`，final `1.1118 ± 0.0200`，均劣于 Myopic `1.0978`，也劣于 H3 `1.0876`。
   结论：增加 batch、延长预算、降低 tau 下限和线性降学习率没有带来改进；末期梯度范数仍出现 6600/3416 的尖峰，主要问题不是 NaN，而是长期优化不稳定/有效梯度不足。
   checkpoint: `run_h4/checkpoint_best.pt`、`run_h4/checkpoint.pt`;测试详情 `run_h4/eval_10x5_best.json`、`run_h4/eval_10x5_final.json`。

## 论文复现要点回执
- HDPO = 可微仿真器 + 预采样订单轨迹 replay + 整轨迹反传 + Adam;无 critic、无 entropy 正则。
- 我们场景的不可微点只有箱费指示函数,用光滑门控近似(τ 0.5→0.05 先平后陡)有效。
- 全轨迹 BPTT 在 T=10000 下内存可行(12.5GB @ batch 8),但梯度步数不足;TBPTT window=500
  按段更新把梯度步提升 ~44 倍(113→5000),是性能突破的关键改动。
- 与论文差异:我们 horizon 长 200 倍、无补货(非稳态)、动作离散(测试时 argmax 解码,无损)。
