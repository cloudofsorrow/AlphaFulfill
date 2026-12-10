# Dynamic Instance: `plus_cpl_fall_combo_20x100`

- Format: dynamic-instance-v3
- Horizon (total periods): 2100
- Number of demand changes: 20
- Change periods: [123, 206, 309, 420, 504, 614, 717, 786, 877, 990, 1089, 1219, 1321, 1375, 1500, 1616, 1681, 1815, 1881, 1998]
- change_type: combined
- pattern: monotone_fixed
- seed_change: fixed
- cumulative: False
- segments: [{'index': 0, 'start': 0, 'end': 123, 'kind': 'initial', 'description': 'baseline regime, arrival rate 0.60'}, {'index': 1, 'start': 123, 'end': 206, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 1/20 of cpl_combo treatment'}, {'index': 2, 'start': 206, 'end': 309, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 2/20 of cpl_combo treatment'}, {'index': 3, 'start': 309, 'end': 420, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 3/20 of cpl_combo treatment'}, {'index': 4, 'start': 420, 'end': 504, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 4/20 of cpl_combo treatment'}, {'index': 5, 'start': 504, 'end': 614, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 5/20 of cpl_combo treatment'}, {'index': 6, 'start': 614, 'end': 717, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 6/20 of cpl_combo treatment'}, {'index': 7, 'start': 717, 'end': 786, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 7/20 of cpl_combo treatment'}, {'index': 8, 'start': 786, 'end': 877, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 8/20 of cpl_combo treatment'}, {'index': 9, 'start': 877, 'end': 990, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 9/20 of cpl_combo treatment'}, {'index': 10, 'start': 990, 'end': 1089, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 10/20 of cpl_combo treatment'}, {'index': 11, 'start': 1089, 'end': 1219, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 11/20 of cpl_combo treatment'}, {'index': 12, 'start': 1219, 'end': 1321, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 12/20 of cpl_combo treatment'}, {'index': 13, 'start': 1321, 'end': 1375, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 13/20 of cpl_combo treatment'}, {'index': 14, 'start': 1375, 'end': 1500, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 14/20 of cpl_combo treatment'}, {'index': 15, 'start': 1500, 'end': 1616, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 15/20 of cpl_combo treatment'}, {'index': 16, 'start': 1616, 'end': 1681, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 16/20 of cpl_combo treatment'}, {'index': 17, 'start': 1681, 'end': 1815, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 17/20 of cpl_combo treatment'}, {'index': 18, 'start': 1815, 'end': 1881, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 18/20 of cpl_combo treatment'}, {'index': 19, 'start': 1881, 'end': 1998, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 19/20 of cpl_combo treatment'}, {'index': 20, 'start': 1998, 'end': 2100, 'kind': 'plus_cpl_fall_combo_20x100', 'description': 'change 20/20 of cpl_combo treatment'}]

## 分段 regime 表（gauntlet）

需求模型：`lam_t = initial.lam × city_scale[i] × mix_shift[i]`，
其中 `city_scale` 是全城等比缩放标量，`mix_shift[:, r]` 是 region r
内各订单类型的逐类型系数。每段段首系数重置回基线，段间边界是文档化的阶跃。
按 `[start, end)` 切片即可按段归因算法表现。

| 段 | 区间 | regime | 变化内容 |
|---|---|---|---|
| 0 | [0, 123) | initial | baseline regime, arrival rate 0.60 |
| 1 | [123, 206) | plus_cpl_fall_combo_20x100 | change 1/20 of cpl_combo treatment |
| 2 | [206, 309) | plus_cpl_fall_combo_20x100 | change 2/20 of cpl_combo treatment |
| 3 | [309, 420) | plus_cpl_fall_combo_20x100 | change 3/20 of cpl_combo treatment |
| 4 | [420, 504) | plus_cpl_fall_combo_20x100 | change 4/20 of cpl_combo treatment |
| 5 | [504, 614) | plus_cpl_fall_combo_20x100 | change 5/20 of cpl_combo treatment |
| 6 | [614, 717) | plus_cpl_fall_combo_20x100 | change 6/20 of cpl_combo treatment |
| 7 | [717, 786) | plus_cpl_fall_combo_20x100 | change 7/20 of cpl_combo treatment |
| 8 | [786, 877) | plus_cpl_fall_combo_20x100 | change 8/20 of cpl_combo treatment |
| 9 | [877, 990) | plus_cpl_fall_combo_20x100 | change 9/20 of cpl_combo treatment |
| 10 | [990, 1089) | plus_cpl_fall_combo_20x100 | change 10/20 of cpl_combo treatment |
| 11 | [1089, 1219) | plus_cpl_fall_combo_20x100 | change 11/20 of cpl_combo treatment |
| 12 | [1219, 1321) | plus_cpl_fall_combo_20x100 | change 12/20 of cpl_combo treatment |
| 13 | [1321, 1375) | plus_cpl_fall_combo_20x100 | change 13/20 of cpl_combo treatment |
| 14 | [1375, 1500) | plus_cpl_fall_combo_20x100 | change 14/20 of cpl_combo treatment |
| 15 | [1500, 1616) | plus_cpl_fall_combo_20x100 | change 15/20 of cpl_combo treatment |
| 16 | [1616, 1681) | plus_cpl_fall_combo_20x100 | change 16/20 of cpl_combo treatment |
| 17 | [1681, 1815) | plus_cpl_fall_combo_20x100 | change 17/20 of cpl_combo treatment |
| 18 | [1815, 1881) | plus_cpl_fall_combo_20x100 | change 18/20 of cpl_combo treatment |
| 19 | [1881, 1998) | plus_cpl_fall_combo_20x100 | change 19/20 of cpl_combo treatment |
| 20 | [1998, 2100) | plus_cpl_fall_combo_20x100 | change 20/20 of cpl_combo treatment |

Files:
- `arrays.npz`: initial static instance arrays
- `meta.json`: static fields only (algorithm-readable)
- `dynamic_meta.json`: PRIVATE dynamic metadata (ground truth)
- `changes.json`: PRIVATE percentage coefficients per change point

Ground-truth demand at period `t`:
`lam_t = initial.lam * city_scale[i] * mix_shift[i]` where `i` is
the latest change point <= t. `changes.json` and `dynamic_meta.json`
are ground truth and must NOT be exposed to evolved algorithms.