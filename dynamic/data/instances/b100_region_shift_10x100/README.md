# Dynamic Instance: `b100_region_shift_10x100`

- Format: dynamic-instance-v3
- Horizon (total periods): 1100
- Number of demand changes: 10
- Change periods: [123, 206, 309, 420, 504, 614, 717, 786, 877, 990]
- change_type: region_mix
- pattern: monotone_fixed
- seed_change: fixed
- cumulative: False
- segments: [{'index': 0, 'start': 0, 'end': 123, 'kind': 'initial', 'description': 'baseline regime, arrival rate 0.60'}, {'index': 1, 'start': 123, 'end': 206, 'kind': 'b100_region_shift_10x100', 'description': 'change 1/10 of region_shift treatment'}, {'index': 2, 'start': 206, 'end': 309, 'kind': 'b100_region_shift_10x100', 'description': 'change 2/10 of region_shift treatment'}, {'index': 3, 'start': 309, 'end': 420, 'kind': 'b100_region_shift_10x100', 'description': 'change 3/10 of region_shift treatment'}, {'index': 4, 'start': 420, 'end': 504, 'kind': 'b100_region_shift_10x100', 'description': 'change 4/10 of region_shift treatment'}, {'index': 5, 'start': 504, 'end': 614, 'kind': 'b100_region_shift_10x100', 'description': 'change 5/10 of region_shift treatment'}, {'index': 6, 'start': 614, 'end': 717, 'kind': 'b100_region_shift_10x100', 'description': 'change 6/10 of region_shift treatment'}, {'index': 7, 'start': 717, 'end': 786, 'kind': 'b100_region_shift_10x100', 'description': 'change 7/10 of region_shift treatment'}, {'index': 8, 'start': 786, 'end': 877, 'kind': 'b100_region_shift_10x100', 'description': 'change 8/10 of region_shift treatment'}, {'index': 9, 'start': 877, 'end': 990, 'kind': 'b100_region_shift_10x100', 'description': 'change 9/10 of region_shift treatment'}, {'index': 10, 'start': 990, 'end': 1100, 'kind': 'b100_region_shift_10x100', 'description': 'change 10/10 of region_shift treatment'}]

## 分段 regime 表（gauntlet）

需求模型：`lam_t = initial.lam × city_scale[i] × mix_shift[i]`，
其中 `city_scale` 是全城等比缩放标量，`mix_shift[:, r]` 是 region r
内各订单类型的逐类型系数。每段段首系数重置回基线，段间边界是文档化的阶跃。
按 `[start, end)` 切片即可按段归因算法表现。

| 段 | 区间 | regime | 变化内容 |
|---|---|---|---|
| 0 | [0, 123) | initial | baseline regime, arrival rate 0.60 |
| 1 | [123, 206) | b100_region_shift_10x100 | change 1/10 of region_shift treatment |
| 2 | [206, 309) | b100_region_shift_10x100 | change 2/10 of region_shift treatment |
| 3 | [309, 420) | b100_region_shift_10x100 | change 3/10 of region_shift treatment |
| 4 | [420, 504) | b100_region_shift_10x100 | change 4/10 of region_shift treatment |
| 5 | [504, 614) | b100_region_shift_10x100 | change 5/10 of region_shift treatment |
| 6 | [614, 717) | b100_region_shift_10x100 | change 6/10 of region_shift treatment |
| 7 | [717, 786) | b100_region_shift_10x100 | change 7/10 of region_shift treatment |
| 8 | [786, 877) | b100_region_shift_10x100 | change 8/10 of region_shift treatment |
| 9 | [877, 990) | b100_region_shift_10x100 | change 9/10 of region_shift treatment |
| 10 | [990, 1100) | b100_region_shift_10x100 | change 10/10 of region_shift treatment |

Files:
- `arrays.npz`: initial static instance arrays
- `meta.json`: static fields only (algorithm-readable)
- `dynamic_meta.json`: PRIVATE dynamic metadata (ground truth)
- `changes.json`: PRIVATE percentage coefficients per change point

Ground-truth demand at period `t`:
`lam_t = initial.lam * city_scale[i] * mix_shift[i]` where `i` is
the latest change point <= t. `changes.json` and `dynamic_meta.json`
are ground truth and must NOT be exposed to evolved algorithms.