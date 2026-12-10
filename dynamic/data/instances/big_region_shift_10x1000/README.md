# Dynamic Instance: `big_region_shift_10x1000`

- Format: dynamic-instance-v3
- Horizon (total periods): 11000
- Number of demand changes: 10
- Change periods: [1223, 2063, 3092, 4199, 5039, 6138, 7167, 7862, 8777, 9900]
- change_type: region_mix
- pattern: monotone_fixed
- seed_change: fixed
- cumulative: False
- segments: [{'index': 0, 'start': 0, 'end': 1223, 'kind': 'initial', 'description': 'baseline regime, arrival rate 0.60'}, {'index': 1, 'start': 1223, 'end': 2063, 'kind': 'big_region_shift_10x1000', 'description': 'change 1/10 of region_shift treatment'}, {'index': 2, 'start': 2063, 'end': 3092, 'kind': 'big_region_shift_10x1000', 'description': 'change 2/10 of region_shift treatment'}, {'index': 3, 'start': 3092, 'end': 4199, 'kind': 'big_region_shift_10x1000', 'description': 'change 3/10 of region_shift treatment'}, {'index': 4, 'start': 4199, 'end': 5039, 'kind': 'big_region_shift_10x1000', 'description': 'change 4/10 of region_shift treatment'}, {'index': 5, 'start': 5039, 'end': 6138, 'kind': 'big_region_shift_10x1000', 'description': 'change 5/10 of region_shift treatment'}, {'index': 6, 'start': 6138, 'end': 7167, 'kind': 'big_region_shift_10x1000', 'description': 'change 6/10 of region_shift treatment'}, {'index': 7, 'start': 7167, 'end': 7862, 'kind': 'big_region_shift_10x1000', 'description': 'change 7/10 of region_shift treatment'}, {'index': 8, 'start': 7862, 'end': 8777, 'kind': 'big_region_shift_10x1000', 'description': 'change 8/10 of region_shift treatment'}, {'index': 9, 'start': 8777, 'end': 9900, 'kind': 'big_region_shift_10x1000', 'description': 'change 9/10 of region_shift treatment'}, {'index': 10, 'start': 9900, 'end': 11000, 'kind': 'big_region_shift_10x1000', 'description': 'change 10/10 of region_shift treatment'}]

## 分段 regime 表（gauntlet）

需求模型：`lam_t = initial.lam × city_scale[i] × mix_shift[i]`，
其中 `city_scale` 是全城等比缩放标量，`mix_shift[:, r]` 是 region r
内各订单类型的逐类型系数。每段段首系数重置回基线，段间边界是文档化的阶跃。
按 `[start, end)` 切片即可按段归因算法表现。

| 段 | 区间 | regime | 变化内容 |
|---|---|---|---|
| 0 | [0, 1223) | initial | baseline regime, arrival rate 0.60 |
| 1 | [1223, 2063) | big_region_shift_10x1000 | change 1/10 of region_shift treatment |
| 2 | [2063, 3092) | big_region_shift_10x1000 | change 2/10 of region_shift treatment |
| 3 | [3092, 4199) | big_region_shift_10x1000 | change 3/10 of region_shift treatment |
| 4 | [4199, 5039) | big_region_shift_10x1000 | change 4/10 of region_shift treatment |
| 5 | [5039, 6138) | big_region_shift_10x1000 | change 5/10 of region_shift treatment |
| 6 | [6138, 7167) | big_region_shift_10x1000 | change 6/10 of region_shift treatment |
| 7 | [7167, 7862) | big_region_shift_10x1000 | change 7/10 of region_shift treatment |
| 8 | [7862, 8777) | big_region_shift_10x1000 | change 8/10 of region_shift treatment |
| 9 | [8777, 9900) | big_region_shift_10x1000 | change 9/10 of region_shift treatment |
| 10 | [9900, 11000) | big_region_shift_10x1000 | change 10/10 of region_shift treatment |

Files:
- `arrays.npz`: initial static instance arrays
- `meta.json`: static fields only (algorithm-readable)
- `dynamic_meta.json`: PRIVATE dynamic metadata (ground truth)
- `changes.json`: PRIVATE percentage coefficients per change point

Ground-truth demand at period `t`:
`lam_t = initial.lam * city_scale[i] * mix_shift[i]` where `i` is
the latest change point <= t. `changes.json` and `dynamic_meta.json`
are ground truth and must NOT be exposed to evolved algorithms.