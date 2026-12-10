# Dynamic Instance: `mini_region_fall_5x1000`

- Format: dynamic-instance-v3
- Horizon (total periods): 6000
- Number of demand changes: 5
- Change periods: [1000, 2000, 3000, 4000, 5000]
- change_type: region_total
- pattern: monotone_fixed
- seed_change: fixed
- cumulative: False
- segments: [{'index': 0, 'start': 0, 'end': 1000, 'kind': 'initial', 'description': 'baseline regime, arrival rate 0.60'}, {'index': 1, 'start': 1000, 'end': 2000, 'kind': 'mini_region_fall_5x1000', 'description': 'change 1/5 of region treatment'}, {'index': 2, 'start': 2000, 'end': 3000, 'kind': 'mini_region_fall_5x1000', 'description': 'change 2/5 of region treatment'}, {'index': 3, 'start': 3000, 'end': 4000, 'kind': 'mini_region_fall_5x1000', 'description': 'change 3/5 of region treatment'}, {'index': 4, 'start': 4000, 'end': 5000, 'kind': 'mini_region_fall_5x1000', 'description': 'change 4/5 of region treatment'}, {'index': 5, 'start': 5000, 'end': 6000, 'kind': 'mini_region_fall_5x1000', 'description': 'change 5/5 of region treatment'}]

## 分段 regime 表（gauntlet）

需求模型：`lam_t = initial.lam × city_scale[i] × mix_shift[i]`，
其中 `city_scale` 是全城等比缩放标量，`mix_shift[:, r]` 是 region r
内各订单类型的逐类型系数。每段段首系数重置回基线，段间边界是文档化的阶跃。
按 `[start, end)` 切片即可按段归因算法表现。

| 段 | 区间 | regime | 变化内容 |
|---|---|---|---|
| 0 | [0, 1000) | initial | baseline regime, arrival rate 0.60 |
| 1 | [1000, 2000) | mini_region_fall_5x1000 | change 1/5 of region treatment |
| 2 | [2000, 3000) | mini_region_fall_5x1000 | change 2/5 of region treatment |
| 3 | [3000, 4000) | mini_region_fall_5x1000 | change 3/5 of region treatment |
| 4 | [4000, 5000) | mini_region_fall_5x1000 | change 4/5 of region treatment |
| 5 | [5000, 6000) | mini_region_fall_5x1000 | change 5/5 of region treatment |

Files:
- `arrays.npz`: initial static instance arrays
- `meta.json`: static fields only (algorithm-readable)
- `dynamic_meta.json`: PRIVATE dynamic metadata (ground truth)
- `changes.json`: PRIVATE percentage coefficients per change point

Ground-truth demand at period `t`:
`lam_t = initial.lam * city_scale[i] * mix_shift[i]` where `i` is
the latest change point <= t. `changes.json` and `dynamic_meta.json`
are ground truth and must NOT be exposed to evolved algorithms.