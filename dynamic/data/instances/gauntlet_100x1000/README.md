# Dynamic Instance: `gauntlet_100x1000`

- Format: dynamic-instance-v2
- Horizon (total periods): 100000
- Number of demand changes: 100
- Change periods: [1, 1423, 2404, 3029, 4006, 5125, 6009, 7671, 8526, 9647, 10000, 11258, 12616, 13765, 14384, 15461, 16998, 17805, 18981, 19380, 20000, 21686, 22951, 23651, 24841, 25689, 26705, 27389, 28876, 29135, 30000, 31579, 32722, 33846, 34526, 35376, 36311, 37423, 38486, 39719, 40000, 41890, 42073, 43935, 44532, 45358, 46673, 47572, 48255, 49322, 50000, 51720, 52595, 53505, 54338, 55761, 56392, 57329, 58891, 59264, 60000, 61228, 62715, 63624, 64049, 65085, 66378, 67833, 68401, 69787, 70000, 71317, 72240, 73792, 74877, 75080, 76059, 77672, 78337, 79574, 80000, 81151, 82861, 83451, 84895, 85797, 86706, 87231, 88768, 89052, 90000, 91571, 92405, 93997, 94199, 95947, 96091, 97624, 98581, 99899]
- seed_change: 0
- change_type: gauntlet_v2
- pattern: mixed_cumulative
- region_main: 2
- region_up: 1
- region_down: 4
- source_types: [19, 4, 10, 11, 25, 2, 24, 6, 16, 23, 3, 21, 8]
- target_types: [0, 20, 12, 18, 13, 7, 5, 17, 14, 22, 9, 1, 15]
- cumulative: True
- segments: [{'index': 0, 'kind': 'static', 'start': 0, 'end': 10000, 'description': '基线保持：所有系数恒为 1（总量恒 0.90）'}, {'index': 1, 'kind': 'city_rise', 'start': 10000, 'end': 20000, 'description': 'city_scale = 1.00+0.08p：全城等比放大至上限（总量 0.90→0.97）'}, {'index': 2, 'kind': 'city_fall', 'start': 20000, 'end': 30000, 'description': 'city_scale = 1.08−0.38p：从高位跌穿基线至 0.70 并保持到终点（总量 0.97→0.63）'}, {'index': 3, 'kind': 'region_rise', 'start': 30000, 'end': 40000, 'description': 'city 保持 0.70；mix_shift[:,2] = 1.0+1.5p：region2（份额~10.5%）线性走强至 ×2.5'}, {'index': 4, 'kind': 'region_fall', 'start': 40000, 'end': 50000, 'description': 'city 0.70；mix_shift[:,2] = 2.5−2.0p：region2 从高位跌至 ×0.5'}, {'index': 5, 'kind': 'region_step_up', 'start': 50000, 'end': 60000, 'description': 'city 0.70；t=55000 region2 阶跃 ×0.5→×2.5'}, {'index': 6, 'kind': 'region_step_down', 'start': 60000, 'end': 70000, 'description': 'city 0.70；t=65000 region2 阶跃 ×2.5→×0.5'}, {'index': 7, 'kind': 'region_sine', 'start': 70000, 'end': 80000, 'description': 'city 0.70；region2 ×(1+1.0·sin(2πp))：0~2× 完整振荡一周'}, {'index': 8, 'kind': 'mix_shift', 'start': 80000, 'end': 90000, 'description': 'city 0.70；region2 订单类型比例迁移（α→0.9），region2 总量守恒'}, {'index': 9, 'kind': 'combined', 'start': 90000, 'end': 100000, 'description': 'city 0.70；region1 ×(1+1.0p)→×2.0 / region4 ×1/(1+2p)→×0.33 / region2 比例迁移，三管齐下'}]
- seed_order: 0

## 分段 regime 表（gauntlet）

需求模型：`lam_t = initial.lam × city_scale[i] × mix_shift[i]`，
其中 `city_scale` 是全城等比缩放标量，`mix_shift[:, r]` 是 region r
内各订单类型的逐类型系数。系数在段间连续传递（累积式设计）：每段从上段的结束状态继续演化，不重置回基线。
按 `[start, end)` 切片即可按段归因算法表现。

| 段 | 区间 | regime | 变化内容 |
|---|---|---|---|
| 0 | [0, 10000) | static | 基线保持：所有系数恒为 1（总量恒 0.90） |
| 1 | [10000, 20000) | city_rise | city_scale = 1.00+0.08p：全城等比放大至上限（总量 0.90→0.97） |
| 2 | [20000, 30000) | city_fall | city_scale = 1.08−0.38p：从高位跌穿基线至 0.70 并保持到终点（总量 0.97→0.63） |
| 3 | [30000, 40000) | region_rise | city 保持 0.70；mix_shift[:,2] = 1.0+1.5p：region2（份额~10.5%）线性走强至 ×2.5 |
| 4 | [40000, 50000) | region_fall | city 0.70；mix_shift[:,2] = 2.5−2.0p：region2 从高位跌至 ×0.5 |
| 5 | [50000, 60000) | region_step_up | city 0.70；t=55000 region2 阶跃 ×0.5→×2.5 |
| 6 | [60000, 70000) | region_step_down | city 0.70；t=65000 region2 阶跃 ×2.5→×0.5 |
| 7 | [70000, 80000) | region_sine | city 0.70；region2 ×(1+1.0·sin(2πp))：0~2× 完整振荡一周 |
| 8 | [80000, 90000) | mix_shift | city 0.70；region2 订单类型比例迁移（α→0.9），region2 总量守恒 |
| 9 | [90000, 100000) | combined | city 0.70；region1 ×(1+1.0p)→×2.0 / region4 ×1/(1+2p)→×0.33 / region2 比例迁移，三管齐下 |

Files:
- `arrays.npz`: initial static instance arrays
- `meta.json`: static fields + dynamic metadata
- `changes.json`: percentage coefficients per change point

Ground-truth demand at period `t`:
`lam_t = initial.lam * city_scale[i] * mix_shift[i]` where `i` is
the latest change point <= t. `changes.json` is ground truth and
must NOT be exposed to evolved algorithms.