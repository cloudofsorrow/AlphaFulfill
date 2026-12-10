# Dynamic Instance: `city_collapse_40`

- Format: dynamic-instance-v2
- Horizon (total periods): 10000
- Number of demand changes: 40
- Change periods: [213, 414, 628, 818, 1077, 1261, 1519, 1755, 2044, 2454, 2664, 2979, 3140, 3402, 3743, 3944, 4159, 4386, 4640, 4984, 5094, 5454, 5669, 5751, 6099, 6465, 6645, 6759, 7192, 7433, 7712, 7803, 8023, 8466, 8521, 8886, 9021, 9325, 9621, 9856]
- seed_change: 0
- change_type: hetero
- amplitude: 1.0
- region_weight: 0.2
- order_mix_weight: 0.0
- city_fall_weight: 0.8
- top_share: 0.8
- p_up: 0.5
- coef_bounds: [0.25, 4.0]
- city_floor: 0.3
- min_gap: 50
- top_regions: [0, 1, 2, 3, 4, 5, 6]
- change_log: [{'period': 213, 'kind': 'city_fall', 'magnitude': 0.6349}, {'period': 414, 'kind': 'region_total', 'region': 0, 'direction': 'down', 'magnitude': 0.9066}, {'period': 628, 'kind': 'city_fall', 'magnitude': 0.8647}, {'period': 818, 'kind': 'region_total', 'region': 4, 'direction': 'down', 'magnitude': 0.5014}, {'period': 1077, 'kind': 'region_total', 'region': 3, 'direction': 'down', 'magnitude': 0.5878}, {'period': 1261, 'kind': 'region_total', 'region': 1, 'direction': 'up', 'magnitude': 0.5142}, {'period': 1519, 'kind': 'region_total', 'region': 2, 'direction': 'down', 'magnitude': 0.6918}, {'period': 1755, 'kind': 'region_total', 'region': 2, 'direction': 'up', 'magnitude': 0.8442}, {'period': 2044, 'kind': 'region_total', 'region': 1, 'direction': 'up', 'magnitude': 0.6551}, {'period': 2454, 'kind': 'region_total', 'region': 0, 'direction': 'up', 'magnitude': 0.7858}, {'period': 2664, 'kind': 'region_total', 'region': 1, 'direction': 'up', 'magnitude': 0.9451}, {'period': 2979, 'kind': 'region_total', 'region': 4, 'direction': 'up', 'magnitude': 0.8935}, {'period': 3140, 'kind': 'region_total', 'region': 0, 'direction': 'up', 'magnitude': 0.5751}, {'period': 3402, 'kind': 'region_total', 'region': 0, 'direction': 'up', 'magnitude': 0.7023}, {'period': 3743, 'kind': 'region_total', 'region': 2, 'direction': 'down', 'magnitude': 0.6493}, {'period': 3944, 'kind': 'region_total', 'region': 6, 'direction': 'up', 'magnitude': 0.6826}, {'period': 4159, 'kind': 'region_total', 'region': 1, 'direction': 'up', 'magnitude': 0.9773}, {'period': 4386, 'kind': 'region_total', 'region': 6, 'direction': 'up', 'magnitude': 0.9745}, {'period': 4640, 'kind': 'region_total', 'region': 1, 'direction': 'up', 'magnitude': 0.8929}, {'period': 4984, 'kind': 'region_total', 'region': 5, 'direction': 'down', 'magnitude': 0.5575}, {'period': 5094, 'kind': 'region_total', 'region': 0, 'direction': 'down', 'magnitude': 0.9318}, {'period': 5454, 'kind': 'region_total', 'region': 6, 'direction': 'down', 'magnitude': 0.945}, {'period': 5669, 'kind': 'region_total', 'region': 4, 'direction': 'up', 'magnitude': 0.9618}, {'period': 5751, 'kind': 'region_total', 'region': 5, 'direction': 'down', 'magnitude': 0.5203}, {'period': 6099, 'kind': 'region_total', 'region': 3, 'direction': 'down', 'magnitude': 0.508}, {'period': 6465, 'kind': 'region_total', 'region': 0, 'direction': 'up', 'magnitude': 0.9207}, {'period': 6645, 'kind': 'region_total', 'region': 6, 'direction': 'up', 'magnitude': 0.7811}, {'period': 6759, 'kind': 'region_total', 'region': 0, 'direction': 'up', 'magnitude': 0.5623}, {'period': 7192, 'kind': 'region_total', 'region': 4, 'direction': 'up', 'magnitude': 0.7802}, {'period': 7433, 'kind': 'region_total', 'region': 2, 'direction': 'up', 'magnitude': 0.9795}, {'period': 7712, 'kind': 'region_total', 'region': 4, 'direction': 'up', 'magnitude': 0.5727}, {'period': 7803, 'kind': 'region_total', 'region': 4, 'direction': 'down', 'magnitude': 0.7077}, {'period': 8023, 'kind': 'region_total', 'region': 0, 'direction': 'down', 'magnitude': 0.5393}, {'period': 8466, 'kind': 'region_total', 'region': 6, 'direction': 'down', 'magnitude': 0.5634}, {'period': 8521, 'kind': 'region_total', 'region': 1, 'direction': 'up', 'magnitude': 0.7149}, {'period': 8886, 'kind': 'region_total', 'region': 0, 'direction': 'down', 'magnitude': 0.6349}, {'period': 9021, 'kind': 'region_total', 'region': 0, 'direction': 'up', 'magnitude': 0.9975}, {'period': 9325, 'kind': 'region_total', 'region': 5, 'direction': 'down', 'magnitude': 0.9062}, {'period': 9621, 'kind': 'region_total', 'region': 3, 'direction': 'up', 'magnitude': 0.9304}, {'period': 9856, 'kind': 'region_total', 'region': 2, 'direction': 'up', 'magnitude': 0.8573}]
- seed_order: 0

Files:
- `arrays.npz`: initial static instance arrays
- `meta.json`: static fields + dynamic metadata
- `changes.json`: percentage coefficients per change point

Ground-truth demand at period `t`:
`lam_t = initial.lam * city_scale[i] * mix_shift[i]` where `i` is
the latest change point <= t. `changes.json` is ground truth and
must NOT be exposed to evolved algorithms.