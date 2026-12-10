# Dynamic Instance: `mix_symmetric_100`

- Format: dynamic-instance-v2
- Horizon (total periods): 10000
- Number of demand changes: 100
- Change periods: [86, 177, 264, 337, 431, 505, 608, 702, 818, 982, 1076, 1194, 1272, 1369, 1498, 1586, 1677, 1767, 1864, 1995, 2060, 2184, 2278, 2328, 2440, 2586, 2672, 2724, 2877, 2980, 3090, 3150, 3209, 3387, 3438, 3555, 3612, 3730, 3849, 3943, 4041, 4103, 4201, 4313, 4401, 4568, 4661, 4769, 4840, 4962, 5080, 5157, 5250, 5400, 5491, 5599, 5668, 5774, 5897, 5982, 6089, 6181, 6280, 6357, 6489, 6547, 6658, 6775, 6889, 6971, 7051, 7132, 7243, 7349, 7472, 7592, 7646, 7794, 7874, 7951, 8068, 8165, 8236, 8333, 8472, 8568, 8659, 8740, 8877, 8955, 9036, 9190, 9256, 9327, 9472, 9571, 9624, 9709, 9838, 9983]
- seed_change: 0
- change_type: region_mix
- pattern: symmetric
- amplitude: 1.0
- target_region: 8
- min_gap: 50
- jitter: 0.02
- source_types: [19, 4, 10, 11, 25, 2, 24, 6, 16, 23, 3, 21, 8]
- target_types: [0, 20, 12, 18, 13, 7, 5, 17, 14, 22, 9, 1, 15]
- seed_order: 0

Files:
- `arrays.npz`: initial static instance arrays
- `meta.json`: static fields + dynamic metadata
- `changes.json`: percentage coefficients per change point

Ground-truth demand at period `t`:
`lam_t = initial.lam * city_scale[i] * mix_shift[i]` where `i` is
the latest change point <= t. `changes.json` is ground truth and
must NOT be exposed to evolved algorithms.