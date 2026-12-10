# Test Instance Suite & Evaluation Guide

This document describes the held-out test suite in `data/test_instances/`, how it was generated, how to evaluate heuristics on it, and how to interpret the results.

---

## 1. What is this test suite?

During evolution, heuristics are scored on the **training instances** that are randomly drawn inside the evolution loop. To measure whether an evolved heuristic generalizes, we need a separate, **fixed set of test instances** that are never used for training.

The test suite in this directory is that held-out set. It is generated once by `src/evaluator/generate_test_set.py` and then reused for all evaluations.

Key design goals:

- **Fixed and deterministic**: same seeds, same city layouts every time.
- **Geographically diverse**: balanced, dispersed, concentrated, linear, and demand-skewed layouts.
- **Parameter diverse**: different horizon lengths and different numbers of facilities.
- **Comparable**: all instances use the same default `n_items=20`, `n_regions=10`, and `theta=100` unless otherwise noted, so cost numbers are roughly comparable.

---

## 2. Instance catalog

Each instance is saved in its own subdirectory (`test_*`) containing:

- `meta.json` — instance dimensions, seed, city/facility metadata.
- `arrays.npz` — serialized `lam`, `S`, `c`, `b`, `d`, `region_pop` arrays.
- `README.md` — human-readable summary card.

| Instance directory | Geography / special feature | `n_regions` | real facilities | `theta` | Purpose |
|---|---|---|---|---|---|
| `test_balanced_10r_5f_20i_s2001` | Top-10 US cities by population | 10 | 4 | 100 | Default / baseline scenario |
| `test_dispersed_10r_5f_20i_s2002` | Extreme geographic spread (coasts + Midwest) | 10 | 4 | 100 | Test performance when customers are far apart |
| `test_concentrated_10r_5f_20i_s2003` | Northeast corridor only | 10 | 4 | 100 | Test performance when customers are clustered |
| `test_linear_10r_5f_20i_s2004` | Roughly along the I-95 corridor | 10 | 4 | 100 | Test performance on a 一字形 / line-shaped network |
| `test_skewed_demand_10r_5f_20i_s2005` | Top-10 cities, but NYC+LA dominate 75% demand | 10 | 4 | 100 | Test robustness to highly skewed demand |
| `test_high_theta_10r_5f_20i_s2006` | Same cities as balanced, `theta=500` | 10 | 4 | 500 | Test behavior over a much longer horizon |
| `test_few_facilities_10r_3f_20i_s2007` | Same cities as balanced, only 2 real facilities | 10 | 2 | 100 | Test under tight capacity / fewer FCs |
| `test_many_facilities_10r_8f_20i_s2008` | Same cities as balanced, 7 real facilities | 10 | 7 | 100 | Test when capacity is abundant |

### Naming convention

```
test_{tag}_{n_regions}r_{n_facilities}f_{n_items}i_s{seed}
```

Example: `test_balanced_10r_5f_20i_s2001` = balanced layout, 10 regions, 5 total facilities (4 real + 1 fictitious), 20 items, seed 2001.

### DLP cache

The directory `dlp_cache/` stores the deterministic LP lower bound for each instance. These are pre-computed the first time you run evaluation with `--dlp` and reused afterwards, so repeated evaluations are fast.

---

## 3. How to regenerate the test suite

If you want to change dimensions (e.g. more regions, different theta), regenerate:

```bash
/Users/crimson/Coding/PythonBarn/anaconda3/envs/ai/bin/python3.13 -m src.evaluator generate \
  --out-dir data/test_instances \
  --n-regions 10 \
  --n-facilities 5 \
  --n-items 20 \
  --theta 100 \
  --overwrite
```

**Warning**: `--overwrite` deletes existing instances and their DLP cache. Existing evaluation CSVs will then refer to old instance names.

---

## 4. How to evaluate heuristics

### 4.1 From Python files

Each `.py` file must contain a function with this exact signature:

```python
def score(k, i, q, j, S, inst):
    ...
```

Example command:

```bash
/Users/crimson/Coding/PythonBarn/anaconda3/envs/ai/bin/python3.13 -m src.evaluator run \
  --functions data/test_instances/baselines/baseline_myopic.py \
             data/test_instances/baselines/baseline_consolidation.py \
             data/test_instances/baselines/evolved_gpt54.py \
  --instances-dir data/test_instances \
  --names Myopic Consolidation Evolved_gpt54 \
  --seeds 101 102 103 \
  --dlp \
  --out-dir eval_results/my_comparison \
  --visualize
```

Flags explained:

- `--functions`: one or more `.py` files, each containing a `score(...)` function.
- `--names`: display names for the legend (optional; defaults to file stems).
- `--seeds`: simulator random seeds. Default is `[101, 102, 103]`.
- `--dlp`: compute regret against the DLP lower bound. Recommended.
- `--consolidating`: use the box-consolidating dispatcher instead of per-item greedy.
- `--out-dir`: where `results.csv`, `results.json`, and `figures/` are saved.
- `--visualize`: also generate the comparison figures immediately.

### 4.2 From existing CSV

If you already have `results.csv`, generate only figures:

```bash
/Users/crimson/Coding/PythonBarn/anaconda3/envs/ai/bin/python3.13 -m src.evaluator visualize \
  --results-csv eval_results/my_comparison/results.csv \
  --out-dir eval_results/my_comparison/figures
```

### 4.3 From Python code

```python
from src.evaluator import (
    generate_test_instances,
    load_test_instances,
    evaluate_functions,
    generate_all_figures,
)

# One-time setup
generate_test_instances(out_dir="data/test_instances")

instances = load_test_instances("data/test_instances")

functions = {
    "Myopic": open("data/test_instances/baselines/baseline_myopic.py").read(),
    "Evolved": open("data/test_instances/baselines/evolved_gpt54.py").read(),
}

df = evaluate_functions(
    functions,
    instances,
    seeds=[101, 102, 103],
    compute_dlp=True,
)

generate_all_figures(df, "eval_results/figures")
```

---

## 5. How to interpret the outputs

### 5.1 `results.csv` columns

| Column | Meaning |
|---|---|
| `function` | Name of the heuristic |
| `instance` | Test instance name |
| `total_cost` | Mean total cost over the seeds |
| `n_arrivals` | Average number of orders arrived |
| `n_split_orders` | Orders shipped from multiple facilities |
| `n_fictitious_units` | Units sourced from the fictitious overflow facility |
| `avg_boxes_per_order` | Average number of boxes per order |
| `regret` | `total_cost / dlp_cost` (only if `--dlp` was used) |
| `dlp_cost` | DLP lower bound for that instance |
| `eval_time_sec` | Time spent evaluating this (function, instance) pair |
| `warnings` | Any runtime warnings from the heuristic code |

### 5.2 Figures

All figures are saved under `{out_dir}/figures/`.

| Figure | What it shows |
|---|---|
| `01_cost_comparison.png` | Grouped bar chart of `total_cost` per instance. Lower is better. |
| `02_normalized_heatmap.png` | `cost / best_cost_per_instance`. Green = best, red = worse. |
| `03_regret_comparison.png` | Regret vs DLP bound. Values ≥ 1.0; closer to 1.0 is better. |
| `04_split_orders_comparison.png` | How often orders are split across facilities. |
| `05_fictitious_units_comparison.png` | Stock-out behavior (units from fictitious facility). |
| `06_avg_boxes_comparison.png` | Box efficiency — lower usually means better consolidation. |

### 5.3 What makes a good heuristic?

On this test suite, a good evolved heuristic should:

1. Have low `total_cost` across **all** instance types, not just balanced.
2. Keep `regret` close to 1.0, especially on the standard `theta=100` instances.
3. Not degrade dramatically on `test_dispersed`, `test_concentrated`, or `test_skewed_demand`.
4. Keep `n_fictitious_units` low — excessive stock-outs indicate poor inventory awareness.
5. Show sensible `avg_boxes_per_order` — too high means missed consolidation opportunities.

---

## 6. Example three-way comparison

A sample run compared three heuristics:

- **Myopic**: greedy lowest cost.
- **Consolidation**: cost-first with a consolidation bonus.
- **Evolved_gpt54**: best function extracted from the `reevo_med_pop_gpt54` evolution run.

Selected `total_cost` numbers:

| Instance | Myopic | Consolidation | Evolved_gpt54 |
|---|---|---|---|
| test_balanced | 116,245 | 112,130 | **111,562** |
| test_dispersed | 118,319 | 115,919 | **114,965** |
| test_concentrated | 131,935 | 127,032 | **126,162** |
| test_few_facilities | 113,318 | 109,281 | **108,454** |
| test_high_theta | 602,250 | 574,554 | **571,409** |

In this comparison, **Evolved_gpt54 achieved the lowest cost on every instance**, with regret values between 1.006 and 1.058.

---

## 7. Tips for adding more instances

To add a new instance type, edit `src/evaluator/generate_test_set.py`:

1. Add a new city-layout function returning a `DataFrame` with columns `name`, `lat`, `lon`, `population`.
2. Register it in the `specs` list inside `generate_test_instances()`.
3. Make sure the `seeds` tuple has enough entries for all specs.
4. Regenerate with `--overwrite`.

To add a new heuristic for comparison, just create a `.py` file with a `score(k, i, q, j, S, inst)` function and pass it to `src.evaluator run --functions ...`.

---

## 8. Files in this directory

```
data/test_instances/
    README.md                              # this file
    dlp_cache/                             # cached DLP lower bounds
    baselines/                             # example score functions
        baseline_myopic.py
        baseline_consolidation.py
        evolved_gpt54.py
    test_balanced_10r_5f_20i_s2001/
    test_dispersed_10r_5f_20i_s2002/
    test_concentrated_10r_5f_20i_s2003/
    test_linear_10r_5f_20i_s2004/
    test_skewed_demand_10r_5f_20i_s2005/
    test_high_theta_10r_5f_20i_s2006/
    test_few_facilities_10r_3f_20i_s2007/
    test_many_facilities_10r_8f_20i_s2008/
```
