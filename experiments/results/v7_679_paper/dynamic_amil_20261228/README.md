# Amil replay on nonstationary demand

The 2026-11-19 panel is under results/04-boundary/R-dynamic-transfer/baseline-panel-v2-20261119. The original Myopic-JS Frozen costs, counts and trajectory hashes in reference.csv pair every simulation with the same denominators. The original 10 bases, four regimes and five change seeds per base and regime each use five arrival streams. The new run allows 20 seconds for each Presolve, including the initial solve. Reprocess is spelled represolve in files.

Each setting of ν (0, 0.01, 0.1, 1) is evaluated in both modes. For each mode and regime the cost index is 100 times the mean of 250 per-stream cost ratios. The fallback percentage is 100 times the mean share of requested units supplied by the virtual facility. One setting minimizes the equally weighted mean of all eight cost indices. The same setting is reported for both metrics throughout. This is retrospective selection on the reported panel.

Use Python 3.10, NumPy, SciPy and licensed COPT 8.0.7. From the repository root run the following in a fresh checkout. The runner resumes complete shards. The native schedule preserves the threshold recurrence and the sparse LP assembly reuses coefficients while rebuilding demand and stock bounds at every update.

```bash
export PYTHONPATH="$PWD/dynamic:$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/results/v7_679_paper/dynamic_amil_20261228
gcc -std=c11 -O3 -ffp-contract=off -fPIC -shared "$d/schedule.c" -o "$d/schedule.so"
python -u "$d/run.py" 128
```

All ten initial LP flow arrays agreed exactly with the reference implementation. All 7,868 historical simulations without initial failures or missed updates reproduced the same total cost, order, unit, box, split and fallback counts. The new run covers all 8,000 simulations and 84,000 successful solves. See audit.json, scenario_results.csv and summary.csv. The archived November results are unchanged.
