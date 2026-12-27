# Basic-trained HDPO for the stationary table

The table uses seed1/epoch03.pt, chosen before testing from 20 epoch checkpoints by minimum mean integer-decoded training cost on basic_001 to basic_020 with arrival seed 111. selection.json records all 400 costs. The input hashes in seed0/config.json and seed1/config.json match the Astra discovery inputs.

Both training runs started from random weights and used only the 20 Basic discovery instances. Each epoch contains five independent sampled arrival streams per instance. The seeds start at 1000000 + 10000 times the initialization index and increase by one per trajectory. Adam runs for 5000 windows of 20 periods across a batch of 100, or 10 million simulated periods per run. The two-round GNN uses 128 hidden units and pools SKU inventory fractions by their mean at each facility. SKU-level feasibility and coverage remain on item edges. The previous H3 checkpoint uses unpooled stock and a different training pool. The legacy synthetic trainer now uses the repository generator in place of its missing external helper. It was not used for this run.

The replay uses the main-table evaluator in ../replay/run_scale_refresh.py with one CPU thread per worker, 80 workers, and 10 arrival seeds on 081–085 for each tier. High and Max have 120 and 600 order types. Each trial times the policy call only. seed_results.csv stores full precision. summary.json uses the arithmetic mean across the 50 trials in each tier. The chosen checkpoint remains fixed. Recorded hardware was two H100 GPUs for training and CPU for inference, using Python 3.12 and PyTorch 2.8.0+cu128.

From the AlphaFulfill repository root, run the following checks on the archive.

```bash
d=experiments/results/v7_679_paper/E1_main_table/hdpo_basic_20261228
python "$d/verify.py"
```

For a fresh run, copy the scripts into a new sibling directory under E1_main_table so the recorded checkpoints and measurements remain intact. Use two available CUDA devices.

```bash
run=$(mktemp -d "$d-replay.XXXXXX")
cp "$d"/*.py "$run/"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=7 python -u "$run/train.py" 0 > "$run/seed0.log" &
p0=$!
CUDA_VISIBLE_DEVICES=6 python -u "$run/train.py" 1 > "$run/seed1.log" &
p1=$!
wait "$p0" && wait "$p1" && CUDA_VISIBLE_DEVICES="" python -u "$run/replay.py" && python "$run/verify.py"
```

Replaying the saved weights is preferable when checking the exact table row. CUDA training can vary between runs. Copy seed0 and seed1 into a fresh sibling with the scripts and run replay.py followed by verify.py to score all stored checkpoints and repeat the paired evaluation.
