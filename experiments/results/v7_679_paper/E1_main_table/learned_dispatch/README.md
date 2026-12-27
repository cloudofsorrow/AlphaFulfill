# Frozen PPO and HDPO dispatch policies

The two primary weights in `weights/` are the Basic training winners at the 10-million-period budget. Use the same policy for Basic, High and Max. The 20-million-period runs are a separate training-duration check. The manifest maps each method to its checkpoint and records the SHA-256 digests, arrival seeds and per-instance DLP bounds. Identical selections share one weight file.

## Check and replay

Run these commands from this directory. The first command uses only the Python standard library. Simulation needs NumPy and PyTorch. The reference environment used Python 3.12 and PyTorch 2.8.0.

```bash
python replay.py
python replay.py --methods hdpo ppo hdpo_20m ppo_20m
python replay.py --replay sample --workers 6
python replay.py --replay full --workers 16 --output new-trials.csv
```

The sample uses instance 081 and arrival seed 147 in each tier. A full replay uses instances 081–085 with the same ten seeds per instance as the operating table. The script verifies costs, arrival counts and item counts against the archive. Timing is machine-dependent. Each timed interval covers one dispatch call, excluding model loading, episode setup and simulator accounting. The paired timing check interleaves methods on each common stream.

To use another instance with the same schema, call `Instance.load(path)` from `instance.py` and `make_policy(instance, checkpoint_path=path_to_weights)` from `dispatch.py`. Pass the resulting dispatcher to `simulate` with `pass_period=True`. New instances require their own DLP bounds to report ratios.

## Training and selection

Both methods use the same pooled two-round graph actor with 128 hidden units. Each policy selects the highest-scoring feasible facility per ordered SKU at evaluation. The actor sees per-facility average remaining stock fractions and SKU-level availability and coverage. HDPO learns through differentiable allocations and a smooth box fee. PPO samples integer allocations and optimizes the clipped joint likelihood ratio with a separate critic. This PPO implementation was built for the comparison. Its actor weights start from random initialization.

The two methods use identical streams on the 20 Basic discovery instances, 100 trajectories per batch and 10,000 periods per trajectory. Each epoch adds one million simulated periods per initialization. HDPO makes one Adam update per 20 periods. Its smoothing parameter decreases from 0.5 to 0.05 in the first 5,000 updates and remains fixed thereafter. PPO uses three full-batch passes per 20-period rollout, discount 0.99, GAE coefficient 0.95 and clipping threshold 0.2. Period counts match across methods. Optimizer update counts and computation differ.

Each budget selects the lowest mean integer-decoded cost over Basic 001–020, arrival seed 111, among both initializations and all epochs up to the budget. No test stream is used to choose weights. The selection files retain all 20 per-instance costs per checkpoint. The records directory also contains full-precision trial results and training logs. PPO log metrics are policy loss, critic loss, entropy, actor and critic gradient norms, and mean window cost.

To retrain on a CUDA GPU, run each script for seeds 0 and 1. They write to hdpo_runs and ppo_runs in the working directory. Use a fresh working directory for new runs. The original frozen weights remain in weights.

```bash
python train_hdpo.py 0
python train_hdpo.py 1
python train_ppo.py 0
python train_ppo.py 1
```

## Operating table

Use `records/paired_replay.csv` for both reported policies. The 80-worker CPU replay interleaved HDPO and PPO on all 150 common streams. All 300 costs matched the corresponding selection archives. Take the arithmetic mean of the 50 ratios and of the 50 dispatch times separately in each tier. Files named `comparison-*.csv` and `seed_results.csv` retain the individual evaluation times, which were measured under different server loads. The 20-million-period extension tests sensitivity to the training budget and is excluded from the main table.
