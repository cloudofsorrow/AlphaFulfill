# PPO on the shared Basic training instances

The new PPO baseline shares the HDPO policy network, observation features, simulator, integer decoder and 20 Basic discovery instances. There is no transfer of weights between methods. Training uses the GPU version of the integer inventory update. check_transition.py compares every inventory and fee with the official simulator under shared actions. The initial unbounded-logit development run stopped at an inventory assertion and is excluded. Both reported runs started from scratch after bounding logits and stabilizing training.

Each of two initializations processes 20 batches of 100 trajectories, 10,000 periods each. Arrival seeds follow the preceding HDPO experiment. Each million-period epoch has a checkpoint. The 10m and 20m directories evaluate the best mean cost on Basic 001–020, arrival seed 111, among 20 and 40 checkpoints respectively. No High or Max trial enters selection. Each frozen model is tested on the 150 main-table trials. Compare Monte Carlo cost divided by that instance's DLP, averaging the 50 ratios equally per tier.

For a fresh CUDA run in the repository root, copy the scripts into a new sibling of this folder. The reference environment used Python 3.12 and PyTorch 2.8.0+cu128.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/results/v7_679_paper/E1_main_table/ppo_basic_20261228
new=$(mktemp -d "$d-run.XXXXXX")
cp "$d"/*.py "$new/"
CUDA_VISIBLE_DEVICES=7 python -u "$new/train.py" 0 > "$new/seed0.log" &
p0=$!
CUDA_VISIBLE_DEVICES=6 python -u "$new/train.py" 1 > "$new/seed1.log" &
p1=$!
wait "$p0" && wait "$p1" && CUDA_VISIBLE_DEVICES="" python -u "$new/replay.py"
python "$new/compare.py" 10m
python "$new/compare.py" 20m
```

The reference freeze for HDPO is in hdpo_basic_20261228. The extended training check is in hdpo_duration_20261228. The optional bundle.py exports files into the sibling learned_dispatch directory and is not part of training or evaluation.
