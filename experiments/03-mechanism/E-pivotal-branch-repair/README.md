# E-pivotal-branch-repair — replay mechanics ready

`prepare_replay.py` creates paired, independently identified arms from one complete
specified generation; `run_replay.py` defaults to inspection and requires `--execute`
for calls. `compare_replays.py` exports aligned generation/call trajectories.
A JSON spec keeps or fully replaces targeted individuals' human tags. Store exact
before/after feedback, parent checkpoint hash, code migration and inherited budgets.
Source run must release its lock; never edit a running parent. Perturbation wording,
pivotal-event sampling and attention-matched controls remain to be chosen.

[Workflow and example](../../../protocol/FOLLOWUP_WORKFLOW.md).
Result slot: `results/03-mechanism/R-pivotal-branch-repair/`. No new replay was launched.
