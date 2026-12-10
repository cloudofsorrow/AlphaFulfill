# E-two-stage-search — code ready, not run

Independent free-program engine: `static/src/evolve_free/`. Prepare matched jobs with
`scripts/prepare_free_policy_plan.py`; execute later through `scripts/run_batch.py`.
Each candidate is one complete Python file with the existing dispatch contract. The same
OR directions remain in the prompts, while the forced presolve/dispatch split,
artifact/learnability gate and method diversity are removed.
Keep common task information, simulator, data, logical-call cap, population and stopping.
The independent checker uses a free-program semantics contract, not an artifact-use test.
This ablates the OR design bundle; it is not a single-factor operator-only comparison.

[Workflow and commands](../../../protocol/FOLLOWUP_WORKFLOW.md).
Result slot: `results/02-design/R-two-stage-search/`. No new search was launched.
