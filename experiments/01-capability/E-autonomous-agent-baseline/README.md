# E-autonomous-agent-baseline — task bundle and sandbox design ready

The copyable, self-contained agent workspace is in [Template](Template/README.md).
It includes an evaluation entrypoint and a Linux namespace launcher. Read its
README for isolation limits and credential setup before starting an agent.

`prepare_harness_workspace.py` stages allowlisted problem documents, simulator/schema
source and basic_20 snapshots. It does not run an agent or enforce a sandbox.
The concrete harness/model, gateway, evaluation service and container/VM runner remain
unconnected until budgets and runtime are chosen. No credentials, V7 prompts, winning
policies or held-out examples belong in the agent mount.

[Sandbox and accounting design](../../../protocol/HARNESS_BASELINE.md).
Result slot: `results/01-capability/R-autonomous-agent-baseline/`. No new agent was run.
