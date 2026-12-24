# 原版 Codex 续跑

g01–g07 上共有 20 个候选，续跑到 g29 后共有 63 个候选。 [续跑任务](TASK.md) · [最终报告](final/REPORT.md) · [候选评估](exploration/evaluations)

# Fulfillment agent workspace template

Copy this entire directory into a new, empty experiment directory for each run.
Start your chosen coding agent in that copy and give it `TASK.md`. The template
contains the training panel and the simulator code; evaluation does not import
the original project. Python 3.10 and the dependencies in `requirements.txt`
are required. The existing `fulfill` environment also provides them.

```bash
cp -a Template /path/to/new-experiment
cd /path/to/new-experiment
python evaluate.py work/example_policy.py --label initial-check
```

The command saves a snapshot and detailed result under `exploration/evaluations/`.
Read `TASK.md` for the policy interface, experiment rules and final submission.
The example is a trivial fallback-only policy to validate the interface, not a
strong baseline. A full evaluation uses all 20 instances, seed 111 and a
600-second total candidate timeout. A shorter check can use `--limit 1`, but
its result must not be compared with full-panel results.

Use `bash sandbox.sh -- codex` or `bash sandbox.sh -- kimi` to start the agent
in a Linux user/mount/PID namespace with only the workspace and selected system
and Python runtimes visible. Start with `bash sandbox.sh` to inspect it. The
launcher creates an empty temporary home; login or supply the agent's own
credentials inside it, and do not copy host credential directories into this
workspace. `FULFILL_PYTHON_ENV` can select a different environment directory.
Standard HTTP(S)/ALL/NO proxy environment variables are passed through so the
agent can reach model services; their values are visible inside the sandbox.
The sandbox requires unprivileged user namespaces, mount and chroot support.
The launcher does not limit network, CPU, memory, or disk, and a shared-kernel
namespace is not a hardened security boundary; use a dedicated VM/container
when protection against hostile code or sensitive credentials is required.
The host should preserve the original template and collect transcripts itself.
