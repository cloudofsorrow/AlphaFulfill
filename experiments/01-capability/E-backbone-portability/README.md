# E-backbone-portability — Formal V1 frozen

The no-human comparison uses three generator backbones and three independent
runs per backbone: `deepseek-v4-pro`, `gpt-5.5`, and
`claude-sonnet-5-5`. All runs share the same frozen panels, population/search
parameters, validation seeds, fixed DeepSeek checker, 20-generation ceiling,
and 200-call generator budget.

The exact matrix is `nohuman-formal-v1.json`; lifecycle, early stopping and
human-branch rules are frozen in `protocol/FORMAL_V1.md`. Run the matrix only
through `scripts/run_capability_nohuman.sh`, which expands it into the
immutable `scripts/run_batch.py` format. Start with `--dry-run`, then
`--smoke`, before launching formal jobs.

No-human means no expert tag or manual code/rule edit. The fixed automated
consistency checker remains part of V7 and its calls are reported separately.
Every trajectory, including failed candidates and provider retries, remains in
its managed run directory.

Result slot: `results/01-capability/R-backbone-portability`.
