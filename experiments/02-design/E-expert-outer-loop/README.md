# E-expert-outer-loop — Formal V1 protocol frozen

The matched intervention points are generations 5, 10 and 15. At each point,
review the current top three candidates and up to two checker-flagged
candidates, with backbone identity hidden. Each round is capped at 30 minutes
and two structured tags; the control records `no_action` at the same
checkpoint. Generation 20 has no review because feedback would have no later
search step in which to act.

Use `scripts/clone_branch.py` for the initial branch and
`scripts/record_review.py` for every tag/no-action event. Both decisions reset
the post-intervention early-stop patience. Directed mutations occupy the same
fixed offspring slots as ordinary mutations, so Human feedback does not buy
additional per-generation generation calls. Common legality checks apply to
both arms. Manual rule edits, source edits, budget changes and run merging are
outside this contrast.

The full lifecycle and stopping rule are in `protocol/FORMAL_V1.md`.

Result slot: `results/02-design/R-expert-outer-loop`.

