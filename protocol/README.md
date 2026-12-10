# Common protocol

The core search/review lifecycle is frozen as Formal V1 in
[`FORMAL_V1.md`](FORMAL_V1.md). The points below remain common across any
later experiment version.

- Static Jasin--Sinha task and V7 code version are common to all core arms.
- Freeze the LP backend across all arms (COPT). Do not mix solvers within a main table.
- Freeze training, validation, and new sealed terminal-test panels separately.
  Existing copied panels have been used in development and cannot silently
  become the sealed panel.
- Record the backbone/checker model IDs, endpoints, generation calls, checker
  calls, simulation evaluations, wall time, tokens/cost, failed calls, and
  source hashes. V7 `--max-api-calls` is **not** a total API-cost ledger.
- Initial confirmatory human treatment is structured comments only. Frozen
  legality rules/checks apply to both human and no-human arms; rule edits,
  manual source edits, and run merging are outside that contrast.
- Managed checkpoints retain the population, budget accounting, caches,
  ancestry and Python/NumPy RNG states used for continuation and branching.
  Simulator `--eval-seeds` still controls arrival streams rather than LLM
  nondeterminism; each fresh provider run is therefore treated as an
  independent trajectory and preserved in full.
