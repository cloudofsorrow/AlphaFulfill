# Amil–Makhdoumi–Wei baseline

This package adapts the paper's method-based LP and Magician policy to the
project's existing `jasin_sinha.Instance` and simulator. Facility `0` remains
the fictitious facility everywhere.

```python
from static.src.base_algorithm.amil_makhdoumi_wei import (
    make_amil_policy, solve_method_lp,
)
from static.src.base_algorithm.jasin_sinha import simulate

method_solution = solve_method_lp(inst)
amil = make_amil_policy(method_solution, conservative_prob=0.0)
amil_result = simulate(inst, amil, seed=147, pass_period=True)
```

`conservative_prob` is the paper/code parameter ν in
`gamma_ki = 1 - ν/sqrt(S_ki + 3)`. Values such as `0`, `0.01`, and `0.1` are
supported as configurations of the same Amil method, not exported as separate
baseline algorithms. Both the API and comparison script default to `0`, the
best setting reported in the paper's i.i.d. numerical experiments. Pass
`conservative_prob=1.0` explicitly to reproduce the theoretical policy.

Ma (2023) is implemented independently in `static/src/base_algorithm/ma`.
