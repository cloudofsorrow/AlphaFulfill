# Ma (2023)

This independent package reproduces the complete five-policy panel in Ma's
Julia repository:

- repository Myopic;
- independent rounding;
- Jasin--Sinha correlated rounding;
- DILATE (Ma Algorithm 1);
- ForceOpen (Ma Algorithm 2).

The final `make_ma_policy` entry point remains DILATE, the paper's recommended
general default. All four randomized policies share the same DLP solution:

1. solve the common item-facility DLP;
2. apply DILATE correlated rounding using one exponential opening clock per
   facility for every arriving order.

```python
from static.src.base_algorithm.jasin_sinha import solve_dlp, simulate
from static.src.base_algorithm.ma import make_ma_policy

solution = solve_dlp(inst)
policy = make_ma_policy(solution)
result = simulate(inst, policy, seed=147)

# Diagnostic variants from the repository experiment:
from static.src.base_algorithm.ma import make_rounding_policy
force_open = make_rounding_policy(solution, "forceopen")
```
