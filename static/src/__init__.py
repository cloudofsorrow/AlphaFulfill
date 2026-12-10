"""Online-Fulfillment research codebase.

Organisation
------------
data/          Raw and processed geographic / demographic datasets
utils/         Shared geographic and clustering utilities
scenarios/     Instance generators (problem-setup / simulation scenes)
base_algorithm/
    jasin_sinha/      Jasin & Sinha (2015) DLP + fulfillment policies
    acimovic_graves/  Acimovic & Graves (2017) replenishment policies
evolve/        Placeholder for evolved / learned algorithms
experiments/   Reproduction experiment runners
runs/          Output CSVs, figures, and logs

Running experiments
-------------------
All scripts assume the project root is on PYTHONPATH (true by default
when running ``python -m`` from the project root):

    python -m src.experiments.run_jasin_sinha table3
    python -m src.experiments.run_acimovic_graves --n-paths 63
"""

__version__ = "0.2.0"
