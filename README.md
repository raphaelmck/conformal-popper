# conformal-popper

Toy simulations of POPPER-style sequential falsification with e-values, studying how a conformally calibrated relevance checker trades off Type-I error against power.

## Setup

From the repository root, in a Python ≥ 3.10 virtual environment (the notebooks were run with Python 3.14 in `.venv`):

```bash
pip install -e ".[dev]"
```

This installs `toy_popper.py` as an importable module, plus `pytest`, `jupyter` and `nbconvert`. Notebooks 02 onward import `toy_popper`; notebook 01 is self-contained and does not.

## Tests

```bash
pytest
```

## Notebooks

- `notebooks/01_type1_inflation.ipynb`: Type-I inflation from violating proposals, and the conformally calibrated checker. Self-contained; does not use `toy_popper.py`.
- `notebooks/02_power.ipynb`: adds $H$-true worlds; Type-I error vs. power trade-off across δ. Writes `figures/02_power_tradeoff.png`.
- `notebooks/03_fixed_vs_conformal.ipynb`: POPPER's fixed-threshold checker vs. the conformal checker as the score scale shifts; four-way comparison on miss rate, Type-I error and power. Writes `figures/03_fixed_vs_conformal.png`.
- `notebooks/04_conditional_guarantee.ipynb`: marginal vs. PAC (training-conditional) calibration; spread of realized miss rates over calibration sets, and end-to-end Type-I error and power with a single calibration set. Writes `figures/04_miss_rate_spread.png` and `figures/04_conditional_tradeoff.png`.
- `notebooks/05_capped_bound.ipynb`: capped e-values with a Clopper–Pearson bound on P(violating | accepted), certified end-to-end Type-I control, compared with the union bound at the same certified level. Writes `figures/05_capped_vs_c.png` and `figures/05_union_bound_data.png`.
- `notebooks/06_adaptive_designer.ipynb`: an adaptive designer that reacts to the checker's rejections (score inflation and persistence); what breaks under static calibration, and whether per-round or per-state calibration restores the guarantees. Writes `figures/06_static_breaks.png`, `figures/06_miss_by_round.png` and `figures/06_fixes.png`.

To re-execute a notebook with outputs saved:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_power.ipynb
```
