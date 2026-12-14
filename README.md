# conformal-popper

Toy simulations of POPPER-style sequential falsification with e-values, studying how a conformally calibrated relevance checker trades off Type-I error against power.

## Setup

From the repository root, in a Python ≥ 3.10 virtual environment (the notebooks were run with Python 3.14 in `.venv`):

```bash
pip install -e ".[dev]"
```

This installs `toy_popper.py` (the model and methods) and `toy_sweeps.py` (parameter-sweep drivers) as importable modules, plus `pytest`, `jupyter` and `nbconvert`. Notebooks 02 onward import `toy_popper`, and notebook 07 also imports `toy_sweeps`; notebook 01 is self-contained and does not. After pulling a version that adds a module, re-run `pip install -e .` so the editable install picks it up.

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
- `notebooks/07_sweeps.ipynb`: one-at-a-time sweeps of checker quality, violation rate, violator and signal strength, labelled-data size and proposals per run; the union-bound feasibility frontier; and checker quality × adaptation for per-state calibration. Uses the sweep drivers in `toy_sweeps.py`. Writes `figures/07_sweep_static.png`, `figures/07_union_bound_frontier.png`, `figures/07_adaptive_grid.png` and `figures/07_pilot_size.png`.

To re-execute a notebook with outputs saved:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_power.ipynb
```

## Main findings

From notebook 07, at a certified level of 10% and the default configuration (μ = 2, π = 0.2, a_viol = 0.2, b_valid = 0.4, n_cal = 100, M = 20) unless a parameter is being varied. All results are from the toy simulation.

- **Certified Type-I control holds everywhere.** The highest certified Type-I error is 1.8% in the static sweeps (capped method) and 1.7% under the adaptive designer (per-state calibration). Uncertified methods can fail: uncapped marginal calibration exceeds 10% in four static configurations, and static calibration under an adaptive designer reaches 15.8%.
- **The capped method is conservative, and its power depends mostly on the problem.** It uses between 1.5% and 15% of its 10% budget. It is most conservative with a weak checker, a high violation rate, weak violators, little calibration data or few proposals per run. Power rises most with a stronger valid signal (low b_valid), more proposals per run and a better checker, falls with the violation rate, and rises with n_cal.
- **The union bound needs far more labelled data.** It is infeasible at n_cal = 100 for every M. The minimum feasible n_cal grows roughly linearly with M (259 at M = 5, 520 at M = 10, about 2,600 at M = 40), so it needs less labelled data than the capped method's 600 only for M ≤ 10.
- **Under adaptation, per-state calibration needs a strong checker; more pilot data barely helps.** At inflation ρ = 0.4, per-state power rises from 7% of blind power at μ = 1.5 to 97% at μ = 4. Increasing labelled pilot data 8× raises per-state power only from 3.8% to 7.0% (μ = 2, ρ = 0.4), against 36.7% for the blind scheme.
- **Recommendation.** With a certificate, use the capped method with c = 3–5. Under an adaptive designer, use the blind scheme unless there is no inflation or the checker is strong (μ = 4, ρ ≤ 0.4), where per-state calibration matches it. Without a certificate, uncapped PAC stayed below 10% Type-I in every static configuration (at most 7.0%) with much higher power than the capped method. That is an empirical result, not a guarantee.
