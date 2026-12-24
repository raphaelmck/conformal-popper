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
- `notebooks/08_trajectory_calibration.ipynb`: trajectory-level calibration of POPPER's rejection threshold on null runs; comparison with experiment-level calibration, calibration-size requirements, mismatched nulls (including permutation-style "easy" nulls), and the adaptive designer. Writes `figures/08_power_vs_checker.png`, `figures/08_calibration_size.png`, `figures/08_mismatch.png` and `figures/08_adaptive.png`.

To re-execute a notebook with outputs saved:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_power.ipynb
```

## POPPER experiments

`popper_experiments/` runs the real POPPER agent with a local model on synthetic tasks with known ground truth. It needs POPPER installed in its own Python 3.10 environment from the `conformal-checker` branch, which adds a configurable relevance checker and per-proposal logging, and a model served by Ollama (default `qwen3-coder:30b` on port 11434).

- `worlds.py`: four synthetic worlds (website redesign, tutoring, blood-pressure drug, ad campaign). Each world has a randomized table, an observational table and an explicit H₀, plus labelled test families: one valid family and several violating ones (self-selection, proxy outcomes, post-treatment adjustment, per-protocol analysis, regression to the mean, secular trends). `python worlds.py` prints the family list.
- `check_worlds.py`: confirms every family label by simulation and writes `results/phase1_world_checks.csv`.
- `run_one.py`: one POPPER run on a world (`--world NAME --seed S [--h-true]`) or on a folder of CSVs, appending JSONL records to `--log`. Run it with POPPER's environment, from a scratch directory: the agent executes the code it writes.
- `labels.py`: exports logged proposals to a CSV for hand labelling (`export`) and compares two labellers (`agreement`). See `LABELLING.md` for the rules and the family lists.
- `proposal_bank.py`, `scorers.py`, `score_bank.py`, `summarize_scores.py`: development bank of 38 hand-written labelled proposals across the four worlds, alternative implication-based scorers (0–100 rating and direct/reasoning-first token-level $\mathbb{P}(\text{Yes})$), scoring driver, and summary/plotting script (`results/popper/phase2_score_summary.csv`).
- `run_e2e.py`: end-to-end driver comparing POPPER's default checker against a calibrated implication scorer across seeds and worlds.

## Report

`report/` contains the LaTeX sources and compiled PDFs for the MATH 598 final project report:

- `report/main.tex` → `report/main.pdf`: full report (theory, toy simulations, and real-agent diagnostic study).
- `report/theory.tex` → `report/theory.pdf`: standalone compilation of the shared theory sections in `report/sections/`.
- `report/make_figures.py`: regenerates the publication-ready vector PDF figures in `report/figures/` from `toy_popper.py` and `results/popper/phase2_bank_scores.jsonl`.

To recompile the report from `report/`:

```bash
latexmk -pdf main.tex
latexmk -pdf theory.tex
```

## Main findings

From notebooks 07 and 08, at a certified level of 10% and the default configuration (μ = 2, π = 0.2, a_viol = 0.2, b_valid = 0.4, n_cal = 100, M = 20) unless a parameter is being varied. All results are from the toy simulation.

- **Certified Type-I control holds everywhere.** The highest certified Type-I error is 1.8% in the static sweeps (capped method) and 1.7% under the adaptive designer (per-state calibration). Uncertified methods can fail: uncapped marginal calibration exceeds 10% in four static configurations, and static calibration under an adaptive designer reaches 15.8%.
- **The capped method is conservative, and its power depends mostly on the problem.** It uses between 1.5% and 15% of its 10% budget. It is most conservative with a weak checker, a high violation rate, weak violators, little calibration data or few proposals per run. Power rises most with a stronger valid signal (low b_valid), more proposals per run and a better checker, falls with the violation rate, and rises with n_cal.
- **The union bound needs far more labelled data.** It is infeasible at n_cal = 100 for every M. The minimum feasible n_cal grows roughly linearly with M (259 at M = 5, 520 at M = 10, about 2,600 at M = 40), so it needs less labelled data than the capped method's 600 only for M ≤ 10.
- **Under adaptation, per-state calibration needs a strong checker; more pilot data barely helps.** At inflation ρ = 0.4, per-state power rises from 7% of blind power at μ = 1.5 to 97% at μ = 4. Increasing labelled pilot data 8× raises per-state power only from 3.8% to 7.0% (μ = 2, ρ = 0.4), against 36.7% for the blind scheme.
- **Trajectory calibration (notebook 08) replaces labels with null runs.** Calibrating POPPER's rejection threshold on 200 null runs, with the fixed checker λ = 1.645, gives 10.2% Type-I error and 74.5% power with the marginal rule, and 4.6% and 58.1% with the PAC rule, against 0.70% and 35.6% for the capped method, using no labels. The guarantee holds for every checker and under the adaptive designer, provided the calibration nulls come from the same system as deployment. Mismatched nulls raise Type-I error to 12–28% with the checker and 24–74% without it; calibrating on non-adaptive nulls under an adaptive designer gives 21–58%. The marginal guarantee is averaged over calibration sets: 34.5–51% of single calibration sets give Type-I error above 10%.
- **Recommendation.** With a certificate, use the capped method with c = 3–5. Under an adaptive designer, use the blind scheme unless there is no inflation or the checker is strong (μ = 4, ρ ≤ 0.4), where per-state calibration matches it. Without a certificate, uncapped PAC stayed below 10% Type-I in every static configuration (at most 7.0%) with much higher power than the capped method. That is an empirical result, not a guarantee. With realistic null tasks and no adaptation, trajectory calibration with the PAC rule gives a guarantee for the calibration set actually drawn and more power than the capped method (58.1% vs 35.6% at the defaults), using no labels. Under an adaptive designer it beats per-state calibration (22.2% vs 5.6% at ρ = 0.4) but not the blind scheme.
