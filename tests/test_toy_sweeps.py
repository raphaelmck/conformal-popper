"""Tests for the step-6 sweep drivers in toy_sweeps.py."""

import math

import numpy as np
import pandas as pd
import pytest

import toy_popper as tp
import toy_sweeps as ts
from toy_popper import AdaptConfig, SimConfig

NB05_GRID = (0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035)


def test_static_baseline_matches_notebook_05():
    # Notebook 05 (200 draws x 20,000 runs): uncapped marginal 7.49% / 68.0%, capped c = 5 0.70% / 35.6%.
    # 200 draws here too: with 30, the seed-to-seed SD of the power estimates (1.0-1.5 pp) is as
    # large as the 1.5 pp tolerance.
    s = ts.StaticSweepSettings(n_sets=200, runs_per_set=10_000)
    df = ts.run_static_config(SimConfig(), s, seed=0)
    unc = df[df.method == "uncapped marginal"]
    cap = df[(df.method == "capped CP") & (df.c == 5)]
    for got, want in [(unc.type_I.mean(), 0.0749), (unc.power.mean(), 0.680),
                      (cap.type_I.mean(), 0.0070), (cap.power.mean(), 0.356)]:
        assert abs(got - want) <= 0.015, (got, want)


def test_adaptive_baseline_matches_notebook_06():
    # Notebook 06 at rho = 0.4: per-state capped power 5.6%, static capped Type-I 6.25%.
    df = ts.run_adaptive_config(SimConfig(), AdaptConfig(rho=0.4), ts.AdaptiveSweepSettings(), seed=0)
    per_state = df[(df.scheme == "per state") & (df.method == "capped")].power.mean()
    static = df[(df.scheme == "static") & (df.method == "capped")].type_I.mean()
    assert abs(per_state - 0.056) <= 0.02, per_state
    assert abs(static - 0.0625) <= 0.02, static


@pytest.mark.parametrize("grid", [NB05_GRID, ts.StaticSweepSettings().delta_u_grid])
def test_union_bound_frontier_matches_notebook_05(grid):
    s = ts.StaticSweepSettings(delta_u_grid=grid)
    fr = ts.union_bound_frontier([100, 1000, 2000, 5000], [20], s).set_index("n_cal")
    assert not fr.loc[100, "feasible"] and not fr.loc[1000, "feasible"]
    assert fr.loc[2000, "feasible"] and fr.loc[5000, "feasible"]
    assert [d["delta_U"] for d in ts.union_bound_designs(2000, 20, s)] == [0.002, 0.0025, 0.003, 0.0035]
    assert [d["delta_U"] for d in ts.union_bound_designs(5000, 20, s)] == list(NB05_GRID)


def test_min_feasible_n_cal_decreases_with_M_and_is_exact():
    s = ts.StaticSweepSettings()
    mins = [ts.min_feasible_n_cal(M, s) for M in (40, 30, 20, 15, 10, 5)]
    ns = [n for n, _ in mins]
    assert all(a > b for a, b in zip(ns, ns[1:])), ns
    for n, d in mins:  # n is the exact boundary of pac_k(d, gamma_u, n) <= n
        assert tp.pac_k(d, s.gamma_u, n) <= n
        assert tp.pac_k(d, s.gamma_u, n - 1) > n - 1
    fr = ts.union_bound_frontier([n for n, _ in mins], [20], s).set_index("n_cal")
    assert fr.loc[mins[2][0], "feasible"] and fr.loc[mins[2][0], "min_n_cal"] == mins[2][0]


def test_static_and_adaptive_are_deterministic():
    s = ts.StaticSweepSettings(n_sets=3, runs_per_set=2_000, n_sets_u=2)
    cfg = SimConfig(n_cal=3000, n_proposals=10)  # a configuration with feasible union-bound designs
    pd.testing.assert_frame_equal(ts.run_static_config(cfg, s, seed=[7, 1]), ts.run_static_config(cfg, s, seed=[7, 1]))
    u1, u2 = ts.run_union_bound(cfg, s, seed=[7, 1]), ts.run_union_bound(cfg, s, seed=[7, 1])
    assert len(u1) > 0
    pd.testing.assert_frame_equal(u1, u2)
    a = ts.AdaptiveSweepSettings(n_sets=2, runs_per_set=2_000, n_pilot=200)
    pd.testing.assert_frame_equal(ts.run_adaptive_config(SimConfig(), AdaptConfig(rho=0.4), a, seed=3),
                                  ts.run_adaptive_config(SimConfig(), AdaptConfig(rho=0.4), a, seed=3))


@pytest.mark.parametrize("n_cal,ratio", [(40, 5), (100, 5), (60, 3)])
def test_mixed_set_scales_with_n_cal(n_cal, ratio):
    s = ts.StaticSweepSettings(n_sets=3, runs_per_set=500, n_mix_ratio=ratio)
    cfg = SimConfig(n_cal=n_cal)
    cal = ts.static_calibration(cfg, s, seed=1)
    assert cal["n_mix"] == ratio * n_cal
    assert all(v.shape == (ratio * n_cal,) and x.shape == (ratio * n_cal,) for v, x in cal["mixed"])
    assert (ts.run_static_config(cfg, s, seed=1)["n_mix"] == ratio * n_cal).all()


def test_static_rows_and_methods():
    s = ts.StaticSweepSettings(n_sets=4, runs_per_set=1_000)
    df = ts.run_static_config(SimConfig(), s, seed=2)
    assert set(df.method) == set(ts.STATIC_METHODS)
    assert len(df) == 2 + s.n_sets * (2 + len(s.caps) + 1)
    assert (df[df.method.isin(["no checker", "oracle"])].draw == -1).all()
    # the capped rows share the marginal threshold, its exact miss rate and its delta'
    j0 = df[df.draw == 0]
    assert j0[j0.method == "capped CP"].threshold.nunique() == 1
    assert j0[j0.method == "capped CP"].threshold.iloc[0] == j0[j0.method == "uncapped marginal"].threshold.iloc[0]


def test_run_union_bound_empty_when_infeasible():
    df = ts.run_union_bound(SimConfig(), ts.StaticSweepSettings(n_sets_u=2, runs_per_set=500), seed=0)
    assert df.empty and list(df.columns) == ["delta_U", "alpha_in", "k", "draw", "threshold", "type_I", "power"]


def test_adaptive_oracle_accepts_exactly_valid():
    cfg = SimConfig()
    noise = tp.draw_adaptive_noise(np.random.default_rng(5), 2_000, cfg.n_proposals)
    runs = ts.run_adaptive_oracle(noise, cfg, False, AdaptConfig(rho=0.4, eta=0.03))
    assert np.array_equal(runs.accepted, ~runs.violating)
    assert np.array_equal(runs.state[:, 1:], np.cumsum(runs.violating, axis=1)[:, :-1])
    # without persistence, rejections cannot change which proposals are violating
    r0 = ts.run_adaptive_oracle(noise, cfg, False, AdaptConfig())
    r8 = ts.run_adaptive_oracle(noise, cfg, False, AdaptConfig(rho=0.8))
    assert np.array_equal(r0.violating, r8.violating) and np.array_equal(r0.p, r8.p)


def test_adaptive_blind_independent_of_adaptation_and_cap_check():
    a = ts.AdaptiveSweepSettings(n_sets=2, runs_per_set=2_000, n_pilot=200)
    cols = ["type_I", "power", "miss", "q", "void"]

    def blind(adapt):
        df = ts.run_adaptive_config(SimConfig(), adapt, a, seed=4)
        return df[df.scheme == "blind"][cols].reset_index(drop=True)

    pd.testing.assert_frame_equal(blind(AdaptConfig()), blind(AdaptConfig(rho=0.8)))
    pd.testing.assert_frame_equal(blind(AdaptConfig()), blind(AdaptConfig(eta=0.06)))
    with pytest.raises(ValueError):
        ts.run_adaptive_config(SimConfig(), AdaptConfig(adapt_cap=3), a, seed=4)


def test_certificate_void_matches_definition():
    cfg = SimConfig()
    pol = tp.static_policy(1.645, cfg.n_proposals, 6)
    q0 = tp.true_precision(1.645, cfg)
    assert not ts.certificate_void(cfg, AdaptConfig(), pol, q0 + 1e-9)
    assert ts.certificate_void(cfg, AdaptConfig(), pol, q0 - 1e-9)
    # with inflation, q rises with the state, so a bound at the state-0 q is void
    assert ts.certificate_void(cfg, AdaptConfig(rho=0.4), pol, q0 + 1e-9)
    assert not ts.certificate_void(cfg, AdaptConfig(rho=0.4, blind=True), pol, q0 + 1e-9)
    assert math.isclose(tp.true_precision_state(1.645, cfg, AdaptConfig(), 3), q0)
