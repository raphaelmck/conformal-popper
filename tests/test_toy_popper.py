"""Unit tests for toy_popper. Monte Carlo checks use fixed seeds and ~4 SE tolerances."""

import inspect
import math

import numpy as np
import pytest

import toy_popper as tp
from toy_popper import SimConfig

Z = 4.0  # tolerance in standard errors


def binom_se(p, n):
    return math.sqrt(p * (1 - p) / n)


def assert_close_prob(observed_mask, expected):
    n = observed_mask.size
    assert abs(observed_mask.mean() - expected) <= Z * binom_se(expected, n)


# 1. Valid p-values under H0 are uniform
def test_valid_p_uniform_under_h0():
    cfg = SimConfig(n_runs=10_000)
    rng = np.random.default_rng(1)
    violating = np.zeros((cfg.n_runs, cfg.n_proposals), dtype=bool)
    p = tp.draw_p_values(rng, violating, cfg, h_true=False)
    assert p.shape == violating.shape
    assert np.all((p > 0) & (p <= 1))
    n = p.size
    assert abs(p.mean() - 0.5) <= Z * math.sqrt(1 / 12 / n)
    assert_close_prob(p <= 0.1, 0.1)


# 2. Violating proposals: P(p <= t) = t ** a_viol, in both worlds
@pytest.mark.parametrize("h_true", [False, True])
@pytest.mark.parametrize("t", [0.01, 0.1])
def test_violating_beta_cdf(h_true, t):
    cfg = SimConfig(n_runs=10_000)
    rng = np.random.default_rng(2)
    violating = np.ones((cfg.n_runs, cfg.n_proposals), dtype=bool)
    p = tp.draw_p_values(rng, violating, cfg, h_true=h_true)
    assert_close_prob(p <= t, t**cfg.a_viol)


# 3. H-true valid p-values: mixture f * Uniform + (1 - f) * Beta(b_valid, 1)
def test_h_true_valid_mixture():
    cfg = SimConfig(n_runs=20_000)
    rng = np.random.default_rng(3)
    violating = np.zeros((cfg.n_runs, cfg.n_proposals), dtype=bool)
    p = tp.draw_p_values(rng, violating, cfg, h_true=True)
    f, b = cfg.frac_uninformative, cfg.b_valid

    # Mixture CDF at several points
    for t in [0.001, 0.01, 0.1, 0.5, 0.9]:
        assert_close_prob(p <= t, f * t + (1 - f) * t**b)

    # Recover the uninformative fraction from the CDF at t: F(t) = f t + (1 - f) t^b
    t = 0.1
    F_hat = (p <= t).mean()
    f_hat = (t**b - F_hat) / (t**b - t)
    f_se = binom_se(f * t + (1 - f) * t**b, p.size) / (t**b - t)
    assert abs(f_hat - f) <= Z * f_se


# 4. Scores ignore the world
def test_scores_ignore_world():
    params = list(inspect.signature(tp.draw_scores).parameters)
    assert params == ["rng", "violating", "cfg"]

    cfg = SimConfig(n_runs=5_000)
    violating = tp.draw_violating(np.random.default_rng(4), cfg)
    s1 = tp.draw_scores(np.random.default_rng(40), violating, cfg)
    s2 = tp.draw_scores(np.random.default_rng(40), violating.copy(), cfg)
    np.testing.assert_array_equal(s1, s2)

    for mask, mu in [(violating, 0.0), (~violating, cfg.mu_valid)]:
        assert abs(s1[mask].mean() - mu) <= Z / math.sqrt(mask.sum())


# 5. Crossing logic, deterministic
def test_single_accepted_crossing():
    cfg = SimConfig(kappa=0.5, alpha=0.1)
    acc = np.ones((1, 1), dtype=bool)
    assert tp.validate(np.array([[0.002]]), acc, cfg)[0]  # e ≈ 11.2
    assert not tp.validate(np.array([[0.003]]), acc, cfg)[0]  # e ≈ 9.1


# 6. Ever-crosses rule
def test_ever_crosses():
    cfg = SimConfig(kappa=0.5, alpha=0.1)
    p = np.array([[0.002, 1.0]])
    acc = np.ones_like(p, dtype=bool)
    # Final product 11.2 * 0.5 = 5.6 < 10, but the run already crossed at round 1
    assert 0.5 / math.sqrt(0.002) * 0.5 < 10
    validated, rnd = tp.validate(p, acc, cfg, return_round=True)
    assert validated[0]
    assert rnd[0] == 1


def test_round_is_minus_one_when_never():
    cfg = SimConfig(kappa=0.5, alpha=0.1)
    p = np.array([[0.5, 0.5], [0.9, 0.002]])
    acc = np.ones_like(p, dtype=bool)
    validated, rnd = tp.validate(p, acc, cfg, return_round=True)
    np.testing.assert_array_equal(validated, [False, False])  # 0.5/sqrt(.9)*11.2 ≈ 5.9
    np.testing.assert_array_equal(rnd, [-1, -1])


# 7. Nothing accepted never validates
def test_nothing_accepted_never_validates():
    cfg = SimConfig(kappa=0.5, alpha=0.1)
    p = np.full((3, 5), 1e-12)
    validated, rnd = tp.validate(p, np.zeros_like(p, dtype=bool), cfg, return_round=True)
    assert not validated.any()
    assert np.all(rnd == -1)


# 8. conformal_k values for n_cal = 100
@pytest.mark.parametrize(
    "delta,k", [(0.20, 81), (0.10, 91), (0.05, 96), (0.02, 99), (0.01, 100), (0.005, 101)]
)
def test_conformal_k(delta, k):
    assert tp.conformal_k(delta, 100) == k


def test_conformal_threshold():
    cal = np.sort(np.random.default_rng(8).normal(size=(4, 100)), axis=1)
    np.testing.assert_array_equal(tp.conformal_threshold(cal, 0.05), cal[:, 95])
    assert np.all(np.isinf(tp.conformal_threshold(cal, 0.005)))


# 9. Marginal miss rate with fresh calibration per run
def test_marginal_miss_rate():
    cfg = SimConfig(n_runs=20_000)
    delta = 0.05
    rng = np.random.default_rng(9)
    violating = np.ones((cfg.n_runs, cfg.n_proposals), dtype=bool)
    scores = tp.draw_scores(rng, violating, cfg)
    lam = tp.conformal_threshold(tp.draw_calibration(rng, cfg), delta)
    per_run = (scores > lam[:, None]).mean(axis=1)  # runs are independent; proposals are not
    m, se = tp.rate(per_run)
    k = tp.conformal_k(delta, cfg.n_cal)
    expected = (cfg.n_cal + 1 - k) / (cfg.n_cal + 1)
    assert abs(m - expected) <= Z * se


# 10. Reproducibility
def test_simulate_world_reproducible():
    cfg = SimConfig(n_runs=2_000)
    deltas = [0.2, 0.05]
    for h_true in (False, True):
        a = tp.simulate_world(np.random.default_rng(10), cfg, h_true, deltas)
        b = tp.simulate_world(np.random.default_rng(10), cfg, h_true, deltas)
        assert a.keys() == b.keys()
        assert set(a) == {"no checker", "oracle", "conformal δ=0.2", "conformal δ=0.05"}
        for method in a:
            assert a[method].keys() == b[method].keys()
            for key in a[method]:
                np.testing.assert_equal(a[method][key], b[method][key])


def test_simulate_world_basic_invariants():
    cfg = SimConfig(n_runs=2_000)
    res = tp.simulate_world(np.random.default_rng(11), cfg, True, [0.1])
    assert res["no checker"]["P(acc|viol)"] == 1.0
    assert res["no checker"]["P(acc|valid)"] == 1.0
    assert res["oracle"]["P(acc|viol)"] == 0.0
    assert res["oracle"]["P(acc|valid)"] == 1.0
    assert res["no checker"]["mean_accepted"] == cfg.n_proposals


# ---------------------------------------------------------------------------
# Step 2: score shift and fixed-threshold baseline
# ---------------------------------------------------------------------------
from dataclasses import replace  # noqa: E402


def _assert_results_equal(a, b, methods=None):
    methods = a.keys() if methods is None else methods
    for method in methods:
        assert a[method].keys() == b[method].keys()
        for key in a[method]:
            np.testing.assert_equal(a[method][key], b[method][key])


# 1. Defaults unchanged
def test_default_shift_is_zero_and_identical():
    assert SimConfig().score_shift == 0.0
    for h_true in (False, True):
        a = tp.simulate_world(np.random.default_rng(12), SimConfig(n_runs=2_000), h_true, [0.05])
        b = tp.simulate_world(
            np.random.default_rng(12), SimConfig(n_runs=2_000, score_shift=0.0), h_true, [0.05]
        )
        assert a.keys() == b.keys()
        _assert_results_equal(a, b)


# 2. Shift is a pure location change
@pytest.mark.parametrize("s", [-1.0, 0.5, 1.3])
def test_shift_is_location_change(s):
    cfg0 = SimConfig(n_runs=1_000)
    cfg_s = replace(cfg0, score_shift=s)
    violating = tp.draw_violating(np.random.default_rng(13), cfg0)

    s0 = tp.draw_scores(np.random.default_rng(14), violating, cfg0)
    ss = tp.draw_scores(np.random.default_rng(14), violating, cfg_s)
    assert np.allclose(ss, s0 + s)

    c0 = tp.draw_calibration(np.random.default_rng(15), cfg0)
    cs = tp.draw_calibration(np.random.default_rng(15), cfg_s)
    assert np.allclose(cs, c0 + s)


# 3. Conformal shift invariance
def test_conformal_shift_invariance():
    cfg0 = SimConfig(n_runs=20_000)
    cfg_s = replace(cfg0, score_shift=1.3)
    violating = tp.draw_violating(np.random.default_rng(16), cfg0)

    def accepted(cfg):
        rng = np.random.default_rng(17)
        scores = tp.draw_scores(rng, violating, cfg)
        lam = tp.conformal_threshold(tp.draw_calibration(rng, cfg), 0.05)
        return scores > lam[:, None]

    assert (accepted(cfg0) != accepted(cfg_s)).mean() < 1e-5


# 4. Fixed-threshold miss rate
@pytest.mark.parametrize("s", [0.0, 0.5])
def test_fixed_threshold_miss_rate(s):
    cfg = SimConfig(n_runs=20_000, score_shift=s)
    r0 = tp.reference_r0(0.05)
    violating = np.ones((cfg.n_runs, cfg.n_proposals), dtype=bool)
    scores = tp.draw_scores(np.random.default_rng(18), violating, cfg)
    # A fixed threshold makes accept decisions independent across proposals: binomial SE
    assert_close_prob(tp.fixed_threshold_accept(scores, r0), tp.fixed_miss_theory(r0, s))


def test_fixed_threshold_accept_is_strict():
    np.testing.assert_array_equal(
        tp.fixed_threshold_accept(np.array([[1.0, 1.5, 2.0]]), 1.5), [[False, False, True]]
    )


# 5. reference_r0
def test_reference_r0():
    assert abs(tp.reference_r0(0.05) - 1.6448536) < 1e-6
    assert abs(tp.fixed_miss_theory(tp.reference_r0(0.05), 0.0) - 0.05) < 1e-12


# 6. No extra randomness from fixed thresholds
def test_fixed_thresholds_consume_no_randomness():
    cfg = SimConfig(n_runs=2_000, score_shift=0.7)
    r0 = tp.reference_r0(0.05)
    for h_true in (False, True):
        a = tp.simulate_world(np.random.default_rng(19), cfg, h_true, [0.2, 0.05])
        b = tp.simulate_world(
            np.random.default_rng(19), cfg, h_true, [0.2, 0.05], fixed_thresholds=[r0]
        )
        assert set(b) - set(a) == {"fixed r0=1.645"}
        _assert_results_equal(a, b)
        assert b["fixed r0=1.645"]["r0"] == r0
