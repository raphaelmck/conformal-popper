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


# ---------------------------------------------------------------------------
# Step 3: conditional (PAC) guarantee and shared-run evaluation
# ---------------------------------------------------------------------------
from statistics import NormalDist  # noqa: E402

N_GRID = [20, 50, 100, 200, 500]
DELTA_GRID = [0.01, 0.05, 0.1, 0.2]
GAMMA_GRID = [0.01, 0.05, 0.1]


# 1. binom_sf vs brute force
@pytest.mark.parametrize(
    "k,n,p", [(1, 1, 0.3), (3, 10, 0.5), (7, 10, 0.9), (0, 5, 0.2), (15, 40, 0.37), (38, 40, 0.95)]
)
def test_binom_sf_brute_force(k, n, p):
    exact = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(max(k, 0), n + 1))
    assert abs(tp.binom_sf(k, n, p) - exact) < 1e-12


@pytest.mark.parametrize("k", [2501, 2600, 2700])
def test_binom_sf_large_n_is_accurate(k):
    # Exact value for Bin(5000, 1/2) by integer arithmetic. lgamma rounding at n = 5000 limits
    # accuracy to ~1e-12 relative, so compare at 1e-10.
    from fractions import Fraction

    n = 5000
    exact = float(Fraction(sum(math.comb(n, i) for i in range(k, n + 1)), 2**n))
    assert abs(tp.binom_sf(k, n, 0.5) / exact - 1.0) < 1e-10


# 2. binom_sf edges
def test_binom_sf_edges():
    assert tp.binom_sf(0, 10, 0.3) == 1.0
    assert tp.binom_sf(-2, 10, 0.3) == 1.0
    assert tp.binom_sf(11, 10, 0.3) == 0.0
    assert tp.binom_sf(1, 10, 0.0) == 0.0
    assert tp.binom_sf(10, 10, 1.0) == 1.0
    assert tp.prob_miss_exceeds(0.05, 101, 100) == 0.0


# 3. Known pac_k values
@pytest.mark.parametrize(
    "delta,gamma,n,k", [(0.05, 0.10, 100, 99), (0.10, 0.05, 100, 96), (0.05, 0.05, 1000, 962),
                        (0.01, 0.10, 100, 101)]
)
def test_pac_k_known(delta, gamma, n, k):
    assert tp.pac_k(delta, gamma, n) == k


# 4. LTT equivalence and 5. PAC is stricter than marginal
@pytest.mark.parametrize("n", N_GRID)
def test_pac_equals_ltt_and_is_stricter(n):
    for delta in DELTA_GRID:
        for gamma in GAMMA_GRID:
            k = tp.pac_k(delta, gamma, n)
            assert k == tp.ltt_k(delta, gamma, n), (n, delta, gamma)
            assert k >= tp.conformal_k(delta, n), (n, delta, gamma)


# 6. Exceedance probability by simulation
@pytest.mark.parametrize("method", ["marginal", "pac"])
def test_exceedance_probability_by_simulation(method):
    n, delta, gamma, n_sets = 50, 0.1, 0.1, 20_000
    k = tp.conformal_k(delta, n) if method == "marginal" else tp.pac_k(delta, gamma, n)
    cal = tp.draw_calibration(np.random.default_rng(20), SimConfig(n_runs=n_sets, n_cal=n))
    thr = tp.conformal_threshold(cal, delta) if method == "marginal" else tp.pac_threshold(cal, delta, gamma)
    exceed = tp.realized_miss(thr) > delta
    assert_close_prob(exceed, tp.prob_miss_exceeds(delta, k, n))


# 7. realized_miss
@pytest.mark.parametrize("s", [0.0, 0.7])
def test_realized_miss(s):
    assert tp.realized_miss(np.inf, s) == 0.0
    assert abs(tp.realized_miss(NormalDist().inv_cdf(0.95) + s, s) - 0.05) < 1e-9
    out = tp.realized_miss(np.array([np.inf, 0.0 + s]), s)
    assert out.shape == (2,) and out[0] == 0.0 and abs(out[1] - 0.5) < 1e-12


# 8. draw_runs matches simulate_world
@pytest.mark.parametrize("h_true", [False, True])
def test_draw_runs_matches_simulate_world(h_true):
    cfg = SimConfig(n_runs=3_000)
    sim = tp.simulate_world(np.random.default_rng(21), cfg, h_true, [0.05])
    runs = tp.draw_runs(np.random.default_rng(21), cfg, h_true)
    none, oracle = tp.evaluate_threshold(runs, -np.inf, cfg), tp.evaluate_oracle(runs, cfg)
    for got, want in [(none, sim["no checker"]), (oracle, sim["oracle"])]:
        for key in ["validation_rate", "validation_se", "P(acc|viol)", "P(acc|valid)", "mean_accepted"]:
            assert got[key] == want[key], key


# 9. Bayes consistency of P(viol | acc)
@pytest.mark.parametrize("threshold", [-np.inf, 0.5, 1.645])
def test_precision_bayes_consistency(threshold):
    cfg = SimConfig(n_runs=3_000)
    runs = tp.draw_runs(np.random.default_rng(22), cfg, h_true=False)
    r = tp.evaluate_threshold(runs, threshold, cfg)
    pi_hat = runs.violating.mean()
    a_v, a_ok = r["P(acc|viol)"], r["P(acc|valid)"]
    assert abs(r["P(viol|acc)"] - a_v * pi_hat / (a_v * pi_hat + a_ok * (1 - pi_hat))) < 1e-12


def test_evaluate_threshold_nothing_accepted():
    cfg = SimConfig(n_runs=500)
    r = tp.evaluate_threshold(tp.draw_runs(np.random.default_rng(23), cfg, False), np.inf, cfg)
    assert r["validation_rate"] == 0.0 and math.isnan(r["P(viol|acc)"]) and r["mean_accepted"] == 0.0


# ---------------------------------------------------------------------------
# Step 4: capped e-values and certified end-to-end bound
# ---------------------------------------------------------------------------


# 1. capped_valid_mean
@pytest.mark.parametrize("c", [1, 2, 5, 20])
def test_capped_valid_mean_half(c):
    assert abs(tp.capped_valid_mean(c, 0.5) - (1 - 1 / (4 * c))) < 1e-15


@pytest.mark.parametrize("kappa", [0.3, 0.5, 0.7])
def test_capped_valid_mean_monte_carlo(kappa):
    p = 1.0 - np.random.default_rng(30).random(400_000)
    e = np.minimum(kappa * p ** (kappa - 1), 3.0)
    assert abs(e.mean() - tp.capped_valid_mean(3.0, kappa)) <= Z * e.std() / math.sqrt(e.size)


def test_capped_valid_mean_edges():
    assert tp.capped_valid_mean(np.inf, 0.5) == 1.0
    assert tp.capped_valid_mean(0.4, 0.5) == 0.4


# 2. beta_factor
def test_beta_factor():
    for d in [0.0, 0.01, 0.05, 0.2, 1.0]:
        for c in [0.5, 1.0, 2.0, 5.0, 20.0]:
            assert tp.beta_factor(d, c, 0.5, tight=True) <= tp.beta_factor(d, c, 0.5, tight=False) + 1e-15
    assert tp.beta_factor(0.0, np.inf, 0.5, tight=False) == 1.0
    assert tp.beta_factor(0.0, 5.0, 0.5, tight=True) == tp.capped_valid_mean(5.0, 0.5)
    assert tp.beta_factor(0.0, np.inf, 0.5, tight=True) == 1.0
    assert tp.beta_factor(0.1, np.inf, 0.5, tight=True) == np.inf


# 3. clopper_pearson_upper
def test_clopper_pearson_known_and_edges():
    assert abs(tp.clopper_pearson_upper(0, 10, 0.05) - (1 - 0.05 ** (1 / 10))) < 1e-8
    assert abs(tp.clopper_pearson_upper(0, 10, 0.05) - 0.258866) < 1e-6
    for x, n, g in [(0, 10, 0.05), (3, 20, 0.1), (12, 500, 0.02), (40, 50, 0.3)]:
        u = tp.clopper_pearson_upper(x, n, g)
        assert abs((1 - tp.binom_sf(x + 1, n, u)) - g) < 1e-8
    assert tp.clopper_pearson_upper(0, 0, 0.05) == 1.0
    assert tp.clopper_pearson_upper(7, 7, 0.05) == 1.0


# 4. Clopper-Pearson coverage
def test_clopper_pearson_coverage():
    n, q, gamma, reps = 50, 0.1, 0.1, 20_000
    xs = np.random.default_rng(31).binomial(n, q, size=reps)
    upper = {x: tp.clopper_pearson_upper(int(x), n, gamma) for x in np.unique(xs)}
    miss = np.array([upper[x] < q for x in xs])
    assert miss.mean() <= gamma + Z * binom_se(gamma, reps)


# 5. No cap reduces to the old rule
@pytest.mark.parametrize("threshold", [-np.inf, 1.645])
def test_uncapped_reduces_to_validate(threshold):
    cfg = SimConfig(n_runs=3_000)
    runs = tp.draw_runs(np.random.default_rng(32), cfg, h_true=True)
    acc = runs.scores > threshold
    np.testing.assert_array_equal(
        tp.validate_capped(runs.log_e, acc, np.inf, 1.0, cfg.alpha), tp.validate(runs.p, acc, cfg)
    )
    a = tp.evaluate_capped(runs, threshold, np.inf, 1.0, cfg.alpha, cfg)
    b = tp.evaluate_threshold(runs, threshold, cfg)
    assert a == b


# 6. Fixed rule is never more powerful than the running rule when beta >= 1
def test_fixed_rule_subset_of_running():
    cfg = SimConfig(n_runs=5_000)
    runs = tp.draw_runs(np.random.default_rng(33), cfg, h_true=True)
    acc = runs.scores > 0.5
    for cap in [2.0, 5.0, np.inf]:
        for beta in [1.0, 1.05, 1.3]:
            run = tp.validate_capped(runs.log_e, acc, cap, beta, 0.08, "running")
            fix = tp.validate_capped(runs.log_e, acc, cap, beta, 0.08, "fixed")
            assert not (fix & ~run).any()
    with pytest.raises(ValueError):
        tp.validate_capped(runs.log_e, acc, 5.0, 0.95, 0.08, "fixed")


# 7. Validity by simulation with the true q
@pytest.mark.parametrize("threshold", [tp.reference_r0(0.05), 0.0])
@pytest.mark.parametrize("cap", [3.0, 10.0])
@pytest.mark.parametrize("tight", [True, False])
def test_capped_rule_validity(threshold, cap, tight):
    cfg, alpha_in = SimConfig(n_runs=20_000), 0.1
    runs = tp.draw_runs(np.random.default_rng(34), cfg, h_true=False)
    beta = tp.beta_factor(tp.true_precision(threshold, cfg), cap, cfg.kappa, tight)
    r = tp.evaluate_capped(runs, threshold, cap, beta, alpha_in, cfg)
    assert r["validation_rate"] <= alpha_in + Z * binom_se(alpha_in, cfg.n_runs)


# 8. true_precision matches simulation
@pytest.mark.parametrize("threshold", [0.0, 1.645])
def test_true_precision_matches_simulation(threshold):
    cfg = SimConfig(n_runs=20_000)
    runs = tp.draw_runs(np.random.default_rng(35), cfg, h_true=False)
    r = tp.evaluate_threshold(runs, threshold, cfg)
    q = tp.true_precision(threshold, cfg)
    n_acc = int((runs.scores > threshold).sum())  # fixed threshold: accepts are independent
    assert abs(r["P(viol|acc)"] - q) <= Z * binom_se(q, n_acc)
    assert abs(tp.true_precision(0.0, SimConfig(pi=0.2, mu_valid=2.0)) - 0.2 * 0.5 / (0.2 * 0.5 + 0.8 * 0.9772498680518208)) < 1e-12


# 9. precision_upper_bound coverage
def test_precision_upper_bound_coverage():
    cfg, threshold, gamma_q, n_mix, n_sets = SimConfig(), 1.645, 0.1, 500, 2_000
    q = tp.true_precision(threshold, cfg)
    rng = np.random.default_rng(36)
    below = []
    for _ in range(n_sets):
        viol, scores = tp.draw_mixed_calibration(rng, cfg, n_mix)
        below.append(tp.precision_upper_bound(viol, scores, threshold, gamma_q)["delta_prime"] < q)
    assert np.mean(below) <= gamma_q + Z * binom_se(gamma_q, n_sets)


def test_draw_mixed_calibration_and_empty_bound():
    cfg = SimConfig(score_shift=0.4)
    viol, scores = tp.draw_mixed_calibration(np.random.default_rng(37), cfg, 50_000)
    assert viol.shape == scores.shape == (50_000,) and viol.dtype == bool
    assert_close_prob(viol, cfg.pi)
    assert abs(scores[viol].mean() - 0.4) <= Z / math.sqrt(viol.sum())
    assert abs(scores[~viol].mean() - 2.4) <= Z / math.sqrt((~viol).sum())
    out = tp.precision_upper_bound(viol, scores, np.inf, 0.05)
    assert out == {"delta_prime": 1.0, "n_acc": 0, "x": 0}
