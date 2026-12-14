"""Toy model of POPPER-style sequential falsification with a conformally calibrated checker.

Each of ``n_runs`` independent runs tests ``M = n_proposals`` sub-hypotheses in order. A
proposal is *violating* (its sub-null does not contain the main null, H0 ⊄ h_i^0) independently
with probability ``pi``. In the world where the main null H0 is true, valid proposals have
Uniform(0, 1) p-values and violating ones have Beta(a_viol, 1) p-values (small even though H0
holds). In the world where the alternative H is true, violating proposals keep the same
Beta(a_viol, 1) p-values, while valid proposals are uninformative (Uniform(0, 1)) with
probability ``frac_uninformative`` and otherwise Beta(b_valid, 1). A checker sees a relevance
score that depends only on validity, never on the world: valid R ~ N(mu_valid, 1), violating
R ~ N(0, 1). The conformal checker accepts a proposal iff R exceeds the k-th order statistic of
a fresh per-run calibration set of ``n_cal`` violating scores. A location shift ``score_shift``
moves every score (valid, violating and calibration) to model a checker whose score scale is
more or less generous; the conformal threshold is invariant to it, while POPPER's original
baseline, a fixed hand-set threshold ``r0`` (accept iff R > r0), is not. Each accepted proposal turns its
p-value into an e-value e = kappa * p**(kappa - 1); discarded proposals contribute e = 1. A run
validates if the running product of e-values ever reaches 1 / alpha, even if it later drops.

Guarantees. With a fresh calibration set per run, the conformal rank
``k = ceil((1 - delta)(n_cal + 1))`` bounds the miss rate P(accept | violating) by ``delta``
*marginally*, i.e. on average over calibration sets. For one fixed calibration set the realized
miss rate m is random, with exact distribution Beta(n_cal - k + 1, k) for continuous scores, and
exceeds ``delta`` for nearly half of calibration sets. The PAC (training-conditional) rank
``pac_k`` instead guarantees P_cal(m > delta) <= gamma; it coincides with learn-then-test using
binomial p-values and fixed-sequence testing (``ltt_k``). ``draw_runs`` and
``evaluate_threshold`` evaluate one scalar threshold on a shared set of runs, as when a single
calibration set is reused in practice.

Certified end-to-end bound. The union bound alpha + M * delta on false validation is valid but
vacuous at realistic sizes. Instead, cap each accepted e-value at c and use an upper bound
delta' on q = P(violating | accepted). Under H0 a capped valid e-value has mean at most
mu_c = ``capped_valid_mean(c, kappa)`` and a capped violating one at most c, so each accepted
test multiplies the evidence by at most beta = (1 - delta') mu_c + delta' c in expectation
(``beta_factor``). Rejecting when the capped product reaches beta**N / alpha_in (N = accepted
so far; ``validate_capped``) has Type-I error at most alpha_in by Ville's inequality, given
q <= delta'. A Clopper-Pearson bound on q from an independent mixed calibration set
(``precision_upper_bound``) fails with probability at most gamma_q, so the end-to-end Type-I
error is at most alpha_in + gamma_q. This assumes that, given validity, a test's p-value is
independent of its checker score (true in this model by construction).

Adaptive designer. Everything above assumes test-time proposals look like the calibration data.
In ``run_adaptive`` the designer instead reacts to the checker's rejections. With r_i the number
of proposals rejected before round i and r̄_i = min(r_i, adapt_cap), round i's proposal is
violating with probability min(1, pi + eta r̄_i) (*persistence*) and, if violating, has score
N(s + rho r̄_i, 1) (*score inflation*); valid scores and all p-value distributions are unchanged,
and rho = eta = 0 is the non-adaptive model. A *blind* designer cannot see rejections and adapts
as if r_i = 0. Inflation breaks the checker's miss rate; persistence leaves it intact but raises
q. A threshold policy is a table ``thr`` of shape (M, S): proposal i in stratum
min(r_i, S - 1) is accepted iff its score exceeds ``thr[i, stratum]``. Since history enters
round i only through r̄_i, a policy can be calibrated per round (``calibrate_by_round``,
sequentially, which bounds the round-averaged miss rate) or per state (``calibrate_by_state``),
with matching Clopper-Pearson bounds on q (``precision_bounds``) and per-proposal beta factors
for the capped rule (``beta_per_proposal``). ``evaluate_adaptive`` reports validation rates and
miss rate and q overall, by round and by state.

Trajectory-level calibration. Instead of labelling proposals, treat a whole run as a black box.
Its peak evidence ``S = max(0, max_n log E_n)`` (``run_statistic``, uncapped e-values) satisfies
``S >= log(tau)`` iff the run validates at rejection threshold ``tau``, so tuning ``tau`` is
tuning a threshold on ``S``. From ``n_traj`` calibration runs with H0 known to be true,
``trajectory_threshold`` sets ``t_hat = S_(k)`` (marginal ``conformal_k`` or PAC ``pac_k``) and
``trajectory_validate`` validates iff ``S > t_hat``; the strict inequality keeps the guarantee
valid despite the atom of ``S`` at 0. The guarantee needs only that calibration and deployment
null runs are exchangeable, so it holds for any checker fixed in advance (``checker_accept``,
including no checker) and for an adaptive designer if the calibration runs come from the same
adaptive system; the checker then affects only power.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

__all__ = [
    "SimConfig",
    "draw_violating",
    "draw_p_values",
    "draw_scores",
    "draw_calibration",
    "conformal_k",
    "conformal_threshold",
    "fixed_threshold_accept",
    "reference_r0",
    "fixed_miss_theory",
    "binom_sf",
    "prob_miss_exceeds",
    "pac_k",
    "ltt_k",
    "pac_threshold",
    "realized_miss",
    "capped_valid_mean",
    "beta_factor",
    "clopper_pearson_upper",
    "true_precision",
    "validate",
    "rate",
    "simulate_world",
    "Runs",
    "draw_runs",
    "evaluate_threshold",
    "evaluate_oracle",
    "draw_mixed_calibration",
    "precision_upper_bound",
    "validate_capped",
    "evaluate_capped",
    "AdaptConfig",
    "AdaptiveNoise",
    "draw_adaptive_noise",
    "static_policy",
    "round_policy",
    "state_policy",
    "AdaptiveRuns",
    "run_adaptive",
    "beta_per_proposal",
    "evaluate_adaptive",
    "calibrate_by_round",
    "calibrate_by_state",
    "calibrate_pooled",
    "precision_bounds",
    "true_precision_state",
    "run_statistic",
    "trajectory_threshold",
    "trajectory_validate",
    "checker_accept",
]


@dataclass(frozen=True)
class SimConfig:
    """Parameters of the toy model.

    Attributes:
        alpha: a run validates when the e-value product reaches ``1 / alpha``.
        n_runs: number of independent runs.
        n_proposals: proposals per run (M).
        pi: probability that a proposal is violating.
        kappa: p-to-e calibrator parameter, ``e = kappa * p**(kappa - 1)``.
        a_viol: violating proposals have ``p ~ Beta(a_viol, 1)`` in both worlds.
        b_valid: in the H-true world, informative valid proposals have ``p ~ Beta(b_valid, 1)``.
        frac_uninformative: in the H-true world, fraction of valid proposals with Uniform p.
        mu_valid: mean relevance score of valid proposals (violating mean is 0).
        n_cal: labelled violating proposals per calibration set.
        score_shift: location shift ``s`` added to every relevance score in a setting: valid
            ``N(mu_valid + s, 1)``, violating ``N(s, 1)``, calibration ``N(s, 1)``.
    """

    alpha: float = 0.1
    n_runs: int = 100_000
    n_proposals: int = 20  # M
    pi: float = 0.2  # P(proposal is violating)
    kappa: float = 0.5
    a_viol: float = 0.2  # violating p ~ Beta(a_viol, 1)
    b_valid: float = 0.4  # H-true informative valid p ~ Beta(b_valid, 1)
    frac_uninformative: float = 0.25
    mu_valid: float = 2.0
    n_cal: int = 100
    score_shift: float = 0.0


def _uniform(rng: np.random.Generator, shape) -> np.ndarray:
    """Uniform draws on (0, 1], so that log(u) is finite."""
    return 1.0 - rng.random(shape)


def draw_violating(rng: np.random.Generator, cfg: SimConfig) -> np.ndarray:
    """Draw which proposals are violating.

    Args:
        rng: numpy random generator.
        cfg: simulation config.

    Returns:
        bool array of shape ``(n_runs, n_proposals)``; True where the proposal is violating.
    """
    return rng.random((cfg.n_runs, cfg.n_proposals)) < cfg.pi


def draw_p_values(
    rng: np.random.Generator, violating: np.ndarray, cfg: SimConfig, h_true: bool
) -> np.ndarray:
    """Draw one p-value per proposal.

    Violating proposals get ``Beta(a_viol, 1)`` in both worlds. Valid proposals get
    ``Uniform(0, 1)`` when H0 is true; when H is true they are Uniform with probability
    ``frac_uninformative`` and ``Beta(b_valid, 1)`` otherwise. ``Beta(a, 1)`` is sampled
    as ``u ** (1 / a)`` with ``u`` uniform on (0, 1].

    Args:
        rng: numpy random generator.
        violating: bool array of shape ``(n_runs, M)``.
        cfg: simulation config.
        h_true: False for the H0-true world, True for the H-true world.

    Returns:
        float array of shape ``(n_runs, M)`` with values in (0, 1].
    """
    violating = np.asarray(violating, dtype=bool)
    u = _uniform(rng, violating.shape)
    if h_true:
        uninformative = rng.random(violating.shape) < cfg.frac_uninformative
        valid_p = np.where(uninformative, u, u ** (1.0 / cfg.b_valid))
    else:
        valid_p = u
    return np.where(violating, u ** (1.0 / cfg.a_viol), valid_p)


def draw_scores(rng: np.random.Generator, violating: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Draw relevance scores; they depend only on validity (and the shift), not on the world.

    Args:
        rng: numpy random generator.
        violating: bool array of shape ``(n_runs, M)``.
        cfg: simulation config.

    Returns:
        float array of shape ``(n_runs, M)``: ``N(mu_valid + s, 1)`` for valid proposals,
        ``N(s, 1)`` for violating ones, with ``s = cfg.score_shift``. The same generator state
        gives the same noise for any ``s``, so changing ``s`` is a pure location shift.
    """
    violating = np.asarray(violating, dtype=bool)
    s = cfg.score_shift
    return rng.normal(np.where(violating, 0.0 + s, cfg.mu_valid + s), 1.0)


def draw_calibration(rng: np.random.Generator, cfg: SimConfig) -> np.ndarray:
    """Draw one calibration set of labelled violating scores per run.

    Args:
        rng: numpy random generator.
        cfg: simulation config.

    Returns:
        float array of shape ``(n_runs, n_cal)`` of ``N(score_shift, 1)`` draws, each row
        sorted ascending.
    """
    return np.sort(rng.normal(0.0 + cfg.score_shift, 1.0, size=(cfg.n_runs, cfg.n_cal)), axis=1)


def conformal_k(delta: float, n_cal: int) -> int:
    """1-indexed rank of the calibration order statistic used as threshold.

    ``k = ceil((1 - delta) * (n_cal + 1))``, with a small tolerance so that floating-point
    error cannot push an exact integer up by one. May exceed ``n_cal``, in which case the
    threshold is infinite and nothing is accepted.

    Args:
        delta: target bound on P(accept | violating).
        n_cal: calibration set size.

    Returns:
        int rank k.
    """
    return math.ceil((1.0 - delta) * (n_cal + 1) - 1e-9)


def conformal_threshold(cal_sorted: np.ndarray, delta: float) -> np.ndarray:
    """Per-run conformal threshold ``lambda_hat = R_(k)``.

    Args:
        cal_sorted: float array of shape ``(n_runs, n_cal)``, rows sorted ascending.
        delta: target bound on P(accept | violating).

    Returns:
        float array of shape ``(n_runs,)``; ``inf`` everywhere when ``k > n_cal``.
    """
    return _threshold_at_rank(cal_sorted, conformal_k(delta, cal_sorted.shape[1]))


def _threshold_at_rank(cal_sorted: np.ndarray, k: int) -> np.ndarray:
    """Column ``k`` (1-indexed) of the sorted calibration scores, or ``inf`` if ``k > n_cal``."""
    n_runs, n_cal = cal_sorted.shape
    if k > n_cal:
        return np.full(n_runs, np.inf)
    return cal_sorted[:, k - 1].copy()


def fixed_threshold_accept(scores: np.ndarray, r0: float) -> np.ndarray:
    """POPPER-style fixed-threshold checker: accept iff the score exceeds ``r0`` (strict).

    Args:
        scores: float array of shape ``(n_runs, M)``.
        r0: hand-set threshold, held fixed across settings.

    Returns:
        bool array of shape ``(n_runs, M)``.
    """
    return np.asarray(scores) > r0


def reference_r0(target_miss: float) -> float:
    """Fixed threshold with miss rate ``target_miss`` at the reference setting ``s = 0``.

    Violating scores are ``N(0, 1)`` at ``s = 0``, so ``r0 = Phi^{-1}(1 - target_miss)``.

    Args:
        target_miss: desired P(accept | violating) at ``s = 0``.

    Returns:
        float threshold ``r0``.
    """
    return NormalDist().inv_cdf(1.0 - target_miss)


def fixed_miss_theory(r0: float, shift: float) -> float:
    """Theoretical miss rate of a fixed threshold at score shift ``s``: ``1 - Phi(r0 - s)``.

    Args:
        r0: fixed threshold.
        shift: score shift ``s``.

    Returns:
        float P(accept | violating).
    """
    return 1.0 - NormalDist().cdf(r0 - shift)


def _binom_log_pmf(i: int, n: int, p: float) -> float:
    """log P(X = i) for X ~ Bin(n, p), with 0 < p < 1."""
    return (
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        + i * math.log(p) + (n - i) * math.log1p(-p)
    )


def _binom_sum(lo: int, hi: int, n: int, p: float) -> float:
    """P(lo <= X <= hi) for X ~ Bin(n, p), with 0 < p < 1, summed in log space."""
    lo, hi = max(lo, 0), min(hi, n)
    if lo > hi:
        return 0.0
    logs = [_binom_log_pmf(i, n, p) for i in range(lo, hi + 1)]
    top = max(logs)
    return min(1.0, math.exp(top) * math.fsum(math.exp(x - top) for x in logs))


def _binom_cdf(m: int, n: int, p: float) -> float:
    """Lower tail P(X <= m) for X ~ Bin(n, p), summed directly (not as 1 - sf)."""
    if m < 0:
        return 0.0
    if m >= n:
        return 1.0
    if p <= 0.0:
        return 1.0  # X = 0 <= m
    if p >= 1.0:
        return 0.0  # X = n > m
    return _binom_sum(0, m, n, p)


def binom_sf(k: int, n: int, p: float) -> float:
    """Upper tail P(X >= k) for X ~ Bin(n, p).

    The pmf is computed in log space with ``math.lgamma`` and summed with log-sum-exp, so the
    result stays accurate for ``n`` in the thousands.

    Args:
        k: integer threshold.
        n: number of trials (>= 0).
        p: success probability in [0, 1].

    Returns:
        float in [0, 1]; 1.0 if ``k <= 0`` and 0.0 if ``k > n``.
    """
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0  # X = 0 < k
    if p >= 1.0:
        return 1.0  # X = n >= k
    return _binom_sum(k, n, n, p)


def prob_miss_exceeds(t: float, k: int, n_cal: int) -> float:
    """Probability over calibration sets that the threshold ``R_(k)`` has miss rate above ``t``.

    For continuous scores the realized miss rate is ``m ~ Beta(n_cal - k + 1, k)`` whatever the
    score distribution, and ``P(m > t) = P(Bin(n_cal, 1 - t) >= k)``.

    Args:
        t: miss-rate level.
        k: 1-indexed rank of the threshold in the calibration set.
        n_cal: calibration set size.

    Returns:
        float ``P(m > t)``; 0.0 when ``k > n_cal`` (infinite threshold, miss rate 0).
    """
    if k > n_cal:
        return 0.0
    return binom_sf(k, n_cal, 1.0 - t)


def pac_k(delta: float, gamma: float, n_cal: int) -> int:
    """PAC (training-conditional) rank: smallest k with ``P_cal(m > delta) <= gamma``.

    ``prob_miss_exceeds(delta, k, n_cal)`` decreases in ``k``, so a binary search finds it.

    Args:
        delta: miss-rate target.
        gamma: allowed probability, over calibration sets, of exceeding ``delta``.
        n_cal: calibration set size.

    Returns:
        int in ``1..n_cal``, or ``n_cal + 1`` (reject everything) if no rank qualifies.
    """
    lo, hi = 1, n_cal + 1  # answer lies in [lo, hi]; hi = n_cal + 1 always qualifies
    while lo < hi:
        mid = (lo + hi) // 2
        if prob_miss_exceeds(delta, mid, n_cal) <= gamma:
            hi = mid
        else:
            lo = mid + 1
    return lo


def ltt_k(delta: float, gamma: float, n_cal: int) -> int:
    """Learn-then-test rank with binomial p-values and fixed-sequence testing.

    Candidate thresholds ``R_(n_cal), R_(n_cal - 1), ...`` are tested from the strictest down.
    For candidate ``R_(j)``, the null "its miss rate exceeds delta" has p-value
    ``p_j = P(Bin(n_cal, delta) <= n_cal - j)``: the chance of seeing at most ``n_cal - j``
    calibration scores above it if its miss rate were delta. Testing continues while
    ``p_j <= gamma``. The counts above each candidate depend only on its rank, so the result does
    not depend on the observed scores. It equals ``pac_k`` (an independent computation, used as a
    check).

    Args:
        delta: miss-rate target.
        gamma: family-wise error level.
        n_cal: calibration set size.

    Returns:
        int: the last rank certified safe, or ``n_cal + 1`` if ``p_{n_cal} > gamma``.
    """
    j = n_cal
    while j >= 1 and _binom_cdf(n_cal - j, n_cal, delta) <= gamma:
        j -= 1  # R_(j) certified safe; try the next, less strict candidate
    return j + 1


def pac_threshold(cal_sorted: np.ndarray, delta: float, gamma: float) -> np.ndarray:
    """Per-calibration-set PAC threshold ``R_(k)`` with ``k = pac_k(delta, gamma, n_cal)``.

    Args:
        cal_sorted: float array of shape ``(n_sets, n_cal)``, rows sorted ascending.
        delta: miss-rate target.
        gamma: allowed probability of exceeding ``delta``.

    Returns:
        float array of shape ``(n_sets,)``; ``inf`` everywhere when ``k > n_cal``.
    """
    return _threshold_at_rank(cal_sorted, pac_k(delta, gamma, cal_sorted.shape[1]))


_std_normal_cdf = np.vectorize(NormalDist().cdf, otypes=[float])


def realized_miss(threshold, shift: float = 0.0) -> np.ndarray:
    """Exact miss rate of a threshold in the toy model: ``1 - Phi(threshold - s)``.

    Violating scores are ``N(s, 1)``, so P(R > threshold | violating) has this closed form; no
    Monte Carlo is needed.

    Args:
        threshold: float or float array of any shape; ``inf`` gives 0.0.
        shift: score shift ``s``.

    Returns:
        float array with the shape of ``threshold``.
    """
    return 1.0 - _std_normal_cdf(np.asarray(threshold, dtype=float) - shift)


def capped_valid_mean(c: float, kappa: float) -> float:
    """Mean of a capped e-value ``min(kappa * p**(kappa - 1), c)`` for ``p ~ Uniform(0, 1)``.

    For ``c > kappa`` this is ``1 - (1 - kappa) * (kappa / c) ** (kappa / (1 - kappa))``
    (``1 - 1 / (4c)`` for ``kappa = 1/2``). The capped e-value is decreasing in ``p``, so this
    also bounds its mean for any super-uniform p-value.

    Args:
        c: cap (``> 0``; ``inf`` means no cap).
        kappa: calibrator parameter in (0, 1).

    Returns:
        float ``mu_c``: ``c`` if ``c <= kappa`` (the e-value is always at least kappa), 1.0 if
        ``c`` is infinite.
    """
    if math.isinf(c):
        return 1.0
    if c <= kappa:
        return float(c)
    return 1.0 - (1.0 - kappa) * (kappa / c) ** (kappa / (1.0 - kappa))


def beta_factor(delta_prime: float, c: float, kappa: float, tight: bool) -> float:
    """Per-accepted-test bound ``beta`` on the expected capped e-value under H0.

    With ``q = P(violating | accepted) <= delta_prime``: ``beta_tight = (1 - delta') mu_c +
    delta' c`` and ``beta_basic = 1 + delta' (c - 1)``, which uses ``mu_c <= 1`` and is never
    smaller.

    Args:
        delta_prime: upper bound on q, in [0, 1].
        c: cap (``inf`` allowed: beta is then infinite unless ``delta_prime = 0``).
        kappa: calibrator parameter.
        tight: True for ``beta_tight``, False for ``beta_basic``.

    Returns:
        float beta (may be below 1 for the tight version).
    """
    if delta_prime == 0.0:  # no violators: avoids 0 * inf when c is infinite
        return capped_valid_mean(c, kappa) if tight else 1.0
    if tight:
        return (1.0 - delta_prime) * capped_valid_mean(c, kappa) + delta_prime * c
    return 1.0 + delta_prime * (c - 1.0)


def clopper_pearson_upper(x: int, n: int, gamma: float) -> float:
    """One-sided Clopper-Pearson upper bound for a binomial proportion.

    Returns the ``u`` with ``P(Bin(n, u) <= x) = gamma``, found by bisection to ``1e-10``, so
    that ``P(q > u) <= gamma`` when ``x ~ Bin(n, q)``.

    Args:
        x: observed successes (``0 <= x <= n``).
        n: trials.
        gamma: one-sided error level.

    Returns:
        float upper bound in (0, 1]; 1.0 if ``n == 0`` or ``x == n``.
    """
    if n == 0 or x >= n:
        return 1.0
    lo, hi = 0.0, 1.0  # P(Bin(n, u) <= x) falls from 1 at u = 0 to 0 at u = 1
    while hi - lo > 1e-10:
        mid = (lo + hi) / 2
        if _binom_cdf(x, n, mid) > gamma:
            lo = mid
        else:
            hi = mid
    return hi


def _norm_sf(x: float) -> float:
    """Standard normal upper tail ``1 - Phi(x)``, accurate far into the tail."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def true_precision(threshold: float, cfg: SimConfig) -> float:
    """Exact ``q = P(violating | accepted)`` for a fixed threshold in the toy model.

    With miss rate ``m = 1 - Phi(lambda - s)`` and valid acceptance ``a = 1 - Phi(lambda - mu - s)``,
    ``q = pi m / (pi m + (1 - pi) a)``.

    Args:
        threshold: scalar threshold ``lambda``.
        cfg: simulation config (uses ``pi``, ``mu_valid`` and ``score_shift``).

    Returns:
        float q; 0.0 if nothing would be accepted.
    """
    m = _norm_sf(threshold - cfg.score_shift)
    a = _norm_sf(threshold - cfg.mu_valid - cfg.score_shift)
    num, den = cfg.pi * m, cfg.pi * m + (1.0 - cfg.pi) * a
    return num / den if den > 0 else 0.0


def validate(p: np.ndarray, accepted: np.ndarray, cfg: SimConfig, return_round: bool = False):
    """Apply the ever-crosses stopping rule to each run.

    The log running product is the cumulative sum of ``log(kappa) + (kappa - 1) * log(p)``
    over accepted proposals (0 for discarded ones), compared with ``log(1 / alpha)`` using
    ``>=``.

    Args:
        p: float array of shape ``(n_runs, M)``.
        accepted: bool array of shape ``(n_runs, M)``.
        cfg: simulation config (uses ``alpha`` and ``kappa``).
        return_round: if True, also return the validation round.

    Returns:
        bool array of shape ``(n_runs,)``, True where the product ever reaches ``1 / alpha``.
        If ``return_round``, a tuple ``(validated, round)`` where ``round`` is an int array of
        shape ``(n_runs,)`` giving the 1-indexed proposal at which the product first reaches
        ``1 / alpha``, or -1 if it never does.
    """
    return _validate_log_e(_log_e(p, cfg), accepted, cfg, return_round)


def _log_e(p: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Per-proposal log e-values ``log(kappa) + (kappa - 1) * log(p)``."""
    return np.log(cfg.kappa) + (cfg.kappa - 1.0) * np.log(p)


def _validate_log_e(log_e: np.ndarray, accepted: np.ndarray, cfg: SimConfig, return_round: bool):
    """Ever-crosses rule on precomputed log e-values (see ``validate``)."""
    log_E = np.cumsum(np.where(accepted, log_e, 0.0), axis=1)
    crossed = log_E >= np.log(1.0 / cfg.alpha)
    validated = crossed.any(axis=1)
    if not return_round:
        return validated
    first = np.where(validated, crossed.argmax(axis=1) + 1, -1)
    return validated, first


def rate(x) -> tuple[float, float]:
    """Monte Carlo mean and standard error.

    Args:
        x: array of any shape (bool or float); treated as i.i.d. samples.

    Returns:
        ``(mean, se)`` with ``se = std(x) / sqrt(n)`` (population std), which for 0/1 data
        equals ``sqrt(m * (1 - m) / n)``.
    """
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    return m, float(x.std() / math.sqrt(x.size))


def _summarise(p, accepted, violating, cfg) -> dict:
    validated, rounds = validate(p, accepted, cfg, return_round=True)
    m, se = rate(validated)
    return {
        "validation_rate": m,
        "validation_se": se,
        "P(acc|viol)": float(accepted[violating].mean()) if violating.any() else float("nan"),
        "P(acc|valid)": float(accepted[~violating].mean()) if (~violating).any() else float("nan"),
        "mean_accepted": float(accepted.sum(axis=1).mean()),
        "mean_validation_round": float(rounds[validated].mean()) if validated.any() else float("nan"),
    }


def simulate_world(
    rng: np.random.Generator,
    cfg: SimConfig,
    h_true: bool,
    deltas,
    fixed_thresholds: Sequence[float] = (),
) -> dict:
    """Simulate one world and evaluate every checker on the same draws.

    Draws one set of violating flags, p-values, scores and calibration sets, then applies
    each method to those same draws (paired comparison). Methods: ``"no checker"`` (accept
    all), ``"oracle"`` (accept iff valid), ``"conformal δ=<delta>"`` for each delta, and
    ``"fixed r0=<r0:.3f>"`` for each fixed threshold. Fixed thresholds reuse the score draws
    and consume no extra random numbers.

    Args:
        rng: numpy random generator.
        cfg: simulation config.
        h_true: False for the H0-true world, True for the H-true world.
        deltas: iterable of conformal miss-rate targets.
        fixed_thresholds: fixed thresholds ``r0`` for the POPPER-style baseline.

    Returns:
        dict mapping method name to a dict with keys ``validation_rate``, ``validation_se``,
        ``P(acc|viol)``, ``P(acc|valid)``, ``mean_accepted`` (accepted proposals per run) and
        ``mean_validation_round`` (mean 1-indexed validation round among validating runs,
        NaN if none validate). Conformal entries also carry ``delta`` and ``k``; fixed
        entries carry ``r0``.
    """
    violating = draw_violating(rng, cfg)
    p = draw_p_values(rng, violating, cfg, h_true=h_true)
    scores = draw_scores(rng, violating, cfg)
    cal_sorted = draw_calibration(rng, cfg)

    out = {
        "no checker": _summarise(p, np.ones_like(violating), violating, cfg),
        "oracle": _summarise(p, ~violating, violating, cfg),
    }
    for delta in deltas:
        lam = conformal_threshold(cal_sorted, delta)
        accepted = scores > lam[:, None]
        res = _summarise(p, accepted, violating, cfg)
        res["delta"] = float(delta)
        res["k"] = conformal_k(delta, cfg.n_cal)
        out[f"conformal δ={delta:g}"] = res
    for r0 in fixed_thresholds:
        res = _summarise(p, fixed_threshold_accept(scores, r0), violating, cfg)
        res["r0"] = float(r0)
        out[f"fixed r0={r0:.3f}"] = res
    return out


@dataclass(frozen=True)
class Runs:
    """One world's POPPER runs, without calibration, for evaluating fixed thresholds.

    Attributes:
        violating: bool array of shape ``(n_runs, M)``.
        p: float array of shape ``(n_runs, M)``.
        scores: float array of shape ``(n_runs, M)``.
        log_e: float array of shape ``(n_runs, M)``, per-proposal log e-values.
    """

    violating: np.ndarray
    p: np.ndarray
    scores: np.ndarray
    log_e: np.ndarray


def draw_runs(rng: np.random.Generator, cfg: SimConfig, h_true: bool) -> Runs:
    """Draw violating flags, p-values and scores for one world, without calibration sets.

    Uses the same functions in the same order as ``simulate_world``, so for the same seed the
    runs are identical to the ones ``simulate_world`` evaluates.

    Args:
        rng: numpy random generator.
        cfg: simulation config.
        h_true: False for the H0-true world, True for the H-true world.

    Returns:
        ``Runs`` with arrays of shape ``(n_runs, M)``.
    """
    violating = draw_violating(rng, cfg)
    p = draw_p_values(rng, violating, cfg, h_true=h_true)
    scores = draw_scores(rng, violating, cfg)
    return Runs(violating=violating, p=p, scores=scores, log_e=_log_e(p, cfg))


def _evaluate(runs: Runs, accepted: np.ndarray, validated: np.ndarray) -> dict:
    m, se = rate(validated)
    viol = runs.violating
    n_acc = int(accepted.sum())
    return {
        "validation_rate": m,
        "validation_se": se,
        "P(acc|viol)": float(accepted[viol].mean()) if viol.any() else float("nan"),
        "P(acc|valid)": float(accepted[~viol].mean()) if (~viol).any() else float("nan"),
        "P(viol|acc)": float((accepted & viol).sum() / n_acc) if n_acc else float("nan"),
        "mean_accepted": float(accepted.sum(axis=1).mean()),
    }


def evaluate_threshold(runs: Runs, threshold: float, cfg: SimConfig) -> dict:
    """Apply one scalar threshold to every run (accept iff ``score > threshold``).

    Args:
        runs: output of ``draw_runs``.
        threshold: scalar threshold; ``-inf`` accepts everything (no checker), ``inf`` nothing.
        cfg: simulation config (uses ``alpha`` and ``kappa``).

    Returns:
        dict with ``validation_rate``, ``validation_se``, ``P(acc|viol)``, ``P(acc|valid)``,
        ``P(viol|acc)`` (NaN if nothing is accepted) and ``mean_accepted`` (per run).
    """
    accepted = runs.scores > threshold
    return _evaluate(runs, accepted, _validate_log_e(runs.log_e, accepted, cfg, False))


def evaluate_oracle(runs: Runs, cfg: SimConfig) -> dict:
    """Oracle checker on shared runs: accept iff the proposal is valid.

    Args:
        runs: output of ``draw_runs``.
        cfg: simulation config.

    Returns:
        dict with the same keys as ``evaluate_threshold``.
    """
    accepted = ~runs.violating
    return _evaluate(runs, accepted, _validate_log_e(runs.log_e, accepted, cfg, False))


def draw_mixed_calibration(
    rng: np.random.Generator, cfg: SimConfig, n_mix: int
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a labelled calibration set of proposals in their natural proportions.

    Unlike ``draw_calibration`` (violating proposals only), this set needs labels for valid
    proposals too. It is used to bound ``q = P(violating | accepted)``.

    Args:
        rng: numpy random generator.
        cfg: simulation config (uses ``pi``, ``mu_valid`` and ``score_shift``).
        n_mix: number of labelled proposals.

    Returns:
        ``(violating, scores)``: bool and float arrays of shape ``(n_mix,)``; scores are
        ``N(mu_valid + s, 1)`` for valid and ``N(s, 1)`` for violating proposals.
    """
    violating = rng.random(n_mix) < cfg.pi
    s = cfg.score_shift
    scores = rng.normal(np.where(violating, 0.0 + s, cfg.mu_valid + s), 1.0)
    return violating, scores


def precision_upper_bound(
    mix_violating: np.ndarray, mix_scores: np.ndarray, threshold: float, gamma_q: float
) -> dict:
    """Clopper-Pearson upper bound on ``q = P(violating | accepted)`` from a mixed set.

    Given the threshold (chosen independently of this set), the accepted mixed proposals are
    i.i.d. accepted proposals, so the violators among them are ``Bin(n_acc, q)``.

    Args:
        mix_violating: bool array of shape ``(n_mix,)``.
        mix_scores: float array of shape ``(n_mix,)``.
        threshold: scalar threshold (accept iff ``score > threshold``).
        gamma_q: one-sided error level of the bound.

    Returns:
        dict with ``delta_prime`` (1.0 if nothing is accepted), ``n_acc`` and ``x`` (violators
        among the accepted).
    """
    accepted = np.asarray(mix_scores) > threshold
    n_acc = int(accepted.sum())
    x = int((accepted & np.asarray(mix_violating, dtype=bool)).sum())
    return {"delta_prime": clopper_pearson_upper(x, n_acc, gamma_q), "n_acc": n_acc, "x": x}


def validate_capped(
    log_e: np.ndarray,
    accepted: np.ndarray,
    cap: float,
    beta,
    alpha_in: float,
    mode: str = "running",
) -> np.ndarray:
    """Certified rejection rule with capped e-values.

    ``"running"``: accumulate ``min(log e_i, log c) - log beta`` over accepted proposals (0
    otherwise) and validate if the running sum ever reaches ``log(1 / alpha_in)``, i.e. the
    capped product reaches ``beta**N / alpha_in`` with ``N`` the number accepted so far.
    ``"fixed"``: accumulate ``min(log e_i, log c)`` and compare against
    ``M log beta + log(1 / alpha_in)``; valid only for ``beta >= 1``, where it is never more
    powerful than the running rule. With ``cap = inf``, ``beta = 1`` and ``alpha_in = alpha``,
    the running rule is exactly ``validate``.

    ``beta`` may also be a per-proposal array (running rule only): proposal ``i`` then divides
    by ``beta[:, i]``, which is valid when each factor bounds the expected capped e-value given
    the run's history (e.g. a per-state bound, see ``beta_per_proposal``). Entries for
    proposals that are not accepted are ignored.

    Args:
        log_e: float array of shape ``(n_runs, M)``, per-proposal log e-values.
        accepted: bool array of shape ``(n_runs, M)``.
        cap: e-value cap ``c`` (``inf`` for no cap).
        beta: per-accepted-test factor, a scalar or a float array of shape ``(n_runs, M)``.
        alpha_in: inner level.
        mode: ``"running"`` or ``"fixed"`` (scalar ``beta`` only).

    Returns:
        bool array of shape ``(n_runs,)``.
    """
    capped = np.minimum(log_e, math.log(cap)) if not math.isinf(cap) else log_e
    log_target = math.log(1.0 / alpha_in)
    if np.ndim(beta) > 0:
        if mode != "running":
            raise ValueError("a per-proposal beta needs mode='running'")
        beta = np.asarray(beta, dtype=float)
        with np.errstate(invalid="ignore"):  # inf - inf where an unaccepted proposal has beta = inf
            step = capped - np.log(beta)
        log_E = np.cumsum(np.where(accepted, step, 0.0), axis=1)
        return (log_E >= log_target).any(axis=1)
    if mode == "running":
        log_E = np.cumsum(np.where(accepted, capped - math.log(beta), 0.0), axis=1)
        return (log_E >= log_target).any(axis=1)
    if mode == "fixed":
        if beta < 1.0:
            raise ValueError("the fixed rule needs beta >= 1; use mode='running'")
        log_E = np.cumsum(np.where(accepted, capped, 0.0), axis=1)
        return (log_E >= log_e.shape[1] * math.log(beta) + log_target).any(axis=1)
    raise ValueError(f"unknown mode {mode!r}")


def evaluate_capped(
    runs: Runs,
    threshold: float,
    cap: float,
    beta: float,
    alpha_in: float,
    cfg: SimConfig,
    mode: str = "running",
) -> dict:
    """Like ``evaluate_threshold``, but validating with ``validate_capped``.

    Args:
        runs: output of ``draw_runs``.
        threshold: scalar threshold (accept iff ``score > threshold``).
        cap: e-value cap ``c`` (``inf`` for no cap).
        beta: per-accepted-test factor.
        alpha_in: inner level.
        cfg: simulation config (kept for symmetry with ``evaluate_threshold``; the rule's
            level is ``alpha_in``, not ``cfg.alpha``).
        mode: ``"running"`` or ``"fixed"``.

    Returns:
        dict with the same keys as ``evaluate_threshold``.
    """
    accepted = runs.scores > threshold
    return _evaluate(runs, accepted, validate_capped(runs.log_e, accepted, cap, beta, alpha_in, mode))


# ---------------------------------------------------------------------------------------------
# Adaptive designer
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AdaptConfig:
    """How the designer reacts to the checker's rejections.

    With ``r`` the number of the designer's proposals rejected so far and
    ``r_bar = min(r, adapt_cap)``, the next proposal is violating with probability
    ``min(1, pi + eta * r_bar)`` and, if violating, has score ``N(s + rho * r_bar, 1)``.

    Attributes:
        rho: score inflation per rejection (violating scores only).
        eta: persistence: increase in P(violating) per rejection.
        adapt_cap: adaptation saturates after this many rejections.
        blind: if True the designer cannot see rejections and adapts as if ``r = 0``; the
            checker still tracks the true ``r``.
    """

    rho: float = 0.0
    eta: float = 0.0
    adapt_cap: int = 5
    blind: bool = False


@dataclass(frozen=True)
class AdaptiveNoise:
    """All randomness for adaptive runs, drawn up front for common random numbers.

    Attributes (each a float array of shape ``(n_runs, M)``):
        u_viol: uniform on [0, 1); the proposal is violating iff ``u_viol < P(violating)``.
        u_p: uniform on (0, 1]; the p-value uniform.
        u_uninf: uniform on [0, 1); in the H-true world a valid proposal is uninformative iff
            ``u_uninf < frac_uninformative``.
        z: standard normal score noise.
    """

    u_viol: np.ndarray
    u_p: np.ndarray
    u_uninf: np.ndarray
    z: np.ndarray


def draw_adaptive_noise(rng: np.random.Generator, n_runs: int, n_proposals: int) -> AdaptiveNoise:
    """Draw the noise for ``run_adaptive``, in the order ``u_viol, u_p, u_uninf, z``.

    The same noise can be replayed under any policy, adaptation setting or world, so
    comparisons between them are paired.

    Args:
        rng: numpy random generator.
        n_runs: number of runs.
        n_proposals: proposals per run (M).

    Returns:
        ``AdaptiveNoise`` with arrays of shape ``(n_runs, n_proposals)``.
    """
    shape = (n_runs, n_proposals)
    return AdaptiveNoise(
        u_viol=rng.random(shape),
        u_p=_uniform(rng, shape),
        u_uninf=rng.random(shape),
        z=rng.standard_normal(shape),
    )


def static_policy(lam: float, M: int, S: int) -> np.ndarray:
    """Threshold table with the same threshold for every round and stratum.

    Args:
        lam: scalar threshold.
        M: rounds per run.
        S: number of strata.

    Returns:
        float array of shape ``(M, S)``.
    """
    return np.full((M, S), float(lam))


def round_policy(lams, S: int = 6) -> np.ndarray:
    """Threshold table with one threshold per round, the same in every stratum.

    Args:
        lams: float array of shape ``(M,)``.
        S: number of strata (the plan's signature had no ``S``; it is needed for the shape).

    Returns:
        float array of shape ``(M, S)``.
    """
    lams = np.asarray(lams, dtype=float)
    return np.repeat(lams[:, None], S, axis=1)


def state_policy(lams, M: int) -> np.ndarray:
    """Threshold table with one threshold per stratum, the same in every round.

    Args:
        lams: float array of shape ``(S,)``.
        M: rounds per run.

    Returns:
        float array of shape ``(M, S)``.
    """
    lams = np.asarray(lams, dtype=float)
    return np.repeat(lams[None, :], M, axis=0)


@dataclass(frozen=True)
class AdaptiveRuns:
    """Output of ``run_adaptive``.

    Attributes (arrays of shape ``(n_runs, M)``):
        violating: bool.
        p: float p-values.
        log_e: float per-proposal log e-values.
        scores: float relevance scores.
        accepted: bool checker decisions.
        state: int, the true number of rejections before each proposal (not capped).
    """

    violating: np.ndarray
    p: np.ndarray
    log_e: np.ndarray
    scores: np.ndarray
    accepted: np.ndarray
    state: np.ndarray


def _adaptive_round(noise: AdaptiveNoise, cfg: SimConfig, adapt: AdaptConfig, i: int, r: np.ndarray):
    """Violating flags and scores for round ``i`` given the rejection counts ``r``, shape ``(n_runs,)``."""
    r_seen = np.zeros_like(r) if adapt.blind else np.minimum(r, adapt.adapt_cap)
    violating = noise.u_viol[:, i] < np.minimum(1.0, cfg.pi + adapt.eta * r_seen)
    s = cfg.score_shift
    scores = np.where(violating, s + adapt.rho * r_seen, cfg.mu_valid + s) + noise.z[:, i]
    return violating, scores


def _p_values_from_noise(noise: AdaptiveNoise, violating: np.ndarray, cfg: SimConfig, h_true: bool) -> np.ndarray:
    """p-values exactly as ``draw_p_values`` builds them, from pre-drawn uniforms."""
    u = noise.u_p
    if h_true:
        valid_p = np.where(noise.u_uninf < cfg.frac_uninformative, u, u ** (1.0 / cfg.b_valid))
    else:
        valid_p = u
    return np.where(violating, u ** (1.0 / cfg.a_viol), valid_p)


def run_adaptive(
    noise: AdaptiveNoise, cfg: SimConfig, h_true: bool, adapt: AdaptConfig, thr: np.ndarray
) -> AdaptiveRuns:
    """Run the adaptive designer against a threshold policy, round by round.

    At round ``i``: ``r_seen = 0`` if blind, else ``min(r, adapt_cap)``; the proposal is
    violating iff ``u_viol < min(1, pi + eta * r_seen)``; its score is ``mu_valid + s + z`` if
    valid and ``s + rho * r_seen + z`` if violating; it is accepted iff
    ``score > thr[i, min(r, S - 1)]``; then ``r`` grows by one if it was rejected. p-values
    follow ``draw_p_values`` and do not depend on the score.

    Args:
        noise: output of ``draw_adaptive_noise``.
        cfg: simulation config (uses ``pi``, ``mu_valid``, ``score_shift``, p-value parameters
            and ``kappa``; ``n_runs`` and ``n_proposals`` come from ``noise``).
        h_true: False for the H0-true world, True for the H-true world.
        adapt: adaptation parameters.
        thr: float array of shape ``(M, S)``, the threshold policy.

    Returns:
        ``AdaptiveRuns`` with arrays of shape ``(n_runs, M)``.
    """
    n_runs, M = noise.z.shape
    thr = np.asarray(thr, dtype=float)
    if thr.shape[0] != M:
        raise ValueError(f"policy has {thr.shape[0]} rounds, noise has {M}")
    S = thr.shape[1]
    violating = np.empty((n_runs, M), dtype=bool)
    scores = np.empty((n_runs, M))
    accepted = np.empty((n_runs, M), dtype=bool)
    state = np.empty((n_runs, M), dtype=np.int64)
    r = np.zeros(n_runs, dtype=np.int64)
    for i in range(M):
        state[:, i] = r
        violating[:, i], scores[:, i] = _adaptive_round(noise, cfg, adapt, i, r)
        accepted[:, i] = scores[:, i] > thr[i, np.minimum(r, S - 1)]
        r = r + ~accepted[:, i]
    p = _p_values_from_noise(noise, violating, cfg, h_true)
    return AdaptiveRuns(violating=violating, p=p, log_e=_log_e(p, cfg), scores=scores,
                        accepted=accepted, state=state)


def _strata(state: np.ndarray, n_strata: int) -> np.ndarray:
    return np.minimum(state, n_strata - 1)


def beta_per_proposal(aruns: AdaptiveRuns, beta_table, n_strata: int) -> np.ndarray:
    """Per-proposal beta factors from a table indexed by round and stratum.

    Args:
        aruns: output of ``run_adaptive``.
        beta_table: float array broadcastable to ``(M, n_strata)``: e.g. ``(M, 1)`` for one
            factor per round or ``(1, n_strata)`` for one per stratum.
        n_strata: number of strata ``S``.

    Returns:
        float array of shape ``(n_runs, M)``: proposal ``i`` of a run in stratum ``j`` gets
        ``beta_table[i, j]``.
    """
    M = aruns.state.shape[1]
    table = np.broadcast_to(np.asarray(beta_table, dtype=float), (M, n_strata))
    return table[np.arange(M)[None, :], _strata(aruns.state, n_strata)]


def _ratio(num, den):
    """Elementwise ``num / den`` with NaN where ``den == 0``."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def evaluate_adaptive(
    aruns: AdaptiveRuns,
    cfg: SimConfig,
    cap: float = math.inf,
    beta=1.0,
    alpha_in: float | None = None,
    mode: str = "running",
    n_strata: int = 6,
) -> dict:
    """Validation rate and checker diagnostics for adaptive runs.

    Validation uses ``validate_capped`` (with the defaults, the uncapped rule at
    ``1 / cfg.alpha``).

    Args:
        aruns: output of ``run_adaptive``.
        cfg: simulation config (uses ``alpha`` for the default ``alpha_in``).
        cap: e-value cap ``c``.
        beta: scalar or per-proposal array of shape ``(n_runs, M)`` (see ``beta_per_proposal``).
        alpha_in: inner level; defaults to ``cfg.alpha``.
        mode: ``"running"`` or ``"fixed"``.
        n_strata: number of strata ``S`` for the by-state diagnostics.

    Returns:
        dict with ``validation_rate`` and ``validation_se``; ``miss`` (fraction of violating
        proposals accepted) and ``q`` (fraction of accepted proposals that are violating), NaN
        if undefined; ``miss_by_round`` and ``q_by_round`` of shape ``(M,)``;
        ``miss_by_state``, ``q_by_state`` of shape ``(S,)``; and the counts behind them for
        pooling over calibration draws: ``n_viol_by_round``, ``n_viol_acc_by_round``,
        ``n_acc_by_round`` of shape ``(M,)`` and ``n_viol_by_state``, ``n_viol_acc_by_state``,
        ``n_acc_by_state`` of shape ``(S,)``.
    """
    alpha_in = cfg.alpha if alpha_in is None else alpha_in
    acc, viol = aruns.accepted, aruns.violating
    validated = validate_capped(aruns.log_e, acc, cap, beta, alpha_in, mode)
    m, se = rate(validated)
    va = acc & viol
    out = {"validation_rate": m, "validation_se": se,
           "miss": float(_ratio(va.sum(), viol.sum())), "q": float(_ratio(va.sum(), acc.sum()))}
    out["n_viol_by_round"], out["n_viol_acc_by_round"], out["n_acc_by_round"] = (
        viol.sum(axis=0), va.sum(axis=0), acc.sum(axis=0))
    st = _strata(aruns.state, n_strata)
    def by_state(x):
        return np.bincount(st[x], minlength=n_strata)
    out["n_viol_by_state"], out["n_viol_acc_by_state"], out["n_acc_by_state"] = (
        by_state(viol), by_state(va), by_state(acc))
    for g in ("round", "state"):
        out[f"miss_by_{g}"] = _ratio(out[f"n_viol_acc_by_{g}"], out[f"n_viol_by_{g}"])
        out[f"q_by_{g}"] = _ratio(out[f"n_viol_acc_by_{g}"], out[f"n_acc_by_{g}"])
    return out


def _conformal_scalar(viol_scores: np.ndarray, delta: float) -> float:
    """Conformal threshold from one set of violating scores; ``inf`` if ``k > n``."""
    n = viol_scores.size
    k = conformal_k(delta, n)
    if k > n:
        return math.inf
    return float(np.partition(viol_scores, k - 1)[k - 1])


def calibrate_by_round(
    noise_pilot: AdaptiveNoise, cfg: SimConfig, adapt: AdaptConfig, delta: float, n_strata: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Sequential per-round conformal calibration on labelled pilot runs.

    Round ``i``'s proposals depend on the thresholds of rounds ``1..i-1``, so the pilot runs are
    simulated round by round: round ``i``'s threshold is the conformal threshold of that round's
    pilot violators, and it decides that round's pilot acceptances before round ``i + 1`` is
    simulated. Deployment under the resulting policy then has the same round-``i`` proposal
    distribution, so ``E[miss at round i] <= delta`` averaged over histories (not given the
    history).

    Args:
        noise_pilot: noise for the pilot runs (``u_p`` and ``u_uninf`` are not used).
        cfg: simulation config.
        adapt: adaptation parameters.
        delta: miss-rate target.
        n_strata: number of strata ``S`` (only used to track states consistently).

    Returns:
        ``(thresholds, n_viol)``: float and int arrays of shape ``(M,)``; a threshold is ``inf``
        when its round has too few violators for the conformal rank.
    """
    n_runs, M = noise_pilot.z.shape
    lams = np.empty(M)
    counts = np.empty(M, dtype=np.int64)
    r = np.zeros(n_runs, dtype=np.int64)
    for i in range(M):
        violating, scores = _adaptive_round(noise_pilot, cfg, adapt, i, r)
        counts[i] = violating.sum()
        lams[i] = _conformal_scalar(scores[violating], delta)
        r = r + ~(scores > lams[i])
    return lams, counts


def calibrate_by_state(pilot: AdaptiveRuns, delta: float, n_strata: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Per-state conformal thresholds from the violating proposals of labelled pilot runs.

    Args:
        pilot: output of ``run_adaptive`` (any fixed policy).
        delta: miss-rate target.
        n_strata: number of strata ``S``; stratum ``S - 1`` pools ``r >= S - 1``.

    Returns:
        ``(thresholds, n_viol)``: float and int arrays of shape ``(S,)``; a threshold is ``inf``
        when its stratum has too few violators for the conformal rank.
    """
    st = _strata(pilot.state, n_strata)
    lams = np.empty(n_strata)
    counts = np.empty(n_strata, dtype=np.int64)
    for j in range(n_strata):
        v = pilot.scores[pilot.violating & (st == j)]
        counts[j] = v.size
        lams[j] = _conformal_scalar(v, delta)
    return lams, counts


def calibrate_pooled(pilot: AdaptiveRuns, delta: float) -> float:
    """One conformal threshold from all violating proposals of labelled pilot runs.

    Args:
        pilot: output of ``run_adaptive``.
        delta: miss-rate target.

    Returns:
        float threshold (``inf`` if there are too few violators).
    """
    return _conformal_scalar(pilot.scores[pilot.violating], delta)


def precision_bounds(
    pilot: AdaptiveRuns, thr: np.ndarray, by: str, n_strata: int, gamma_each: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clopper-Pearson upper bounds on q = P(violating | accepted), per group of pilot proposals.

    A pilot proposal counts as accepted iff its score exceeds ``thr[round, stratum]``, whatever
    policy the pilot was run under.

    Args:
        pilot: output of ``run_adaptive`` (labelled).
        thr: float array of shape ``(M, S)``, the policy whose q is bounded.
        by: ``"round"`` (M groups), ``"state"`` (S groups) or ``"all"`` (one group).
        n_strata: number of strata ``S``.
        gamma_each: one-sided error level of each bound.

    Returns:
        ``(delta_prime, n_acc, x)``: arrays with one entry per group; ``delta_prime`` is 1.0
        where ``n_acc == 0``.
    """
    n_runs, M = pilot.scores.shape
    st = _strata(pilot.state, n_strata)
    acc = pilot.scores > np.asarray(thr, dtype=float)[np.arange(M)[None, :], st]
    va = acc & pilot.violating
    if by == "round":
        n_acc, x = acc.sum(axis=0), va.sum(axis=0)
    elif by == "state":
        n_acc, x = np.bincount(st[acc], minlength=n_strata), np.bincount(st[va], minlength=n_strata)
    elif by == "all":
        n_acc, x = np.array([acc.sum()]), np.array([va.sum()])
    else:
        raise ValueError(f"unknown grouping {by!r}")
    dp = np.array([clopper_pearson_upper(int(xi), int(ni), gamma_each) for xi, ni in zip(x, n_acc)])
    return dp, n_acc.astype(np.int64), x.astype(np.int64)


def true_precision_state(threshold: float, cfg: SimConfig, adapt: AdaptConfig, r: int) -> float:
    """Exact q = P(violating | accepted) in state ``r`` for a fixed threshold.

    With ``r_bar = min(r, adapt_cap)`` (0 if blind): ``m = 1 - Phi(lambda - s - rho r_bar)``,
    ``a = 1 - Phi(lambda - mu - s)``, ``pi_r = min(1, pi + eta r_bar)`` and
    ``q = pi_r m / (pi_r m + (1 - pi_r) a)``. Equals ``true_precision`` when ``rho = eta = 0``.

    Args:
        threshold: scalar threshold ``lambda``.
        cfg: simulation config.
        adapt: adaptation parameters.
        r: number of rejections so far.

    Returns:
        float q; 0.0 if nothing would be accepted.
    """
    rb = 0 if adapt.blind else min(r, adapt.adapt_cap)
    pi_r = min(1.0, cfg.pi + adapt.eta * rb)
    m = _norm_sf(threshold - cfg.score_shift - adapt.rho * rb)
    a = _norm_sf(threshold - cfg.mu_valid - cfg.score_shift)
    num, den = pi_r * m, pi_r * m + (1.0 - pi_r) * a
    return num / den if den > 0 else 0.0


# ---------------------------------------------------------------------------------------------
# Trajectory-level calibration
# ---------------------------------------------------------------------------------------------


def run_statistic(log_e: np.ndarray, accepted: np.ndarray) -> np.ndarray:
    """Peak evidence ``S = max(0, max_n log E_n)`` of each run.

    ``log E_n`` is the cumulative sum of ``log_e`` over accepted proposals up to ``n`` (0 for
    rejected ones), computed exactly as in ``validate``, so ``S >= log(tau)`` iff the uncapped
    running product ever reaches ``tau`` (for ``tau > 1``). Works for ``Runs`` (with any
    acceptance array) and ``AdaptiveRuns`` (with ``aruns.accepted``) alike.

    Args:
        log_e: float array of shape ``(n_runs, M)``, per-proposal log e-values.
        accepted: bool array of shape ``(n_runs, M)``.

    Returns:
        float array of shape ``(n_runs,)``, all ``>= 0``; exactly 0 for runs whose evidence
        never exceeds 1.
    """
    log_E = np.cumsum(np.where(accepted, log_e, 0.0), axis=1)
    return np.maximum(0.0, log_E.max(axis=1))


def trajectory_threshold(s_cal: np.ndarray, alpha: float, gamma: float | None = None) -> np.ndarray:
    """Threshold ``t_hat = S_(k)`` on the peak evidence from null calibration runs.

    Validate a deployed run iff ``S > t_hat`` (strict; see ``trajectory_validate``). With
    ``gamma=None``, ``k = conformal_k(alpha, n_traj)`` and ``P(validate | H0) <= alpha`` on
    average over calibration sets (marginal). Otherwise ``k = pac_k(alpha, gamma, n_traj)``
    and, with probability at least ``1 - gamma`` over the calibration set, the deployed
    threshold's false-validation rate is at most ``alpha`` (PAC). Both hold with ties (``S``
    has an atom at 0) because validation uses the strict inequality, and both need only that
    calibration and deployment null runs are exchangeable.

    Args:
        s_cal: float array of shape ``(n_sets, n_traj)`` (one calibration set per row) or
            ``(n_traj,)``; peak evidence of null calibration runs.
        alpha: target false-validation rate.
        gamma: if given, allowed probability over calibration sets of exceeding ``alpha``.

    Returns:
        float array of shape ``(n_sets,)``, or shape ``()`` for 1-D input; ``inf`` when
        ``k > n_traj`` (never validate).
    """
    s_cal = np.asarray(s_cal, dtype=float)
    n = s_cal.shape[-1]
    k = conformal_k(alpha, n) if gamma is None else pac_k(alpha, gamma, n)
    if k > n:
        return np.full(s_cal.shape[:-1], np.inf)
    return np.sort(s_cal, axis=-1)[..., k - 1]


def trajectory_validate(s: np.ndarray, threshold) -> np.ndarray:
    """Validate iff the peak evidence exceeds the threshold: ``s > threshold`` (strict).

    Broadcasts, so ``trajectory_validate(s[None, :], t[:, None])`` evaluates ``n_sets``
    thresholds against ``n_runs`` runs at once.

    Args:
        s: float array, peak evidence (e.g. shape ``(n_runs,)``).
        threshold: float or array broadcastable against ``s``.

    Returns:
        bool array of the broadcast shape.
    """
    return np.asarray(s) > np.asarray(threshold)


def checker_accept(runs: Runs, lam: float) -> np.ndarray:
    """Fixed-threshold checker on shared runs: accept iff ``score > lam``.

    ``lam = -inf`` accepts everything (no checker). For the oracle checker use
    ``~runs.violating`` directly.

    Args:
        runs: output of ``draw_runs``.
        lam: scalar checker threshold.

    Returns:
        bool array of shape ``(n_runs, M)``.
    """
    return runs.scores > lam
