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
    "validate",
    "rate",
    "simulate_world",
    "Runs",
    "draw_runs",
    "evaluate_threshold",
    "evaluate_oracle",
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


def _evaluate(runs: Runs, accepted: np.ndarray, cfg: SimConfig) -> dict:
    validated = _validate_log_e(runs.log_e, accepted, cfg, return_round=False)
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
    return _evaluate(runs, runs.scores > threshold, cfg)


def evaluate_oracle(runs: Runs, cfg: SimConfig) -> dict:
    """Oracle checker on shared runs: accept iff the proposal is valid.

    Args:
        runs: output of ``draw_runs``.
        cfg: simulation config.

    Returns:
        dict with the same keys as ``evaluate_threshold``.
    """
    return _evaluate(runs, ~runs.violating, cfg)
