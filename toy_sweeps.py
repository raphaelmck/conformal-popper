"""Parameter-sweep drivers for the toy POPPER model (step 6).

``toy_popper`` holds the model and the methods; this module turns the evaluation loops of
notebooks 05 and 06 into reusable functions, so the same procedure can be run at many
configurations:

* ``run_static_config``: the notebook-05 procedure for one ``SimConfig``: no checker, oracle,
  uncapped marginal and PAC thresholds, the certified capped method (Clopper-Pearson bound on
  ``q``, ``beta_tight``, running rule) at several caps, and the capped method with the exact ``q``.
* ``union_bound_frontier``, ``min_feasible_n_cal`` and ``run_union_bound``: where the certified
  union-bound design is feasible, and how it performs where it is.
* ``run_adaptive_config``: the notebook-06 procedure for one configuration of the adaptive
  designer, restricted to the static, per-state and blind schemes, plus the oracle checker run
  under the same designer.

No new methods are introduced. Every function draws its own randomness from ``seed`` through
named streams (``STATIC_STREAMS``, ``ADAPTIVE_STREAMS``), so the same seed gives the same frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import toy_popper as tp
from toy_popper import AdaptConfig, SimConfig

__all__ = [
    "STATIC_STREAMS",
    "ADAPTIVE_STREAMS",
    "STATIC_METHODS",
    "StaticSweepSettings",
    "draw_static_runs",
    "static_calibration",
    "run_static_config",
    "union_bound_designs",
    "min_feasible_n_cal",
    "union_bound_frontier",
    "run_union_bound",
    "AdaptiveSweepSettings",
    "run_adaptive_oracle",
    "certificate_void",
    "run_adaptive_config",
]

STATIC_STREAMS = {"H0 runs": 0, "H runs": 1, "violating calibration": 2, "mixed calibration": 3,
                  "union-bound calibration": 4}
ADAPTIVE_STREAMS = {"H0 deployment": 0, "H deployment": 1, "violating calibration": 2,
                    "mixed calibration": 3, "pilot A": 4, "pilot B": 5}
STATIC_METHODS = ("no checker", "oracle", "uncapped marginal", "uncapped PAC", "capped CP", "capped exact q")


def _rng(seed, *keys) -> np.random.Generator:
    """Generator for one named stream: ``seed`` is an int or a sequence of ints."""
    return np.random.default_rng([*(int(s) for s in np.atleast_1d(seed)), *keys])


# ---------------------------------------------------------------------------------------------
# Non-adaptive sweeps (notebook 05 procedure)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticSweepSettings:
    """Monte Carlo sizes and method parameters for ``run_static_config`` and the union bound.

    Attributes:
        n_sets: calibration draws (violating set and mixed set) per configuration.
        runs_per_set: POPPER runs per world, shared by every calibration draw and method.
        delta: checker miss-rate target for the marginal and PAC thresholds.
        gamma_pac: PAC failure probability.
        alpha_tot: certified level of the capped method and the union bound.
        gamma_q: error level of the Clopper-Pearson bound on ``q``; ``alpha_in = alpha_tot - gamma_q``.
        caps: caps ``c`` evaluated for the capped method with the Clopper-Pearson bound.
        cap_main: cap used for the capped method with the exact ``q``.
        n_mix_ratio: mixed-set size as a multiple of ``n_cal`` (5 gives notebook 05's 100 + 500).
        gamma_u: union-bound PAC failure probability.
        delta_u_grid: union-bound miss bounds ``delta_U`` tried.
        n_sets_u: calibration draws per feasible union-bound design.
    """

    n_sets: int = 50
    runs_per_set: int = 10_000
    delta: float = 0.05
    gamma_pac: float = 0.10
    alpha_tot: float = 0.10
    gamma_q: float = 0.02
    caps: tuple = (2, 3, 5, 10)
    cap_main: float = 5
    n_mix_ratio: int = 5
    gamma_u: float = 0.02
    delta_u_grid: tuple = (0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.005, 0.0075, 0.01, 0.015)
    n_sets_u: int = 30

    @property
    def alpha_in(self) -> float:
        """Inner level of the capped method, ``alpha_tot - gamma_q``."""
        return self.alpha_tot - self.gamma_q


def draw_static_runs(cfg: SimConfig, settings: StaticSweepSettings, seed) -> dict:
    """Shared POPPER runs for both worlds (common random numbers across draws and methods).

    Args:
        cfg: simulation config (``n_runs`` is replaced by ``settings.runs_per_set``).
        settings: sweep settings.
        seed: int or sequence of ints.

    Returns:
        dict ``{False: Runs, True: Runs}`` keyed by ``h_true``.
    """
    c = replace(cfg, n_runs=settings.runs_per_set)
    return {h: tp.draw_runs(_rng(seed, STATIC_STREAMS["H runs" if h else "H0 runs"]), c, h_true=h)
            for h in (False, True)}


def static_calibration(cfg: SimConfig, settings: StaticSweepSettings, seed) -> dict:
    """Calibration draws for the non-adaptive methods.

    For each of ``settings.n_sets`` draws: a violating calibration set of ``cfg.n_cal`` scores
    (giving the marginal and PAC thresholds) and an independent mixed set of
    ``n_mix_ratio * cfg.n_cal`` labelled proposals (giving the Clopper-Pearson bound ``delta'``
    on ``q`` at the marginal threshold, level ``gamma_q``).

    Args:
        cfg: simulation config.
        settings: sweep settings.
        seed: int or sequence of ints.

    Returns:
        dict with float arrays of shape ``(n_sets,)``: ``thr_marg``, ``thr_pac``, ``delta_prime``,
        ``q`` (exact ``q`` at the marginal threshold), ``q_pac`` (at the PAC threshold) and
        ``n_acc_mix``; ``mixed``, a list of ``(violating, scores)`` pairs; and the int ``n_mix``.
    """
    cal_v = tp.draw_calibration(_rng(seed, STATIC_STREAMS["violating calibration"]),
                                replace(cfg, n_runs=settings.n_sets))
    thr_marg = tp.conformal_threshold(cal_v, settings.delta)
    thr_pac = tp.pac_threshold(cal_v, settings.delta, settings.gamma_pac)
    n_mix = settings.n_mix_ratio * cfg.n_cal
    rng_mix = _rng(seed, STATIC_STREAMS["mixed calibration"])
    mixed = [tp.draw_mixed_calibration(rng_mix, cfg, n_mix) for _ in range(settings.n_sets)]
    bounds = [tp.precision_upper_bound(*mixed[j], float(thr_marg[j]), settings.gamma_q)
              for j in range(settings.n_sets)]
    return {
        "thr_marg": thr_marg,
        "thr_pac": thr_pac,
        "mixed": mixed,
        "n_mix": n_mix,
        "delta_prime": np.array([b["delta_prime"] for b in bounds]),
        "n_acc_mix": np.array([b["n_acc"] for b in bounds]),
        "q": np.array([tp.true_precision(float(t), cfg) for t in thr_marg]),
        "q_pac": np.array([tp.true_precision(float(t), cfg) for t in thr_pac]),
    }


def run_static_config(cfg: SimConfig, settings: StaticSweepSettings = StaticSweepSettings(), seed=0,
                      runs: dict | None = None) -> pd.DataFrame:
    """Evaluate every non-adaptive method at one configuration (notebook 05 procedure).

    Methods (``STATIC_METHODS``): ``no checker`` and ``oracle`` (one row each, ``draw = -1``);
    per calibration draw, ``uncapped marginal`` and ``uncapped PAC`` (rejecting at
    ``1 / cfg.alpha``); ``capped CP`` for each cap in ``settings.caps`` (marginal threshold,
    ``beta_tight`` from the Clopper-Pearson ``delta'``, running rule at ``alpha_in``); and
    ``capped exact q`` at ``settings.cap_main`` (``beta_tight`` from the exact ``q``, at
    ``alpha_tot``, a reference that needs ``q`` known).

    Args:
        cfg: simulation config.
        settings: sweep settings.
        seed: int or sequence of ints.
        runs: optional output of ``draw_static_runs`` for the same ``cfg``, ``settings`` and
            ``seed``, to avoid drawing the runs twice.

    Returns:
        DataFrame with one row per (draw, method, c) and columns ``draw``, ``method``, ``c``
        (NaN for uncapped methods), ``threshold``, ``type_I`` and ``power`` (conditional on the
        draw, over ``runs_per_set`` runs), ``miss`` (exact miss rate of the threshold), ``q``
        (exact), ``delta_prime`` (NaN where not used) and ``n_mix``.
    """
    runs = draw_static_runs(cfg, settings, seed) if runs is None else runs
    cal = static_calibration(cfg, settings, seed)
    rows = []

    def add(draw, method, c, threshold, fn, miss, q, dp):
        t1, pw = fn(runs[False])["validation_rate"], fn(runs[True])["validation_rate"]
        rows.append({"draw": draw, "method": method, "c": c, "threshold": threshold, "type_I": t1,
                     "power": pw, "miss": miss, "q": q, "delta_prime": dp, "n_mix": cal["n_mix"]})

    nan = math.nan
    add(-1, "no checker", nan, -math.inf, lambda r: tp.evaluate_threshold(r, -np.inf, cfg), 1.0, cfg.pi, nan)
    add(-1, "oracle", nan, nan, lambda r: tp.evaluate_oracle(r, cfg), 0.0, 0.0, nan)
    a_in = settings.alpha_in
    for j in range(settings.n_sets):
        lam, lam_p = float(cal["thr_marg"][j]), float(cal["thr_pac"][j])
        dp, q = float(cal["delta_prime"][j]), float(cal["q"][j])
        miss = float(tp.realized_miss(lam, cfg.score_shift))
        add(j, "uncapped marginal", nan, lam, lambda r: tp.evaluate_threshold(r, lam, cfg), miss, q, dp)
        add(j, "uncapped PAC", nan, lam_p, lambda r: tp.evaluate_threshold(r, lam_p, cfg),
            float(tp.realized_miss(lam_p, cfg.score_shift)), float(cal["q_pac"][j]), nan)
        for c in settings.caps:
            beta = tp.beta_factor(dp, c, cfg.kappa, tight=True)
            add(j, "capped CP", float(c), lam,
                lambda r: tp.evaluate_capped(r, lam, c, beta, a_in, cfg), miss, q, dp)
        c = settings.cap_main
        beta = tp.beta_factor(q, c, cfg.kappa, tight=True)
        add(j, "capped exact q", float(c), lam,
            lambda r: tp.evaluate_capped(r, lam, c, beta, settings.alpha_tot, cfg), miss, q, nan)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Union bound
# ---------------------------------------------------------------------------------------------


def union_bound_designs(n_cal: int, n_proposals: int, settings: StaticSweepSettings) -> list[dict]:
    """Feasible certified union-bound designs at one calibration size and run length.

    A design ``delta_U`` from ``settings.delta_u_grid`` is feasible if its inner level
    ``alpha_in = alpha_tot - gamma_U - M * delta_U`` is positive and its PAC rank
    ``k = pac_k(delta_U, gamma_U, n_cal)`` is at most ``n_cal`` (otherwise the threshold is
    infinite and nothing is accepted).

    Args:
        n_cal: violating calibration set size.
        n_proposals: proposals per run ``M``.
        settings: sweep settings (uses ``alpha_tot``, ``gamma_u`` and ``delta_u_grid``).

    Returns:
        list of dicts with ``delta_U``, ``alpha_in`` and ``k``, in grid order.
    """
    out = []
    for d in settings.delta_u_grid:
        a_in = settings.alpha_tot - settings.gamma_u - n_proposals * d
        if a_in <= 0:
            continue
        k = tp.pac_k(d, settings.gamma_u, n_cal)
        if k <= n_cal:
            out.append({"delta_U": float(d), "alpha_in": float(a_in), "k": int(k)})
    return out


def _min_n_for_delta(delta_u: float, gamma_u: float) -> int:
    """Smallest ``n`` with ``pac_k(delta_u, gamma_u, n) <= n``, by exact search.

    ``pac_k <= n`` iff rank ``n`` qualifies, i.e. ``prob_miss_exceeds(delta_u, n, n) <= gamma_u``;
    that probability is ``(1 - delta_u)**n``, decreasing in ``n``, so a doubling search followed by
    bisection finds the boundary.
    """
    def ok(n):
        return tp.prob_miss_exceeds(delta_u, n, n) <= gamma_u

    hi = 1
    while not ok(hi):
        hi *= 2
    lo = hi // 2 + 1 if hi > 1 else 1  # ok(hi // 2) is False when hi > 1
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def min_feasible_n_cal(n_proposals: int, settings: StaticSweepSettings) -> tuple[int | None, float | None]:
    """Smallest calibration size with a feasible union-bound design, over ``delta_u_grid``.

    Args:
        n_proposals: proposals per run ``M``.
        settings: sweep settings.

    Returns:
        ``(n_cal, delta_U)`` for the design that needs the least data, or ``(None, None)`` if no
        ``delta_U`` in the grid has a positive inner level.
    """
    best = (None, None)
    for d in settings.delta_u_grid:
        if settings.alpha_tot - settings.gamma_u - n_proposals * d <= 0:
            continue
        n = _min_n_for_delta(d, settings.gamma_u)
        if best[0] is None or n < best[0]:
            best = (n, float(d))
    return best


def union_bound_frontier(n_cal_grid, m_grid, settings: StaticSweepSettings = StaticSweepSettings()) -> pd.DataFrame:
    """Union-bound feasibility over a grid of calibration sizes and run lengths (theory only).

    Args:
        n_cal_grid: calibration sizes to check.
        m_grid: proposals per run ``M`` to check.
        settings: sweep settings.

    Returns:
        DataFrame with one row per ``(n_cal, M)``: ``feasible``, ``n_designs`` (feasible
        ``delta_U`` values), ``best_alpha_in`` (largest feasible inner level, NaN if none) and its
        ``best_delta_U``; plus, for that ``M``, ``min_n_cal`` (smallest feasible calibration size,
        searched exactly over all integers) and ``min_n_cal_delta_U``.
    """
    rows = []
    for M in m_grid:
        n_min, d_min = min_feasible_n_cal(M, settings)
        for n in n_cal_grid:
            designs = union_bound_designs(n, M, settings)
            best = max(designs, key=lambda d: d["alpha_in"]) if designs else None
            rows.append({"n_cal": int(n), "M": int(M), "feasible": bool(designs), "n_designs": len(designs),
                         "best_alpha_in": best["alpha_in"] if best else math.nan,
                         "best_delta_U": best["delta_U"] if best else math.nan,
                         "min_n_cal": n_min if n_min is not None else math.nan,
                         "min_n_cal_delta_U": d_min if d_min is not None else math.nan})
    return pd.DataFrame(rows)


_UNION_COLUMNS = ["delta_U", "alpha_in", "k", "draw", "threshold", "type_I", "power"]


def run_union_bound(cfg: SimConfig, settings: StaticSweepSettings = StaticSweepSettings(), seed=0,
                    runs: dict | None = None) -> pd.DataFrame:
    """Evaluate the feasible union-bound designs at ``cfg.n_cal`` and ``cfg.n_proposals``.

    For each feasible design, ``n_sets_u`` violating calibration sets give PAC thresholds with
    miss bound ``delta_U`` and failure probability ``gamma_U``; the uncapped rule then rejects at
    ``1 / alpha_in`` (notebook 05, cell 11).

    Args:
        cfg: simulation config.
        settings: sweep settings.
        seed: int or sequence of ints (the same seed as ``run_static_config`` shares its runs).
        runs: optional output of ``draw_static_runs``.

    Returns:
        DataFrame with columns ``delta_U``, ``alpha_in``, ``k``, ``draw``, ``threshold``,
        ``type_I`` and ``power``; empty (with those columns) if no design is feasible.
    """
    designs = union_bound_designs(cfg.n_cal, cfg.n_proposals, settings)
    if not designs:
        return pd.DataFrame(columns=_UNION_COLUMNS)
    runs = draw_static_runs(cfg, settings, seed) if runs is None else runs
    rows = []
    for i, d in enumerate(designs):
        cal_u = tp.draw_calibration(_rng(seed, STATIC_STREAMS["union-bound calibration"], i),
                                    replace(cfg, n_runs=settings.n_sets_u))
        for j, lam in enumerate(tp.pac_threshold(cal_u, d["delta_U"], settings.gamma_u)):
            lam = float(lam)
            t1, pw = (tp.evaluate_capped(runs[h], lam, math.inf, 1.0, d["alpha_in"], cfg)["validation_rate"]
                      for h in (False, True))
            rows.append({**d, "draw": j, "threshold": lam, "type_I": t1, "power": pw})
    return pd.DataFrame(rows, columns=_UNION_COLUMNS)


# ---------------------------------------------------------------------------------------------
# Adaptive sweeps (notebook 06 procedure)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AdaptiveSweepSettings:
    """Monte Carlo sizes and method parameters for ``run_adaptive_config``.

    Attributes:
        n_sets: calibration draws per configuration.
        runs_per_set: deployment runs per world, shared by every draw and scheme.
        n_pilot: runs per pilot batch (A sets per-state thresholds, B bounds ``q``); the pilot
            uses ``2 * n_pilot * M`` labelled proposals.
        adapt_cap: adaptation saturates after this many rejections; ``S = adapt_cap + 1`` strata.
        delta: checker miss-rate target.
        alpha_tot: certified level of the capped method.
        gamma_q: error level of the bound on ``q`` (split over strata for per-state calibration).
        cap: e-value cap ``c``.
        n_mix_ratio: static mixed-set size as a multiple of ``n_cal``.
    """

    n_sets: int = 30
    runs_per_set: int = 10_000
    n_pilot: int = 500
    adapt_cap: int = 5
    delta: float = 0.05
    alpha_tot: float = 0.10
    gamma_q: float = 0.02
    cap: float = 5
    n_mix_ratio: int = 5

    @property
    def alpha_in(self) -> float:
        """Inner level of the capped method, ``alpha_tot - gamma_q``."""
        return self.alpha_tot - self.gamma_q


def run_adaptive_oracle(noise: tp.AdaptiveNoise, cfg: SimConfig, h_true: bool, adapt: AdaptConfig) -> tp.AdaptiveRuns:
    """The oracle checker (accept iff valid) against the adaptive designer.

    Same as ``toy_popper.run_adaptive``, except that the checker accepts exactly the valid
    proposals, so the designer's rejection count is the number of violators proposed so far.

    Args:
        noise: output of ``draw_adaptive_noise``.
        cfg: simulation config.
        h_true: False for the H0-true world, True for the H-true world.
        adapt: adaptation parameters.

    Returns:
        ``AdaptiveRuns`` with ``accepted == ~violating``.
    """
    n_runs, M = noise.z.shape
    violating = np.empty((n_runs, M), dtype=bool)
    scores = np.empty((n_runs, M))
    state = np.empty((n_runs, M), dtype=np.int64)
    r = np.zeros(n_runs, dtype=np.int64)
    for i in range(M):
        state[:, i] = r
        violating[:, i], scores[:, i] = tp._adaptive_round(noise, cfg, adapt, i, r)
        r = r + violating[:, i]
    p = tp._p_values_from_noise(noise, violating, cfg, h_true)
    return tp.AdaptiveRuns(violating=violating, p=p, log_e=tp._log_e(p, cfg), scores=scores,
                           accepted=~violating, state=state)


def certificate_void(cfg: SimConfig, adapt: AdaptConfig, pol: np.ndarray, dp) -> bool:
    """Whether the capped method's condition ``q <= delta'`` fails for some history.

    True if some round ``i`` and reachable state ``r <= i`` has exact ``q`` (from
    ``true_precision_state`` at threshold ``pol[i, r]``) above its bound ``dp[i, r]``, as in
    notebook 06.

    Args:
        cfg: simulation config.
        adapt: adaptation parameters (``blind`` respected).
        pol: float array of shape ``(M, S)``, the threshold policy.
        dp: bounds on ``q``, broadcastable to ``(M, S)``.

    Returns:
        bool.
    """
    M, S = pol.shape
    dp = np.broadcast_to(np.asarray(dp, dtype=float), (M, S))
    for i in range(M):
        for r in range(min(i, S - 1) + 1):
            if tp.true_precision_state(float(pol[i, r]), cfg, adapt, r) > dp[i, r]:
                return True
    return False


def run_adaptive_config(cfg: SimConfig, adapt: AdaptConfig,
                        settings: AdaptiveSweepSettings = AdaptiveSweepSettings(), seed=0) -> pd.DataFrame:
    """Evaluate the static, per-state and blind schemes against one adaptive designer.

    Notebook 06's procedure: per calibration draw, a static marginal threshold from ``cfg.n_cal``
    labelled violators with a Clopper-Pearson ``delta'`` from a mixed set of
    ``n_mix_ratio * n_cal``; two pilot batches of ``n_pilot`` runs under the static policy, giving
    per-state thresholds (batch A) and per-state ``delta'_r`` at level ``gamma_q / S`` (batch B);
    and the blind designer under the static policy. Each scheme is evaluated with the uncapped
    rule (``1 / cfg.alpha``) and the capped rule (cap ``c``, ``beta_tight``, running rule at
    ``alpha_in``; per-state ``beta`` for the per-state scheme). The oracle checker is run once
    under the same (non-blind) designer.

    Deployment noise depends only on ``seed`` and ``settings``, not on ``adapt``, so calling this
    with the same seed for several adaptation settings gives paired comparisons, and the blind
    scheme's results are then identical across them.

    Args:
        cfg: simulation config.
        adapt: adaptation parameters; ``adapt.adapt_cap`` must equal ``settings.adapt_cap``.
        settings: sweep settings.
        seed: int or sequence of ints.

    Returns:
        DataFrame with one row per (draw, scheme, method): ``draw`` (-1 for the oracle),
        ``scheme`` (``static``, ``per state``, ``blind``, ``oracle``), ``method`` (``uncapped`` or
        ``capped``; the oracle is uncapped only), ``type_I``, ``power``, ``miss`` and ``q``
        (realized, in the H0-true deployment runs), ``void`` (certificate void, NaN for the
        oracle), ``delta_prime`` (scalar bound, NaN for per state and oracle), ``n_inf``
        (infinite thresholds) and ``labelled`` (labelled proposals used; for per state, the
        ``2 * n_pilot * M`` pilot proposals, as in notebook 06).
    """
    if adapt.adapt_cap != settings.adapt_cap:
        raise ValueError(f"adapt.adapt_cap = {adapt.adapt_cap} but settings.adapt_cap = {settings.adapt_cap}")
    S = settings.adapt_cap + 1
    M = cfg.n_proposals
    st = ADAPTIVE_STREAMS
    noise = {h: tp.draw_adaptive_noise(_rng(seed, st["H deployment" if h else "H0 deployment"]),
                                       settings.runs_per_set, M) for h in (False, True)}
    cal_v = tp.draw_calibration(_rng(seed, st["violating calibration"]), replace(cfg, n_runs=settings.n_sets))
    thr_marg = tp.conformal_threshold(cal_v, settings.delta)
    n_mix = settings.n_mix_ratio * cfg.n_cal
    rng_mix = _rng(seed, st["mixed calibration"])
    mixed = [tp.draw_mixed_calibration(rng_mix, cfg, n_mix) for _ in range(settings.n_sets)]
    dp_static = np.array([tp.precision_upper_bound(*mixed[j], float(thr_marg[j]), settings.gamma_q)["delta_prime"]
                          for j in range(settings.n_sets)])
    labelled = {"static": cfg.n_cal + n_mix, "blind": cfg.n_cal + n_mix,
                "per state": 2 * settings.n_pilot * M, "oracle": math.nan}

    def beta_of(dp):
        return np.vectorize(lambda d: tp.beta_factor(float(d), settings.cap, cfg.kappa, tight=True),
                            otypes=[float])(dp)

    rows = []
    o = {h: run_adaptive_oracle(noise[h], cfg, h, adapt) for h in (False, True)}
    ev0 = tp.evaluate_adaptive(o[False], cfg, n_strata=S)
    rows.append({"draw": -1, "scheme": "oracle", "method": "uncapped",
                 "type_I": ev0["validation_rate"],
                 "power": tp.evaluate_adaptive(o[True], cfg, n_strata=S)["validation_rate"],
                 "miss": ev0["miss"], "q": ev0["q"], "void": math.nan, "delta_prime": math.nan,
                 "n_inf": 0, "labelled": labelled["oracle"]})

    for j in range(settings.n_sets):
        lam = float(thr_marg[j])
        pol_static = tp.static_policy(lam, M, S)
        pA = tp.run_adaptive(tp.draw_adaptive_noise(_rng(seed, st["pilot A"], j), settings.n_pilot, M),
                             cfg, False, adapt, pol_static)
        pB = tp.run_adaptive(tp.draw_adaptive_noise(_rng(seed, st["pilot B"], j), settings.n_pilot, M),
                             cfg, False, adapt, pol_static)
        lam_state, _ = tp.calibrate_by_state(pA, settings.delta, S)
        pol_state = tp.state_policy(lam_state, M)
        dp_state = tp.precision_bounds(pB, pol_state, "state", S, settings.gamma_q / S)[0]

        schemes = {  # name: (adaptation, policy, δ' scalar or (1, S) table, thresholds)
            "static": (adapt, pol_static, float(dp_static[j]), [lam]),
            "per state": (adapt, pol_state, dp_state[None, :], lam_state),
            "blind": (replace(adapt, blind=True), pol_static, float(dp_static[j]), [lam]),
        }
        for scheme, (ad, pol, dp, lams) in schemes.items():
            beta_tab = beta_of(dp)
            res, diag = {}, None
            for h in (False, True):
                ar = tp.run_adaptive(noise[h], cfg, h, ad, pol)
                ev = tp.evaluate_adaptive(ar, cfg, n_strata=S)
                beta = float(beta_tab) if np.ndim(dp) == 0 else tp.beta_per_proposal(ar, beta_tab, S)
                res[("uncapped", h)] = ev["validation_rate"]
                res[("capped", h)] = float(tp.validate_capped(ar.log_e, ar.accepted, settings.cap, beta,
                                                              settings.alpha_in).mean())
                if not h:
                    diag = ev
            base = {"draw": j, "scheme": scheme, "miss": diag["miss"], "q": diag["q"],
                    "void": certificate_void(cfg, ad, pol, dp),
                    "delta_prime": dp if np.ndim(dp) == 0 else math.nan,
                    "n_inf": int(np.isinf(lams).sum()), "labelled": labelled[scheme]}
            for method in ("uncapped", "capped"):
                rows.append({**base, "method": method, "type_I": res[(method, False)], "power": res[(method, True)]})
    cols = ["draw", "scheme", "method", "type_I", "power", "miss", "q", "void", "delta_prime", "n_inf", "labelled"]
    return pd.DataFrame(rows)[cols]
