"""Generate publication-quality vector PDF figures for report/main.tex.

Reproduces the exact simulations (identical seeds and parameters to notebooks 03, 05, 06,
and 08) and the development-bank scores in results/popper/phase2_bank_scores.jsonl, saving
crisp, readable PDF figures into report/figures/.

Usage:
    MPLCONFIGDIR=/tmp/mpl uv run --offline --no-project --with numpy --with pandas \
        --with matplotlib python3 report/make_figures.py
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import toy_popper as tp
from toy_popper import AdaptConfig, SimConfig

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic typography matching LaTeX Latin Modern / STIX math.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})

TEXT = "#1a1a1a"
TEXT_2 = "#555555"
GRID = "#e5e5e5"
SPINE = "#aaaaaa"

# Consistent Okabe-Ito-inspired / validated palette across all report figures.
C_BLUE = "#257de0"
C_ORANGE = "#f47230"
C_GREEN = "#008a17"
C_TEAL = "#00a686"
C_AMBER = "#e69f00"
C_PINK = "#d95f9c"
C_RED = "#d9383a"
C_GREY = "#595959"


def style_ax(ax, grid_axis="both"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=TEXT_2)


def make_fig1():
    """Figure 1: Fixed vs. conformal threshold under score shift (seed 600, notebook 03)."""
    print("Generating fig1_fixed_vs_conformal.pdf ...")
    seed = 600
    s_grid = [-1.0, -0.5, 0.0, 0.5, 1.0]
    delta = 0.05
    r0 = tp.reference_r0(delta)
    cfg = SimConfig()
    worlds = {"H0 true": (0, False), "H true": (1, True)}
    conf_key, fixed_key = f"conformal δ={delta:g}", f"fixed r0={r0:.3f}"
    labels = {"no checker": "no checker", fixed_key: "fixed threshold", conf_key: "conformal", "oracle": "oracle"}

    rows = []
    for s in s_grid:
        cfg_s = replace(cfg, score_shift=s)
        for world, (stream, h_true) in worlds.items():
            rng = np.random.default_rng([seed, stream])
            res = tp.simulate_world(rng, cfg_s, h_true, deltas=[delta], fixed_thresholds=[r0])
            for m, r in res.items():
                rows.append({"shift": s, "world": world, "method": labels[m],
                             "rate": r["validation_rate"], "miss": r["P(acc|viol)"]})
    t = pd.DataFrame(rows).set_index(["world", "method", "shift"]).sort_index()

    def ser(world, method, col):
        return 100.0 * t.loc[(world, method), col].reindex(s_grid).to_numpy()

    colors = {"conformal": C_BLUE, "no checker": C_ORANGE, "oracle": C_TEAL, "fixed threshold": C_AMBER}
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.15))

    # (a) Miss rate
    ax = axes[0]
    s_fine = np.linspace(-1.0, 1.0, 200)
    ax.plot(s_fine, [100.0 * tp.fixed_miss_theory(r0, s) for s in s_fine],
            color=colors["fixed threshold"], lw=1.4, ls="--", zorder=2)
    ax.plot(s_grid, ser("H0 true", "fixed threshold", "miss"), ls="none", marker="^", ms=6.5,
            color=colors["fixed threshold"], mec="white", mew=0.9, zorder=3)
    ax.plot(s_grid, ser("H0 true", "conformal", "miss"), color=colors["conformal"], lw=1.8,
            marker="o", ms=6.0, mec="white", mew=0.9, zorder=3)
    ax.axhline(100.0 * delta, color=TEXT_2, lw=0.9, ls=":", zorder=1)
    ax.text(-1.0, 100.0 * delta + 0.6, r"$\delta = 5\%$", color=TEXT_2, fontsize=8.3, va="bottom")
    ax.set_title(r"(a) Miss rate $\mathbb{P}(\mathrm{accept}\mid \mathrm{violating})$", loc="left", color=TEXT)
    ax.set_ylabel("%", color=TEXT)

    # (b) Type-I error
    ax = axes[1]
    y_none = ser("H0 true", "no checker", "rate")[0]
    y_orac = ser("H0 true", "oracle", "rate")[0]
    ax.axhline(y_none, color=colors["no checker"], lw=1.6, ls="-", zorder=2)
    ax.text(1.0, y_none - 1.5, "no checker", color=TEXT, fontsize=8.0, ha="right", va="top")
    ax.axhline(y_orac, color=colors["oracle"], lw=1.6, ls="-.", zorder=2)
    ax.text(1.0, y_orac - 0.8, "oracle", color=TEXT, fontsize=8.0, ha="right", va="top")
    ax.plot(s_grid, ser("H0 true", "fixed threshold", "rate"), color=colors["fixed threshold"], lw=1.8,
            marker="^", ms=6.5, mec="white", mew=0.9, zorder=3)
    ax.plot(s_grid, ser("H0 true", "conformal", "rate"), color=colors["conformal"], lw=1.8,
            marker="o", ms=6.0, mec="white", mew=0.9, zorder=3)
    ax.axhline(10.0, color=TEXT_2, lw=0.9, ls="--", zorder=1)
    ax.text(-1.0, 11.2, r"nominal $\alpha = 10\%$", color=TEXT_2, fontsize=8.0, va="bottom")
    ax.set_ylim(0, 74)
    ax.set_title(r"(b) Type-I error ($H_0$ true)", loc="left", color=TEXT)
    ax.set_ylabel("%", color=TEXT)

    # (c) Power
    ax = axes[2]
    y_none_p = ser("H true", "no checker", "rate")[0]
    y_orac_p = ser("H true", "oracle", "rate")[0]
    ax.axhline(y_none_p, color=colors["no checker"], lw=1.6, ls="-", zorder=2)
    ax.text(-1.0, y_none_p - 2.0, "no checker", color=TEXT, fontsize=8.0, ha="left", va="top")
    ax.axhline(y_orac_p, color=colors["oracle"], lw=1.6, ls="-.", zorder=2)
    ax.text(-1.0, y_orac_p + 1.5, "oracle", color=TEXT, fontsize=8.0, ha="left", va="bottom")
    ax.plot(s_grid, ser("H true", "fixed threshold", "rate"), color=colors["fixed threshold"], lw=1.8,
            marker="^", ms=6.5, mec="white", mew=0.9, zorder=3)
    ax.plot(s_grid, ser("H true", "conformal", "rate"), color=colors["conformal"], lw=1.8,
            marker="o", ms=6.0, mec="white", mew=0.9, zorder=3)
    ax.set_ylim(0, 104)
    ax.set_title(r"(c) Power ($H$ true)", loc="left", color=TEXT)
    ax.set_ylabel("%", color=TEXT)

    for ax in axes:
        ax.set_xticks(s_grid)
        ax.set_xlabel(r"score shift $s$", color=TEXT)
        style_ax(ax)

    handles = [
        Line2D([], [], color=colors["no checker"], lw=1.8, label="no checker"),
        Line2D([], [], color=colors["fixed threshold"], lw=1.8, marker="^", ms=6.5, mec="white",
               label=r"fixed threshold ($r_0 = 1.645$)"),
        Line2D([], [], color=colors["conformal"], lw=1.8, marker="o", ms=6.0, mec="white",
               label=r"conformal ($\delta = 0.05$)"),
        Line2D([], [], color=colors["oracle"], lw=1.8, ls="-.", label="oracle"),
        Line2D([], [], color=colors["fixed threshold"], lw=1.4, ls="--",
               label=r"theory: $1 - \Phi(r_0 - s)$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               columnspacing=1.1, handletextpad=0.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.11, 1, 1.0), w_pad=1.2)
    fig.savefig(OUT_DIR / "fig1_fixed_vs_conformal.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    """Figure 2: Capped e-values vs. cap c (seed 602, notebook 05; Theorem 7 beta only)."""
    print("Generating fig2_capped_vs_c.pdf ...")
    seed = 602
    alpha_tot, gamma_q = 0.10, 0.02
    alpha_in = alpha_tot - gamma_q
    delta_thr, gamma_thr = 0.05, 0.10
    n_mix = 500
    caps = [2, 3, 5, 10, 20]
    n_sets = 200
    runs_per_set = 20_000
    gamma_u = 0.02
    delta_u_grid = [0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035]
    n_sets_u = 50

    cfg = SimConfig()
    cfg_b = replace(cfg, n_runs=runs_per_set)
    M = cfg.n_proposals
    streams = {"H0": 0, "H": 1, "cal_v": 2, "mix": 3, "u": 4}

    runs0 = tp.draw_runs(np.random.default_rng([seed, streams["H0"]]), cfg_b, h_true=False)
    runs1 = tp.draw_runs(np.random.default_rng([seed, streams["H"]]), cfg_b, h_true=True)

    cal_v = tp.draw_calibration(np.random.default_rng([seed, streams["cal_v"]]),
                                replace(cfg, n_runs=n_sets))
    thr_by_rule = {
        "marginal": tp.conformal_threshold(cal_v, delta_thr),
        "PAC": tp.pac_threshold(cal_v, delta_thr, gamma_thr),
    }
    rng_mix = np.random.default_rng([seed, streams["mix"]])
    mixed = [tp.draw_mixed_calibration(rng_mix, cfg, n_mix) for _ in range(n_sets)]

    rows = []
    for rule in ("marginal", "PAC"):
        for i in range(n_sets):
            lam = float(thr_by_rule[rule][i])
            d_cp = tp.precision_upper_bound(*mixed[i], lam, gamma_q)["delta_prime"]
            q_true = tp.true_precision(lam, cfg)
            for c in caps:
                for label, d_use, a_in in [("cp", d_cp, alpha_in), ("exact", q_true, alpha_tot)]:
                    beta = tp.beta_factor(d_use, c, cfg.kappa, True)
                    t1 = tp.evaluate_capped(runs0, lam, c, beta, a_in, cfg_b, "running")["validation_rate"]
                    pw = tp.evaluate_capped(runs1, lam, c, beta, a_in, cfg_b, "running")["validation_rate"]
                    rows.append({"method": label, "rule": rule, "c": c, "type_I": t1, "power": pw})
            if rule == "marginal":
                t1 = tp.evaluate_threshold(runs0, lam, cfg_b)["validation_rate"]
                pw = tp.evaluate_threshold(runs1, lam, cfg_b)["validation_rate"]
                rows.append({"method": "uncapped", "rule": rule, "c": math.inf, "type_I": t1, "power": pw})
    means = pd.DataFrame(rows).groupby(["method", "rule", "c"])[["type_I", "power"]].mean()

    oracle_t1 = tp.evaluate_oracle(runs0, cfg_b)["validation_rate"]
    oracle_pw = tp.evaluate_oracle(runs1, cfg_b)["validation_rate"]

    # Best union bound at n_cal = 2,000 (exact stream index from notebook 05)
    feasible = []
    for n in [100, 1000, 2000, 5000]:
        for d_u in delta_u_grid:
            a_in_u = alpha_tot - gamma_u - M * d_u
            if a_in_u > 0 and tp.pac_k(d_u, gamma_u, n) <= n:
                feasible.append((n, d_u, a_in_u))
    u_rows = []
    for j, (n, d_u, a_in_u) in enumerate(feasible):
        if n != 2000:
            continue
        cal_u = tp.draw_calibration(np.random.default_rng([seed, streams["u"], j]),
                                    replace(cfg, n_cal=n, n_runs=n_sets_u))
        for lam in tp.pac_threshold(cal_u, d_u, gamma_u):
            t1 = tp.evaluate_capped(runs0, float(lam), math.inf, 1.0, a_in_u, cfg_b)["validation_rate"]
            pw = tp.evaluate_capped(runs1, float(lam), math.inf, 1.0, a_in_u, cfg_b)["validation_rate"]
            u_rows.append({"delta_U": d_u, "type_I": t1, "power": pw})
    u_df = pd.DataFrame(u_rows).groupby("delta_U")[["type_I", "power"]].mean()
    best_du = u_df["power"].idxmax()
    u2000 = u_df.loc[best_du]

    unc_m = means.loc[("uncapped", "marginal", math.inf)]
    print(f"  Check fig2 CP marginal c=5: Type-I={100*means.loc[('cp','marginal',5),'type_I']:.2f}%, "
          f"power={100*means.loc[('cp','marginal',5),'power']:.1f}%; "
          f"union 2000 (d_U={best_du}): Type-I={100*u2000['type_I']:.2f}%, power={100*u2000['power']:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))
    for ax, col, title in [(axes[0], "power", r"(a) Mean conditional power ($H$ true)"),
                           (axes[1], "type_I", r"(b) Mean conditional Type-I error ($H_0$ true)")]:
        for method, color, marker in [("cp", C_GREEN, "o"), ("exact", C_RED, "D")]:
            for rule, ls in [("marginal", "-"), ("PAC", "--")]:
                y = [100.0 * means.loc[(method, rule, c), col] for c in caps]
                ax.plot(caps, y, color=color, ls=ls, lw=1.8, marker=marker, ms=5.8,
                        mec="white", mew=0.8, zorder=3)
        ax.axhline(100.0 * unc_m[col], color=C_BLUE, ls="-", lw=1.4, zorder=2)
        ax.axhline(100.0 * (oracle_pw if col == "power" else oracle_t1), color=C_TEAL, ls="-.", lw=1.4, zorder=2)
        ax.axhline(100.0 * u2000[col], color=TEXT_2, ls=":", lw=1.5, zorder=2)

        if col == "power":
            ax.text(20, 100.0 * oracle_pw + 1.5, "oracle checker", color=TEXT, fontsize=8.0, ha="right", va="bottom")
            ax.text(20, 100.0 * unc_m["power"] + 1.5, "uncapped, marginal", color=TEXT, fontsize=8.0, ha="right", va="bottom")
            ax.text(20, 100.0 * u2000["power"] + 1.5, r"best union bound ($n = 2{,}000$)", color=TEXT, fontsize=8.0,
                    ha="right", va="bottom")
            ax.set_ylim(0, 98)
        else:
            ax.axhline(10.0, color=TEXT, ls="--", lw=0.9, zorder=1)
            ax.text(2, 10.2, r"certified level $\alpha_{\mathrm{tot}} = 10\%$", color=TEXT, fontsize=8.2, va="bottom")
            ax.set_ylim(0, 11.4)

        ax.set_xscale("log")
        ax.set_xticks(caps)
        ax.set_xticklabels([str(c) for c in caps])
        ax.minorticks_off()
        ax.set_xlabel(r"e-value cap $c$ (log scale)", color=TEXT)
        ax.set_ylabel("%", color=TEXT)
        ax.set_title(title, loc="left", color=TEXT)
        style_ax(ax)

    handles = [
        Line2D([], [], color=C_GREEN, marker="o", ms=5.8, mec="white", lw=1.8,
               label=r"capped, Clopper--Pearson $\delta'$ (certified)"),
        Line2D([], [], color=C_RED, marker="D", ms=5.5, mec="white", lw=1.8,
               label=r"capped, exact $q$ (oracle for $q$)"),
        Line2D([], [], color=TEXT, ls="-", lw=1.6, label=r"solid: marginal $\hat\lambda$"),
        Line2D([], [], color=TEXT, ls="--", lw=1.6, label=r"dashed: PAC $\hat\lambda$"),
        Line2D([], [], color=C_BLUE, ls="-", lw=1.4, label="uncapped, marginal (not certified)"),
        Line2D([], [], color=C_TEAL, ls="-.", lw=1.4, label="oracle checker (uncapped)"),
        Line2D([], [], color=TEXT_2, ls=":", lw=1.5,
               label=rf"union bound, $n = 2{{,}}000$ ($\delta_U = {best_du:g}$)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               columnspacing=1.2, handletextpad=0.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.19, 1, 1.0), w_pad=1.6)
    fig.savefig(OUT_DIR / "fig2_capped_vs_c.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    """Figure 3 (top & bottom): Adaptive designer (seed 603, notebook 06)."""
    print("Generating fig3a_static_breaks.pdf and fig3b_adaptive_fixes.pdf ...")
    seed = 603
    delta, gamma_pac = 0.05, 0.10
    alpha_tot, gamma_q = 0.10, 0.02
    alpha_in = alpha_tot - gamma_q
    cap = 5
    n_mix = 500
    adapt_cap = 5
    S = adapt_cap + 1
    settings = {
        "none": (0.0, 0.0),
        "inflate 0.2": (0.2, 0.0),
        "inflate 0.4": (0.4, 0.0),
        "inflate 0.8": (0.8, 0.0),
        "persist 0.03": (0.0, 0.03),
        "persist 0.06": (0.0, 0.06),
        "both 0.4 / 0.06": (0.4, 0.06),
    }
    n_sets, runs_per_set, n_pilot = 50, 20_000, 500
    cfg = SimConfig()
    M = cfg.n_proposals
    streams = {"H0": 0, "H": 1, "cal_v": 2, "mix": 3, "pilot A": 4, "pilot B": 5}
    schemes = ["static", "pooled pilot", "per round", "per state", "blind"]

    def rng(*keys):
        return np.random.default_rng([seed, *keys])

    noise = {h: tp.draw_adaptive_noise(rng(streams["H" if h else "H0"]), runs_per_set, M) for h in (False, True)}
    cal_v = tp.draw_calibration(rng(streams["cal_v"]), replace(cfg, n_runs=n_sets))
    thr_marg = tp.conformal_threshold(cal_v, delta)
    thr_pac = tp.pac_threshold(cal_v, delta, gamma_pac)
    rng_mix = rng(streams["mix"])
    mixed = [tp.draw_mixed_calibration(rng_mix, cfg, n_mix) for _ in range(n_sets)]
    dp_static = np.array([tp.precision_upper_bound(*mixed[j], float(thr_marg[j]), gamma_q)["delta_prime"]
                          for j in range(n_sets)])
    pilot_noise = {b: [tp.draw_adaptive_noise(rng(streams[f"pilot {b}"], j), n_pilot, M) for j in range(n_sets)]
                   for b in "AB"}

    def beta_table(dp):
        return np.vectorize(lambda d: tp.beta_factor(float(d), cap, cfg.kappa, tight=True), otypes=[float])(dp)

    def run_scheme(adapt, pol, dp, capped=True):
        out, diag = {}, None
        bt = beta_table(dp) if capped else None
        for h in (False, True):
            r = tp.run_adaptive(noise[h], cfg, h, adapt, pol)
            ev = tp.evaluate_adaptive(r, cfg, n_strata=S)
            out[("uncapped", h)] = ev["validation_rate"]
            if capped:
                beta = float(bt) if np.ndim(dp) == 0 else tp.beta_per_proposal(r, bt, S)
                out[("capped", h)] = float(tp.validate_capped(r.log_e, r.accepted, cap, beta, alpha_in).mean())
            if not h:
                diag = ev
        return out, diag

    rows = []
    for setting, (rho, eta) in settings.items():
        adapt = AdaptConfig(rho=rho, eta=eta, adapt_cap=adapt_cap)
        for j in range(n_sets):
            lam_m, lam_p = float(thr_marg[j]), float(thr_pac[j])
            pol_static = tp.static_policy(lam_m, M, S)
            pA = tp.run_adaptive(pilot_noise["A"][j], cfg, False, adapt, pol_static)
            pB = tp.run_adaptive(pilot_noise["B"][j], cfg, False, adapt, pol_static)

            lam_pool = tp.calibrate_pooled(pA, delta)
            pol_pool = tp.static_policy(lam_pool, M, S)
            dp_pool = float(tp.precision_bounds(pB, pol_pool, "all", S, gamma_q)[0][0])

            lam_round, _ = tp.calibrate_by_round(pilot_noise["A"][j], cfg, adapt, delta, S)
            pol_round = tp.round_policy(lam_round, S)
            pB_round = tp.run_adaptive(pilot_noise["B"][j], cfg, False, adapt, pol_round)
            dp_round = tp.precision_bounds(pB_round, pol_round, "round", S, gamma_q / M)[0]

            lam_state, _ = tp.calibrate_by_state(pA, delta, S)
            pol_state = tp.state_policy(lam_state, M)
            dp_state = tp.precision_bounds(pB, pol_state, "state", S, gamma_q / S)[0]

            sch_map = {
                "static": (adapt, pol_static, dp_static[j]),
                "pooled pilot": (adapt, pol_pool, dp_pool),
                "per round": (adapt, pol_round, dp_round[:, None]),
                "per state": (adapt, pol_state, dp_state[None, :]),
                "blind": (replace(adapt, blind=True), pol_static, dp_static[j]),
            }
            for sc, (ad, pol, dp) in sch_map.items():
                res, diag = run_scheme(ad, pol, dp)
                base = {"setting": setting, "draw": j, "scheme": sc, "miss": diag["miss"], "q": diag["q"],
                        "delta_prime": float(dp) if np.ndim(dp) == 0 else np.nan}
                for method in ("uncapped", "capped"):
                    rows.append({**base, "method": method, "type_I": res[(method, False)],
                                 "power": res[(method, True)]})
            res, diag = run_scheme(adapt, tp.static_policy(lam_p, M, S), None, capped=False)
            rows.append({"setting": setting, "draw": j, "scheme": "static PAC", "miss": diag["miss"],
                         "q": diag["q"], "delta_prime": np.nan, "method": "uncapped",
                         "type_I": res[("uncapped", False)], "power": res[("uncapped", True)]})
    df = pd.DataFrame(rows)

    def per_set(scheme, method, col):
        return df[(df.scheme == scheme) & (df.method == method)].groupby("setting", sort=False)[col].mean()

    print(f"  Check fig3 static both Type-I={100*per_set('static','capped','type_I')['both 0.4 / 0.06']:.1f}%, "
          f"per-state inflate 0.4 power={100*per_set('per state','capped','power')['inflate 0.4']:.1f}%")

    # --- Figure 3a: static breaks ---
    infl = ["none", "inflate 0.2", "inflate 0.4", "inflate 0.8"]
    rhos = [settings[s][0] for s in infl]
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.0))

    def pline(ax, y, color, marker, filled=True, ls="-", label=None):
        ax.plot(rhos, 100.0 * np.asarray(y), color=color, ls=ls, lw=1.8, marker=marker, ms=6.0,
                mfc=color if filled else "white", mec=color, mew=1.3, zorder=3, label=label)

    ax = axes[0]
    pline(ax, per_set("static", "uncapped", "miss")[infl], C_BLUE, "o", label="marginal")
    pline(ax, per_set("static PAC", "uncapped", "miss")[infl], C_PINK, "s", label="PAC")
    ax.axhline(5.0, color=TEXT, ls="--", lw=0.9, zorder=1, label=r"target $\delta = 5\%$")
    ax.set_title(r"(a) Miss rate $\mathbb{P}(\mathrm{accept}\mid \mathrm{violating})$", loc="left", color=TEXT)

    ax = axes[1]
    pline(ax, per_set("static", "uncapped", "q")[infl], C_BLUE, "o", label=r"realized $q$ (marginal)")
    pline(ax, per_set("static", "uncapped", "delta_prime")[infl], TEXT_2, "None", ls="--",
          label=r"mean static bound $\delta'$")
    ax.set_title(r"(b) Violating share $q$ vs. bound $\delta'$", loc="left", color=TEXT)

    ax = axes[2]
    pline(ax, per_set("static", "uncapped", "type_I")[infl], C_BLUE, "o", label="uncapped, marginal")
    pline(ax, per_set("static PAC", "uncapped", "type_I")[infl], C_PINK, "s", label="uncapped, PAC")
    pline(ax, per_set("static", "capped", "type_I")[infl], C_BLUE, "o", filled=False, ls="--",
          label="capped, static")
    ax.axhline(10.0, color=TEXT, ls="--", lw=0.9, zorder=1, label=r"level $\alpha_{\mathrm{tot}} = 10\%$")
    ax.set_title(r"(c) Type-I error ($H_0$ true)", loc="left", color=TEXT)

    for ax in axes:
        ax.set_xticks(rhos)
        ax.set_xlabel(r"score inflation $\rho$ ($\eta = 0$)", color=TEXT)
        ax.set_ylabel("%", color=TEXT)
        ax.set_ylim(0, None)
        ax.legend(frameon=False, fontsize=7.8, loc="upper left", handlelength=1.8)
        style_ax(ax)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT_DIR / "fig3a_static_breaks.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3b: adaptive schemes ---
    scheme_style = {
        "static": (C_BLUE, "o"),
        "pooled pilot": (C_AMBER, "s"),
        "per round": (C_RED, "^"),
        "per state": (C_GREEN, "D"),
        "blind": (C_GREY, "v"),
    }
    xlabels = ["none", "inflate\n0.2", "inflate\n0.4", "inflate\n0.8",
               "persist\n0.03", "persist\n0.06", "both\n0.4 / 0.06"]
    xs = np.arange(len(settings))
    offsets = np.linspace(-0.28, 0.28, len(schemes))

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.35))
    for ax, col, title in [(axes[0], "type_I", r"(a) Capped Type-I error ($H_0$ true)"),
                           (axes[1], "power", r"(b) Capped power ($H$ true)")]:
        for off, sc in zip(offsets, schemes):
            color, marker = scheme_style[sc]
            g = df[(df.scheme == sc) & (df.method == "capped")].groupby("setting", sort=False)[col]
            mean = 100.0 * g.mean().reindex(list(settings))
            lo = 100.0 * g.quantile(0.05).reindex(list(settings))
            hi = 100.0 * g.quantile(0.95).reindex(list(settings))
            ax.vlines(xs + off, lo, hi, color=color, lw=1.6, alpha=0.5, zorder=2, clip_on=False)
            ax.plot(xs + off, mean, ls="none", marker=marker, ms=5.8, color=color,
                    mec="white", mew=0.8, zorder=3, clip_on=False)
        if col == "type_I":
            ax.axhline(10.0, color=TEXT, ls="--", lw=0.9, zorder=1)
            ax.text(-0.45, 10.6, r"certified level $\alpha_{\mathrm{tot}} = 10\%$", color=TEXT, fontsize=8.2, va="bottom")
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=8.0)
        ax.set_xlabel(r"adaptation setting ($\rho$: inflation, $\eta$: persistence)", color=TEXT)
        ax.set_ylabel("%", color=TEXT)
        ax.set_ylim(0, None)
        ax.set_title(title, loc="left", color=TEXT)
        style_ax(ax, grid_axis="y")

    handles = [
        Line2D([], [], ls="none", marker=scheme_style[s][1], ms=6.2, color=scheme_style[s][0],
               mec="white", label=s)
        for s in schemes
    ]
    handles.append(Line2D([], [], color=TEXT_2, lw=1.6, alpha=0.6, label="5th--95th pct."))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               columnspacing=1.0, handletextpad=0.4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.11, 1, 1.0), w_pad=1.4)
    fig.savefig(OUT_DIR / "fig3b_adaptive_fixes.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4_and_fig5():
    """Figures 4 & 5: Trajectory calibration vs. checker and mismatched nulls (seed 605, notebook 08)."""
    print("Generating fig4_trajectory_checker.pdf and fig5_trajectory_mismatch.pdf ...")
    seed = 605
    alpha = 0.10
    alpha_in, gamma = 0.08, 0.02
    r0 = tp.reference_r0(0.05)
    checker_levels = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    n_traj = 200
    n_sets = 200
    n_sets_c = 100
    runs_deploy = 100_000
    cfg = SimConfig()
    log_tau_10 = math.log(1.0 / alpha)
    streams = {"H0": 0, "H": 1, "cal": 2, "m_H0": 4, "m_H": 5, "m_cal": 6}

    def rng(*keys):
        return np.random.default_rng([seed, *keys])

    def peak(runs, lam):
        acc = ~runs.violating if lam is None else tp.checker_accept(runs, lam)
        return tp.run_statistic(runs.log_e, acc)

    def evaluate(s_cal, s0, s1):
        out = {}
        for rule, a, g in [("marginal", alpha, None), ("PAC", alpha_in, gamma)]:
            t_hat = tp.trajectory_threshold(s_cal, a, g)
            t1 = tp.trajectory_validate(s0[None, :], t_hat[:, None]).mean(axis=1)
            pw = tp.trajectory_validate(s1[None, :], t_hat[:, None]).mean(axis=1)
            out[rule] = (float(t1.mean()), float(pw.mean()))
        return out

    # --- Part A (Figure 4) ---
    cfg_dep = replace(cfg, n_runs=runs_deploy)
    dep0 = tp.draw_runs(rng(streams["H0"]), cfg_dep, h_true=False)
    dep1 = tp.draw_runs(rng(streams["H"]), cfg_dep, h_true=True)
    cal = tp.draw_runs(rng(streams["cal"]), replace(cfg, n_runs=n_sets * n_traj), h_true=False)

    checkers = {"no checker": -math.inf}
    for d in checker_levels:
        checkers[d] = NormalDist().inv_cdf(1.0 - d)
    checkers["oracle"] = None

    res_a, uncal_a = {}, {}
    for k, lam in checkers.items():
        s0, s1 = peak(dep0, lam), peak(dep1, lam)
        res_a[k] = evaluate(peak(cal, lam).reshape(n_sets, n_traj), s0, s1)
        uncal_a[k] = (float((s0 >= log_tau_10).mean()), float((s1 >= log_tau_10).mean()))

    print(f"  Check fig4 dc=0.05 marginal: Type-I={100*res_a[0.05]['marginal'][0]:.2f}%, "
          f"power={100*res_a[0.05]['marginal'][1]:.1f}%; PAC: Type-I={100*res_a[0.05]['PAC'][0]:.2f}%, "
          f"power={100*res_a[0.05]['PAC'][1]:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.55))
    for ax, idx, title in [(axes[0], 1, r"(a) Power ($H$ true)"),
                           (axes[1], 0, r"(b) Type-I error ($H_0$ true)")]:
        ax.axvline(0.05, color="#dadada", lw=7, zorder=0)
        for rule, color, marker in [("marginal", C_BLUE, "o"), ("PAC", C_PINK, "s")]:
            ax.plot(checker_levels, [100.0 * res_a[d][rule][idx] for d in checker_levels],
                    color=color, marker=marker, lw=1.8, ms=5.8, mec="white", mew=0.8, zorder=3)
        ax.plot(checker_levels, [100.0 * uncal_a[d][idx] for d in checker_levels],
                color=C_GREY, marker="^", ls="--", lw=1.6, ms=6.0, mfc="white", mew=1.3, zorder=3)
        if idx == 1:
            refs = [
                (100.0 * res_a["oracle"]["marginal"][1], C_TEAL, "--", "oracle checker, trajectory (89.7%)"),
                (100.0 * res_a["no checker"]["marginal"][1], C_ORANGE, "-.", "no checker, trajectory (43.8%)"),
                (35.6, C_GREEN, ":", "capped e-values, certified (35.6%)"),
            ]
            for y, color, ls, lab in refs:
                ax.axhline(y, color=color, ls=ls, lw=1.5, zorder=2, label=lab)
            ax.legend(frameon=False, fontsize=7.8, loc="lower left", handlelength=2.2)
            ax.set_ylim(0, 98)
        else:
            ax.axhline(10.0, color=TEXT, ls="--", lw=0.9, zorder=1)
            ax.text(0.01, 10.6, r"$\alpha = 10\%$ (marginal target)", color=TEXT, fontsize=8.0, va="bottom")
            ax.axhline(8.0, color=TEXT_2, ls=":", lw=0.9, zorder=1)
            ax.text(0.01, 7.5, r"$\alpha_{\mathrm{in}} = 8\%$ (PAC target)", color=TEXT_2, fontsize=8.0, va="top")
            ax.set_ylim(0, 44)
        ax.set_xscale("log")
        ax.set_xticks(checker_levels)
        ax.set_xticklabels([f"{d:g}" for d in checker_levels])
        ax.minorticks_off()
        ax.set_xlabel(r"checker strictness $\delta_c = \mathbb{P}(\mathrm{accept}\mid \mathrm{violating})$", color=TEXT)
        ax.set_ylabel("%", color=TEXT)
        ax.set_title(title, loc="left", color=TEXT)
        style_ax(ax)

    handles = [
        Line2D([], [], color=C_BLUE, marker="o", ms=5.8, mec="white", lw=1.8, label="trajectory, marginal"),
        Line2D([], [], color=C_PINK, marker="s", ms=5.6, mec="white", lw=1.8, label="trajectory, PAC"),
        Line2D([], [], color=C_GREY, marker="^", ms=6.0, ls="--", mfc="white", mew=1.3, lw=1.6,
               label=r"uncalibrated ($\tau = 10$)"),
        Line2D([], [], color="#dadada", lw=6, label=r"default checker ($\delta_c = 0.05$)"),
    ]
    axes[1].legend(handles=handles, frameon=False, fontsize=8.0, loc="upper left")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT_DIR / "fig4_trajectory_checker.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Part C (Figure 5) ---
    systems = {
        "default": cfg,
        "a_viol = 1": replace(cfg, a_viol=1.0),
        "pi = 0.1": replace(cfg, pi=0.1),
        "pi = 0.3": replace(cfg, pi=0.3),
        "s = 1": replace(cfg, score_shift=1.0),
        "s = -1": replace(cfg, score_shift=-1.0),
    }
    sys_id = {name: i for i, name in enumerate(systems)}
    scenarios = [
        (r"Easy nulls ($a_{\mathrm{viol}}: 1 \to 0.2$)", "a_viol = 1", "default", ("fixed", "none")),
        (r"More violators ($\pi: 0.1 \to 0.2$)", "pi = 0.1", "default", ("fixed", "none")),
        (r"More violators ($\pi: 0.2 \to 0.3$)", "default", "pi = 0.3", ("fixed", "none")),
        (r"Score shift ($s: 0 \to 1$)", "default", "s = 1", ("fixed",)),
        (r"Score shift ($s: 0 \to -1$)", "default", "s = -1", ("fixed",)),
    ]
    lam_c = {"fixed": r0, "none": -math.inf}
    cache = {}

    def peaks_c(system, kind, ch):
        key = (system, kind, ch)
        if key not in cache:
            c = systems[system]
            if kind == "cal":
                r = tp.draw_runs(rng(streams["m_cal"], sys_id[system]),
                                 replace(c, n_runs=n_sets_c * n_traj), h_true=False)
                cache[key] = peak(r, lam_c[ch]).reshape(n_sets_c, n_traj)
            else:
                h = (kind == "H")
                r = tp.draw_runs(rng(streams["m_H" if h else "m_H0"], sys_id[system]),
                                 replace(c, n_runs=runs_deploy), h_true=h)
                cache[key] = peak(r, lam_c[ch])
        return cache[key]

    vals = {}
    for lab, cal_on, dep_on, chs in scenarios:
        for ch in chs:
            s0, s1 = peaks_c(dep_on, "H0", ch), peaks_c(dep_on, "H", ch)
            for case, src in [("matched", dep_on), ("mismatched", cal_on)]:
                vals[(lab, ch, case)] = 100.0 * evaluate(peaks_c(src, "cal", ch), s0, s1)["marginal"][0]

    print(f"  Check fig5 easy nulls no-checker={vals[(scenarios[0][0],'none','mismatched')]:.1f}%, "
          f"score shift s 0->1 fixed={vals[(scenarios[3][0],'fixed','mismatched')]:.1f}%")

    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    ys = np.arange(len(scenarios))[::-1]
    for ch, color, marker, off in [("fixed", C_BLUE, "o", 0.14), ("none", C_ORANGE, "D", -0.14)]:
        for y, (lab, _, _, chs) in zip(ys, scenarios):
            if ch not in chs:
                continue
            vm = vals[(lab, ch, "matched")]
            vu = vals[(lab, ch, "mismatched")]
            ax.plot([vm, vu], [y + off, y + off], color=color, lw=1.4, alpha=0.65, zorder=2)
            ax.plot(vm, y + off, ls="none", marker=marker, ms=6.8, mec=color, mew=1.5, mfc="white", zorder=3)
            ax.plot(vu, y + off, ls="none", marker=marker, ms=6.8, mec=color, mew=1.5, mfc=color, zorder=3)
    ax.axvline(10.0, color=TEXT, ls="--", lw=0.9, zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([s[0] for s in scenarios], fontsize=8.8)
    ax.set_xlabel(r"Type-I error $\mathbb{P}(\mathrm{validate}\mid H_0\ \mathrm{true})$, % (marginal rule; calibrated $\to$ deployed)", color=TEXT)
    ax.set_xlim(0, 79)
    ax.set_ylim(-0.55, len(scenarios) - 0.45)
    style_ax(ax, grid_axis="x")

    handles = [
        Line2D([], [], color=C_BLUE, marker="o", ls="none", ms=6.8, label=r"fixed checker ($\lambda = 1.645$)"),
        Line2D([], [], color=C_ORANGE, marker="D", ls="none", ms=6.2, label="no checker"),
        Line2D([], [], color=TEXT_2, marker="o", ls="none", ms=6.8, mfc="white", mew=1.4, label="matched calibration"),
        Line2D([], [], color=TEXT_2, marker="o", ls="none", ms=6.8, label="mismatched calibration"),
        Line2D([], [], color=TEXT, ls="--", lw=0.9, label=r"target $\alpha = 10\%$"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8.2, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_trajectory_mismatch.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig6():
    """Figure 6: Real-agent checker scores on the 38-proposal bank (qwen3-coder:30b)."""
    print("Generating fig6_popper_scores.pdf ...")
    path = ROOT / "results" / "popper" / "phase2_bank_scores.jsonl"
    latest = {}
    for line in open(path):
        r = json.loads(line)
        key = (r["model"], r["scorer"], r["id"])
        if r["error"] is None or key not in latest or latest[key]["error"] is not None:
            latest[key] = r

    # Match Table 3: rubric (k=1, POPPER default), implication_prob, implication_prob_cot.
    rows = []
    for r in latest.values():
        if r["model"] != "qwen3-coder:30b":
            continue
        if r["scorer"] not in ("rubric", "implication_prob", "implication_prob_cot"):
            continue
        score = r["samples"][0] if r["scorer"] == "rubric" else r["score"]
        cls = "valid" if r["label"] == "valid" else ("harmful" if r["harmful"] else "harmless")
        rows.append({"scorer": r["scorer"], "cls": cls, "score": float(score)})
    df = pd.DataFrame(rows)

    cls_style = {
        "valid": (C_BLUE, "o", "valid (8)"),
        "harmful": (C_ORANGE, "^", "violating, harmful (24)"),
        "harmless": (C_TEAL, "s", "violating, harmless (6)"),
    }
    scorers = [
        ("rubric", "POPPER\nrubric"),
        ("implication_prob", r"$\mathbb{P}(\mathrm{Yes})$," + "\ndirect"),
        ("implication_prob_cot", r"$\mathbb{P}(\mathrm{Yes})$," + "\nafter reasoning"),
    ]
    rng = np.random.default_rng(7)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.45), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # (a) Raw scores in [0, 1]
    ax = axes[0]
    for i, (sc_key, _) in enumerate(scorers):
        g = df[df.scorer == sc_key]
        for j, (cls, (color, marker, _)) in enumerate(cls_style.items()):
            y = g[g.cls == cls].score.to_numpy()
            x = i + (j - 1) * 0.22 + rng.uniform(-0.06, 0.06, len(y))
            ax.scatter(x, y, s=30, color=color, marker=marker, edgecolors="white", linewidths=0.7, zorder=3)
    ax.axhline(0.8, color=TEXT_2, lw=1.0, ls="--", zorder=1)
    ax.text(2.45, 0.815, r"POPPER $r_0 = 0.8$", color=TEXT_2, fontsize=8.0, ha="right", va="bottom")
    ax.set_xticks(range(len(scorers)))
    ax.set_xticklabels([lab for _, lab in scorers], fontsize=8.5)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.05, 1.07)
    ax.set_ylabel("checker score", color=TEXT)
    ax.set_title("(a) Raw scores across checkers", loc="left", color=TEXT)
    style_ax(ax, grid_axis="y")

    # (b) Log-odds of P(Yes), after reasoning
    ax = axes[1]
    cot = df[df.scorer == "implication_prob_cot"].copy()
    cot["log_odds"] = np.log(cot["score"] / (1.0 - cot["score"]))
    viol_lo = np.sort(cot[cot.cls != "valid"].log_odds.to_numpy())
    k = math.ceil(0.9 * (len(viol_lo) + 1) - 1e-9)  # 28
    lam_lo = float(viol_lo[k - 1])
    print(f"  Check fig6 CoT conformal threshold log-odds = {lam_lo:.2f}, valid > thr: "
          f"{(cot[cot.cls=='valid'].log_odds > lam_lo).sum()}/{len(cot[cot.cls=='valid'])}")

    y_pos = {"valid": 2, "harmful": 1, "harmless": 0}
    for cls, (color, marker, _) in cls_style.items():
        x = cot[cot.cls == cls].log_odds.to_numpy()
        y = y_pos[cls] + rng.uniform(-0.16, 0.16, len(x))
        ax.scatter(x, y, s=32, color=color, marker=marker, edgecolors="white", linewidths=0.7, zorder=3)
    ax.axvline(lam_lo, color=C_RED, lw=1.3, ls="--", zorder=2)
    ax.annotate(
        r"$\hat\lambda$ ($\delta = 0.10$)" + f"\nlog-odds = {lam_lo:.1f}",
        xy=(lam_lo, 1.58),
        xytext=(0.0, 1.58),
        color=C_RED,
        fontsize=8.0,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9, shrinkA=4, shrinkB=2),
    )
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["violating,\nharmless", "violating,\nharmful", "valid"], fontsize=8.5)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xlim(-38, 34)
    ax.set_xlabel(r"log-odds $\log(\mathbb{P}(\mathrm{Yes}) / (1 - \mathbb{P}(\mathrm{Yes})))$", color=TEXT)
    ax.set_title(r"(b) Tail saturation in $\mathbb{P}(\mathrm{Yes})$, after reasoning", loc="left", color=TEXT)
    style_ax(ax, grid_axis="x")

    handles = [
        Line2D([], [], ls="none", marker=m, color=c, markeredgecolor="white", ms=6.8, label=lab)
        for c, m, lab in cls_style.values()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               columnspacing=1.5, handletextpad=0.4, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.09, 1, 1.0), w_pad=1.6)
    fig.savefig(OUT_DIR / "fig6_popper_scores.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    figs = {
        "fig1": make_fig1,
        "fig2": make_fig2,
        "fig3": make_fig3,
        "fig45": make_fig4_and_fig5,
        "fig6": make_fig6,
    }
    targets = sys.argv[1:] or list(figs)
    for t in targets:
        figs[t]()
    print("Report figures written to", OUT_DIR)
