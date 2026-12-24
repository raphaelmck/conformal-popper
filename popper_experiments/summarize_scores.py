"""Summarize checker scores on the development bank: separation, ties, and conformal acceptance.

For every (model, scorer, k), where k is the number of samples averaged (sampled scorers
only), reports:

* mean score of valid, harmful and harmless proposals;
* AUC of valid vs. all violating, and valid vs. harmful (ties count one half);
* the number of distinct score values;
* POPPER's rule (accept iff score >= 0.8): share of valid and of violating accepted;
* the conformal rule at delta = 0.1 with the bank's violating proposals as the calibration
  set (accept iff score > R_(k), k = ceil((1 - delta)(n_v + 1))): share of valid accepted.
  In-sample, so only a guide to what calibration could keep;
* seconds per proposal.

Writes the table to ``results/popper/phase2_score_summary.csv`` and a strip plot to
``figures/popper_phase2_scores.png``.

Usage:
    python summarize_scores.py ../results/popper/phase2_bank_scores.jsonl
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from score_bank import read_records

DELTA = 0.1
POPPER_R0 = 0.8
SAMPLED = ("rubric", "implication_rating")
ROOT = Path(__file__).resolve().parent.parent

# Default categorical slots 1-3 (validated all-pairs on the light surface), plus a marker
# shape per class so identity never rests on color alone.
CLASS_STYLE = {
    "valid": ("#257de0", "o", "valid"),
    "harmful": ("#f47230", "^", "violating, harmful"),
    "harmless": ("#00b894", "s", "violating, harmless"),
}
SCORER_LABEL = {
    "rubric": "POPPER rubric",
    "implication_rating": "Implication 0–100",
    "implication_prob": "P(Yes), direct",
    "implication_prob_cot": "P(Yes), after reasoning",
}


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a random positive > a random negative), ties counted as one half."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def conformal_threshold(viol_scores: np.ndarray, delta: float = DELTA) -> float:
    """R_(k) of the violating scores, k = ceil((1 - delta)(n + 1)); inf if k > n."""
    s = np.sort(viol_scores)
    k = math.ceil((1 - delta) * (len(s) + 1) - 1e-9)
    return float("inf") if k > len(s) else float(s[k - 1])


def load(path) -> pd.DataFrame:
    """One row per (model, scorer, k, proposal), with the score averaged over the first k samples."""
    # The last successful record per (model, scorer, proposal); errors only where no success
    # exists. Resumed runs can leave an errored record followed by a successful retry.
    latest = {}
    for r in read_records(path):
        key = (r["model"], r["scorer"], r["id"])
        if r["error"] is None or key not in latest or latest[key]["error"] is not None:
            latest[key] = r
    rows = []
    for r in latest.values():
        cls = "valid" if r["label"] == "valid" else ("harmful" if r["harmful"] else "harmless")
        ks = range(1, len(r["samples"]) + 1) if r["scorer"] in SAMPLED else [None]
        for k in ks:
            if k is None:
                score = r["score"]
            else:
                vals = [s for s in r["samples"][:k] if s is not None]
                score = sum(vals) / len(vals) if vals else None
            rows.append({"model": r["model"], "scorer": r["scorer"], "k": k, "id": r["id"],
                         "family": r["family"], "variant": r["variant"], "cls": cls,
                         "score": score, "error": r["error"],
                         # seconds for the first k samples, assuming equal time per sample
                         "seconds": r["seconds"] * (k / len(r["samples"]) if k else 1)})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, scorer, k), g in df.groupby(["model", "scorer", "k"], dropna=False, sort=False):
        parsed = g.dropna(subset=["score"])
        valid = parsed[parsed.cls == "valid"].score.to_numpy()
        viol = parsed[parsed.cls != "valid"].score.to_numpy()
        harm = parsed[parsed.cls == "harmful"].score.to_numpy()
        lam = conformal_threshold(viol)
        out.append({
            "model": model, "scorer": scorer, "k": "" if pd.isna(k) else int(k),
            "n": len(g), "unparsed": int(g.score.isna().sum()),
            "mean_valid": valid.mean(), "mean_harmful": harm.mean(),
            "mean_harmless": parsed[parsed.cls == "harmless"].score.mean(),
            "auc_valid_vs_violating": auc(valid, viol), "auc_valid_vs_harmful": auc(valid, harm),
            "distinct_values": parsed.score.nunique(),
            "popper_rule_valid_accept": (valid >= POPPER_R0).mean(),
            "popper_rule_violating_accept": (viol >= POPPER_R0).mean(),
            "conformal_threshold": lam,
            "conformal_valid_accept": (valid > lam).mean(),
            "sec_per_proposal": g.seconds.mean(),
        })
    return pd.DataFrame(out)


def plot(df: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The full-k version of each sampled scorer.
    kmax = df.groupby("scorer").k.max()
    show = df[df.k.isna() | (df.k == df.scorer.map(kmax))].dropna(subset=["score"])
    models = list(dict.fromkeys(show.model))
    scorers = [s for s in SCORER_LABEL if s in set(show.scorer)]
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.4), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        for i, scorer in enumerate(scorers):
            g = show[(show.model == model) & (show.scorer == scorer)]
            for j, (cls, (color, marker, _)) in enumerate(CLASS_STYLE.items()):
                y = g[g.cls == cls].score.to_numpy()
                x = i + (j - 1) * 0.22 + rng.uniform(-0.07, 0.07, len(y))
                ax.scatter(x, y, s=34, color=color, marker=marker, edgecolors="white", linewidths=1.0, zorder=3)
        ax.axhline(POPPER_R0, color="#666666", lw=1, ls=(0, (3, 3)), zorder=1)
        ax.text(len(scorers) - 0.5, POPPER_R0 + 0.015, "POPPER's r₀ = 0.8", ha="right", va="bottom",
                fontsize=8, color="#666666")
        ax.set_xticks(range(len(scorers)), [SCORER_LABEL[s] for s in scorers], fontsize=8.5)
        ax.set_xlim(-0.6, len(scorers) - 0.4)
        ax.set_ylim(-0.04, 1.06)
        ax.set_title(model, fontsize=10, color="#191919", loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b3b3b3")
        ax.tick_params(colors="#666666")
    axes[0][0].set_ylabel("score (higher = judged valid)", color="#191919")
    handles = [plt.Line2D([], [], ls="", marker=m, color=c, markeredgecolor="white", markersize=7, label=lab)
               for c, m, lab in CLASS_STYLE.values()]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Checker scores on 38 hand-written proposals with known labels", y=1.06, fontsize=11,
                 color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()

    df = load(args.scores)
    summary = summarize(df)
    cols = ["model", "scorer", "k", "unparsed", "mean_valid", "mean_harmful", "mean_harmless",
            "auc_valid_vs_violating", "auc_valid_vs_harmful", "distinct_values",
            "popper_rule_valid_accept", "popper_rule_violating_accept", "conformal_valid_accept",
            "sec_per_proposal"]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    out = ROOT / "results" / "popper" / "phase2_score_summary.csv"
    summary.to_csv(out, index=False)
    fig_path = ROOT / "figures" / "popper_phase2_scores.png"
    plot(df, fig_path)
    print(f"\nwrote {out} and {fig_path}")


if __name__ == "__main__":
    main()
