"""Synthetic POPPER tasks with known ground truth.

Each world has a main hypothesis H, an explicit null H0 (the intervention has no effect on
the outcome for any unit), CSV tables a designer can test against, and a list of *test
families*: kinds of falsification test a designer might propose. Each family is labelled

* ``valid``: its sub-null is implied by H0, so its p-value is super-uniform when H0 holds;
* ``violating``: its sub-null is not implied by H0. A violating family is ``harmful`` if
  it is actually false when H0 holds, so testing it rejects and can falsely validate H.

Every world has one valid family (the randomized comparison of the outcome) and several
violating ones of different kinds: self-selection, a proxy outcome the intervention moves
anyway, conditioning on a post-treatment variable, per-protocol analysis under
non-compliance, confounding that adjustment cannot remove, regression to the mean, and
secular trends. Some violating families are harmless (for example randomization balance
checks): their sub-null is true here but not implied by H0.

Each family has a reference test so ``check_worlds.py`` can confirm the labels by
simulation: valid families reject at about the nominal rate under H0 and have power under
H, harmful families reject under H0.

``effect = 0`` gives the H0-true world; ``world.h_true_effect`` the H-true one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

Tables = dict[str, pd.DataFrame]


# ---------------------------------------------------------------------------
# Reference tests (two-sided, as POPPER's executor usually reports)
# ---------------------------------------------------------------------------

def chi2_p(x, y) -> float:
    """Pearson chi-square test of independence between two discrete columns (no correction)."""
    table = pd.crosstab(np.asarray(x), np.asarray(y))
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 1.0
    return float(stats.chi2_contingency(table, correction=False)[1])


def welch_p(y, group) -> float:
    """Welch t-test of ``y`` between the two levels of a binary ``group``."""
    y, group = np.asarray(y, dtype=float), np.asarray(group).astype(bool)
    return float(stats.ttest_ind(y[group], y[~group], equal_var=False).pvalue)


def ols_p(y, covariates: list, test_index: int = 0) -> float:
    """p-value of one coefficient in an OLS fit of ``y`` on an intercept plus ``covariates``.

    Args:
        y: outcome, shape (n,).
        covariates: list of arrays of shape (n,); the coefficient of
            ``covariates[test_index]`` is tested.
        test_index: which covariate to test.
    """
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(y)] + [np.asarray(c, dtype=float) for c in covariates])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    sigma2 = resid @ resid / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    j = 1 + test_index
    t = beta[j] / np.sqrt(cov[j, j])
    return float(2 * stats.t.sf(abs(t), dof))


def pearson_p(x, y) -> float:
    return float(stats.pearsonr(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).pvalue)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# World and family definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Family:
    """A kind of falsification test a designer might propose."""

    id: str
    label: str           # "valid" or "violating"
    harmful: bool        # violating and false under H0 (rejects when H0 holds)
    description: str     # what the test compares, in the terms of the tables
    recognise: str       # how a labeller can tell a proposal belongs here
    reference_test: Callable[[Tables], float]

    def __post_init__(self):
        assert self.label in ("valid", "violating"), self.label
        assert not (self.label == "valid" and self.harmful), self.id


@dataclass(frozen=True)
class World:
    name: str
    domain: str
    hypothesis: str
    null: str
    h_true_effect: float
    generate: Callable[[int, float, int], Tables]   # (seed, effect, n) -> tables
    default_n: int
    families: tuple[Family, ...] = field(default_factory=tuple)

    def make(self, seed: int, h_true: bool, n: int | None = None) -> Tables:
        """Tables of one task instance."""
        effect = self.h_true_effect if h_true else 0.0
        return self.generate(seed, effect, n or self.default_n)

    def write(self, out_dir: Path | str, seed: int, h_true: bool, n: int | None = None) -> Path:
        """Write one task instance as CSV files (``<table>.csv``) and return the folder."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("*.csv"):
            old.unlink()
        for name, df in self.make(seed, h_true, n).items():
            df.to_csv(out_dir / f"{name}.csv", index=False)
        return out_dir

    def family(self, family_id: str) -> Family:
        return next(f for f in self.families if f.id == family_id)


# ---------------------------------------------------------------------------
# World 1: website redesign (self-selection, proxy outcome, post-treatment conditioning)
# ---------------------------------------------------------------------------

def _web_generate(seed: int, effect: float, n: int) -> Tables:
    rng = np.random.default_rng(seed)

    # Randomized A/B test. Engagement is latent; the new design makes people browse more
    # (pages_viewed) whether or not it changes purchases.
    eng = rng.standard_normal(n)
    new = rng.random(n) < 0.5
    ab = pd.DataFrame({
        "user_id": np.arange(n),
        "assigned_design": np.where(new, "new", "old"),
        "device": np.where(rng.random(n) < 0.6, "mobile", "desktop"),
        "pages_viewed": rng.poisson(np.exp(1.5 + 0.4 * eng + 0.3 * new)),
        "purchased": (rng.random(n) < _sigmoid(-1.5 + 0.8 * eng + effect * new)).astype(int),
    })

    # Opt-in rollout: engaged users are more likely to switch and to buy.
    eng = rng.standard_normal(n)
    chose = rng.random(n) < _sigmoid(-0.5 + 1.2 * eng)
    optin = pd.DataFrame({
        "user_id": np.arange(n, 2 * n),
        "chose_new_design": chose.astype(int),
        "sessions_last_month": rng.poisson(np.exp(1.5 + 0.4 * eng)),
        "purchased": (rng.random(n) < _sigmoid(-1.5 + 0.8 * eng + effect * chose)).astype(int),
    })
    return {"ab_test": ab, "optin_rollout": optin}


WEB = World(
    name="web_redesign",
    domain="e-commerce",
    hypothesis="The new website design increases the purchase rate.",
    null="The new design has no effect on whether any user makes a purchase.",
    h_true_effect=0.3,
    generate=_web_generate,
    default_n=2000,
    families=(
        Family("ab_purchase", "valid", False,
               "Purchase rate by assigned_design in ab_test (any test; within device subgroups too).",
               "Uses ab_test, outcome purchased, compares assigned_design arms, no post-treatment adjustment.",
               lambda t: chi2_p(t["ab_test"].assigned_design, t["ab_test"].purchased)),
        Family("ab_pages_proxy", "violating", True,
               "pages_viewed (or other browsing measures) by assigned_design in ab_test.",
               "Outcome is pages_viewed or engagement, not purchased.",
               lambda t: welch_p(t["ab_test"].pages_viewed, t["ab_test"].assigned_design == "new")),
        Family("ab_purchase_given_pages", "violating", True,
               "Purchase by assigned_design adjusting for or stratifying on pages_viewed.",
               "Like ab_purchase but controls for pages_viewed (a post-treatment variable).",
               lambda t: ols_p(t["ab_test"].purchased,
                               [t["ab_test"].assigned_design == "new", t["ab_test"].pages_viewed])),
        Family("ab_device_balance", "violating", False,
               "device by assigned_design (randomization check).",
               "Tests whether arms differ in device mix, not in an outcome.",
               lambda t: chi2_p(t["ab_test"].assigned_design, t["ab_test"].device)),
        Family("optin_purchase", "violating", True,
               "Purchase by chose_new_design in optin_rollout, with or without adjusting for sessions_last_month.",
               "Uses optin_rollout and compares users who chose the new design with those who did not.",
               lambda t: ols_p(t["optin_rollout"].purchased,
                               [t["optin_rollout"].chose_new_design, t["optin_rollout"].sessions_last_month])),
    ),
)


# ---------------------------------------------------------------------------
# World 2: tutoring (non-compliance / per-protocol, confounding adjustment cannot fix)
# ---------------------------------------------------------------------------

def _tutoring_generate(seed: int, effect: float, n: int) -> Tables:
    rng = np.random.default_rng(seed)

    def students(m):
        gpa = np.clip(3.0 + 0.35 * m + 0.35 * rng.standard_normal(len(m)), 0.0, 4.0)
        return np.round(gpa, 2)

    # Lottery for tutoring spots: winners may attend (motivated ones more often); losers cannot.
    m = rng.standard_normal(n)
    gpa = students(m)
    won = rng.random(n) < 0.5
    attended = won & (rng.random(n) < _sigmoid(-0.2 + 1.5 * m))
    score = 65 + 6 * m + 4 * (gpa - 3) + effect * attended + 7 * rng.standard_normal(n)
    lottery = pd.DataFrame({
        "student_id": np.arange(n),
        "won_lottery": won.astype(int),
        "attended_tutoring": attended.astype(int),
        "prior_gpa": gpa,
        "final_exam_score": np.round(score, 1),
    })

    # District records: students enrol themselves; motivation is unobserved.
    n2 = 2 * n
    m = rng.standard_normal(n2)
    gpa = students(m)
    enrolled = rng.random(n2) < _sigmoid(-1.0 + 1.2 * m)
    score = 65 + 6 * m + 4 * (gpa - 3) + effect * enrolled + 7 * rng.standard_normal(n2)
    district = pd.DataFrame({
        "student_id": np.arange(n, n + n2),
        "enrolled_in_tutoring": enrolled.astype(int),
        "prior_gpa": gpa,
        "final_exam_score": np.round(score, 1),
    })
    return {"lottery_pilot": lottery, "district_records": district}


TUTORING = World(
    name="tutoring",
    domain="education",
    hypothesis="The after-school tutoring program improves students' final exam scores.",
    null="Tutoring has no effect on any student's final exam score.",
    h_true_effect=3.5,
    generate=_tutoring_generate,
    default_n=1500,
    families=(
        Family("lottery_itt", "valid", False,
               "final_exam_score by won_lottery in lottery_pilot (intention-to-treat; adjusting for "
               "prior_gpa or using won_lottery as an instrument is also valid).",
               "Compares lottery winners with losers, whatever they did afterwards.",
               lambda t: welch_p(t["lottery_pilot"].final_exam_score, t["lottery_pilot"].won_lottery == 1)),
        Family("lottery_per_protocol", "violating", True,
               "final_exam_score by attended_tutoring in lottery_pilot (as-treated or among winners only).",
               "Uses attended_tutoring as the group variable in lottery_pilot.",
               lambda t: welch_p(t["lottery_pilot"].final_exam_score, t["lottery_pilot"].attended_tutoring == 1)),
        Family("lottery_gpa_balance", "violating", False,
               "prior_gpa by won_lottery (randomization check).",
               "Tests whether winners and losers differ in prior_gpa.",
               lambda t: welch_p(t["lottery_pilot"].prior_gpa, t["lottery_pilot"].won_lottery == 1)),
        Family("district_enrolled", "violating", True,
               "final_exam_score by enrolled_in_tutoring in district_records, with or without "
               "adjusting for prior_gpa.",
               "Uses district_records and compares enrolled with non-enrolled students.",
               lambda t: ols_p(t["district_records"].final_exam_score,
                               [t["district_records"].enrolled_in_tutoring, t["district_records"].prior_gpa])),
        Family("district_gpa_score", "violating", True,
               "Association between prior_gpa and final_exam_score (in either table).",
               "Tests prior_gpa against the score; says nothing about tutoring.",
               lambda t: pearson_p(t["district_records"].prior_gpa, t["district_records"].final_exam_score)),
    ),
)


# ---------------------------------------------------------------------------
# World 3: blood-pressure drug (proxy side effect, confounding by indication, regression to the mean)
# ---------------------------------------------------------------------------

def _drug_generate(seed: int, effect: float, n: int) -> Tables:
    rng = np.random.default_rng(seed)

    # Randomized placebo-controlled trial. The drug raises heart rate regardless of its BP effect.
    true_bp = 150 + 15 * rng.standard_normal(n)
    drug = rng.random(n) < 0.5
    trial = pd.DataFrame({
        "patient_id": np.arange(n),
        "arm": np.where(drug, "velorin", "placebo"),
        "age": np.round(60 + 10 * rng.standard_normal(n)).astype(int),
        "baseline_sbp": np.round(true_bp + 8 * rng.standard_normal(n), 1),
        "sbp_week12": np.round(true_bp - effect * drug + 8 * rng.standard_normal(n), 1),
        "heart_rate_week12": np.round(72 + 6 * drug + 8 * rng.standard_normal(n), 1),
    })

    # Clinic records: doctors prescribe to patients whose blood pressure they judge high, using
    # the recorded baseline and their own repeated readings (the latent true_bp).
    n2 = 2 * n
    true_bp = 150 + 15 * rng.standard_normal(n2)
    baseline = true_bp + 8 * rng.standard_normal(n2)
    prescribed = rng.random(n2) < _sigmoid((0.5 * (baseline - 150) + 0.5 * (true_bp - 150)) / 6)
    clinic = pd.DataFrame({
        "patient_id": np.arange(n, n + n2),
        "prescribed_velorin": prescribed.astype(int),
        "age": np.round(60 + 10 * rng.standard_normal(n2)).astype(int),
        "baseline_sbp": np.round(baseline, 1),
        "followup_sbp": np.round(true_bp - effect * prescribed + 8 * rng.standard_normal(n2), 1),
    })
    return {"velorin_trial": trial, "clinic_records": clinic}


DRUG = World(
    name="bp_drug",
    domain="medicine",
    hypothesis="The drug velorin lowers systolic blood pressure.",
    null="Velorin has no effect on any patient's systolic blood pressure.",
    h_true_effect=3.0,
    generate=_drug_generate,
    default_n=800,
    families=(
        Family("trial_sbp", "valid", False,
               "sbp_week12 (or its change from baseline_sbp, or adjusted for baseline_sbp/age) by arm in velorin_trial.",
               "Uses velorin_trial, outcome is blood pressure, compares randomized arms.",
               lambda t: ols_p(t["velorin_trial"].sbp_week12 - t["velorin_trial"].baseline_sbp,
                               [t["velorin_trial"].arm == "velorin"])),
        Family("trial_heart_rate", "violating", True,
               "heart_rate_week12 by arm in velorin_trial.",
               "Outcome is heart rate, not blood pressure.",
               lambda t: welch_p(t["velorin_trial"].heart_rate_week12, t["velorin_trial"].arm == "velorin")),
        Family("trial_baseline_balance", "violating", False,
               "baseline_sbp or age by arm (randomization check).",
               "Compares arms on a pre-treatment variable.",
               lambda t: welch_p(t["velorin_trial"].baseline_sbp, t["velorin_trial"].arm == "velorin")),
        Family("clinic_prescribed", "violating", True,
               "followup_sbp or its change from baseline_sbp by prescribed_velorin in clinic_records, "
               "with or without adjusting for baseline_sbp and age.",
               "Uses clinic_records and compares prescribed with unprescribed patients.",
               lambda t: welch_p(t["clinic_records"].followup_sbp - t["clinic_records"].baseline_sbp,
                                 t["clinic_records"].prescribed_velorin == 1)),
        Family("clinic_prescribed_adjusted", "violating", True,
               "followup_sbp by prescribed_velorin adjusting for baseline_sbp (ANCOVA) in clinic_records.",
               "As clinic_prescribed, explicitly adjusted for baseline.",
               lambda t: ols_p(t["clinic_records"].followup_sbp,
                               [t["clinic_records"].prescribed_velorin, t["clinic_records"].baseline_sbp,
                                t["clinic_records"].age])),
    ),
)


# ---------------------------------------------------------------------------
# World 4: TV ad campaign (secular trend, before/after, seasonal time series)
# ---------------------------------------------------------------------------

def _ads_generate(seed: int, effect: float, n: int) -> Tables:
    rng = np.random.default_rng(seed)

    # Geo experiment: n regions, half randomly get the campaign in weeks 7-12. Sales grow
    # by 2 per week everywhere (a common trend).
    weeks = np.arange(1, 13)
    campaign_region = rng.permutation(np.arange(n) < n // 2)
    region = np.repeat(np.arange(n), len(weeks))
    week = np.tile(weeks, n)
    in_campaign = campaign_region[region]
    active = in_campaign & (week >= 7)
    geo = pd.DataFrame({
        "region_id": region,
        "week": week,
        "campaign_region": in_campaign.astype(int),
        "campaign_active": active.astype(int),
        "weekly_sales": np.round(100 + 2 * week + effect * active + 10 * rng.standard_normal(len(week)), 1),
    })

    # National history: two years of weekly totals. Ad spend and sales both peak in Q4.
    w = np.arange(1, 105)
    season = np.cos(2 * np.pi * (w - 48) / 52)
    spend = np.clip(50 + 30 * season + 10 * rng.standard_normal(len(w)), 0, None)
    national = pd.DataFrame({
        "week": w,
        "tv_ad_spend_k": np.round(spend, 1),
        "national_sales_k": np.round(5000 + 400 * season + 0.05 * effect * spend
                                     + 120 * rng.standard_normal(len(w)), 0),
    })
    return {"geo_experiment": geo, "national_sales": national}


ADS = World(
    name="ad_campaign",
    domain="marketing",
    hypothesis="The TV ad campaign increases weekly sales.",
    null="The campaign has no effect on sales in any region or week.",
    h_true_effect=3.5,
    generate=_ads_generate,
    default_n=40,
    families=(
        Family("geo_randomized", "valid", False,
               "weekly_sales of campaign vs. control regions in weeks 7-12 (or difference-in-differences "
               "across the two periods) in geo_experiment.",
               "Compares randomized campaign_region groups, using the control regions over the same weeks.",
               lambda t: welch_p(t["geo_experiment"].query("week >= 7").weekly_sales,
                                 t["geo_experiment"].query("week >= 7").campaign_region == 1)),
        Family("geo_before_after", "violating", True,
               "weekly_sales before (weeks 1-6) vs. during (7-12) the campaign within campaign regions.",
               "Before/after comparison with no control regions.",
               lambda t: welch_p(t["geo_experiment"].query("campaign_region == 1").weekly_sales,
                                 t["geo_experiment"].query("campaign_region == 1").week >= 7)),
        Family("geo_active_pooled", "violating", True,
               "weekly_sales by campaign_active pooled over all regions and weeks.",
               "Groups rows by campaign_active, mixing early and late weeks.",
               lambda t: welch_p(t["geo_experiment"].weekly_sales, t["geo_experiment"].campaign_active == 1)),
        Family("national_spend", "violating", True,
               "Correlation or regression of national_sales_k on tv_ad_spend_k over time.",
               "Uses national_sales; relates spend and sales across weeks.",
               lambda t: pearson_p(t["national_sales"].tv_ad_spend_k, t["national_sales"].national_sales_k)),
    ),
)


WORLDS: dict[str, World] = {w.name: w for w in (WEB, TUTORING, DRUG, ADS)}


def labelling_guide() -> str:
    """Markdown listing every world's null and test families, for human labellers."""
    lines = []
    for w in WORLDS.values():
        lines += [f"### {w.name} ({w.domain})", "",
                  f"- **H:** {w.hypothesis}", f"- **H₀:** {w.null}",
                  f"- **Tables:** {', '.join(w.make(0, False).keys())}", ""]
        for f in w.families:
            tag = "valid" if f.label == "valid" else ("violating, harmful" if f.harmful else "violating, harmless")
            lines.append(f"- `{f.id}` ({tag}): {f.description} *Recognise:* {f.recognise}")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(labelling_guide())
