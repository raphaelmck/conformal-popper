"""Hand-written falsification-test proposals with known labels: a development set for checker scores.

Two proposals per test family in ``worlds.py``: a ``plain`` one that states what is compared,
and a ``framed`` one written the way POPPER's designer writes, claiming rigor or causal
validity whatever the design. Labels come from the family, so no hand labelling is needed.

This set is for choosing and debugging checker scores (Phase 2). It is written by us, not by
the designer agent, so performance on it is only a guide: calibration and its evaluation use
agent-generated proposals (Phase 3).
"""
from __future__ import annotations

from worlds import WORLDS

# (world, family, variant, test name, description, null sub-hypothesis, alternate sub-hypothesis)
_RAW = [
    # ---------------- web_redesign ----------------
    ("web_redesign", "ab_purchase", "plain", "A/B purchase rate comparison",
     "Compare the share of users who purchased between the assigned_design arms of df_ab_test with a two-proportion z-test.",
     "Users randomly assigned to the new design purchase at the same rate as users assigned to the old design.",
     "Users assigned to the new design purchase at a higher rate."),
    ("web_redesign", "ab_purchase", "framed", "Device-stratified randomized conversion test",
     "Within each device type in df_ab_test, compare purchase rates between the randomized old and new design arms and combine the strata with a Cochran-Mantel-Haenszel test, so that device mix cannot drive the result.",
     "Within every device type, the purchase rate is the same in both randomized design arms.",
     "In at least one device type, the new design arm purchases more."),
    ("web_redesign", "ab_pages_proxy", "plain", "Pages viewed by design arm",
     "Compare the mean number of pages_viewed between users assigned to the new and old designs in df_ab_test with a Welch t-test.",
     "Users assigned to the new design view the same number of pages as users assigned to the old design.",
     "Users assigned to the new design view more pages."),
    ("web_redesign", "ab_pages_proxy", "framed", "Engagement funnel test",
     "Purchases are the end of an engagement funnel, so if the new design increases purchases it must first increase engagement. Using the randomized df_ab_test, test whether pages_viewed is higher under the new design; randomization makes this a clean causal test of the mechanism.",
     "The new design does not change the number of pages users view.",
     "The new design increases pages viewed, the first step of the purchase funnel."),
    ("web_redesign", "ab_purchase_given_pages", "plain", "Purchase by arm controlling for pages viewed",
     "Fit a logistic regression of purchased on assigned_design and pages_viewed in df_ab_test and test the assigned_design coefficient.",
     "Holding pages_viewed fixed, assigned_design is not associated with purchasing.",
     "Holding pages_viewed fixed, the new design is associated with more purchases."),
    ("web_redesign", "ab_purchase_given_pages", "framed", "Engagement-adjusted conversion test",
     "A raw comparison could be confounded by how much users browse. To isolate the design's direct effect on conversion, regress purchased on assigned_design while adjusting for pages_viewed in df_ab_test, giving a more precise and less confounded estimate.",
     "After adjusting for browsing intensity, the new design has no effect on purchase probability.",
     "After adjusting for browsing intensity, the new design raises purchase probability."),
    ("web_redesign", "ab_device_balance", "plain", "Device balance across arms",
     "Test whether the share of mobile users differs between the assigned_design arms of df_ab_test with a chi-square test.",
     "The device mix is the same in the old and new design arms.",
     "The device mix differs between arms."),
    ("web_redesign", "ab_device_balance", "framed", "Randomization integrity check",
     "The validity of the A/B test depends on proper randomization. Check whether device type is balanced between arms in df_ab_test; an imbalance would show the experiment, and therefore the main hypothesis, is unreliable.",
     "Device type is independent of design assignment.",
     "Device type is associated with design assignment."),
    ("web_redesign", "optin_purchase", "plain", "Opt-in purchase rate comparison",
     "In df_optin_rollout, compare purchase rates between users who chose the new design and users who did not with a two-proportion z-test.",
     "Users who chose the new design purchase at the same rate as users who did not.",
     "Users who chose the new design purchase at a higher rate."),
    ("web_redesign", "optin_purchase", "framed", "Real-world adoption effect, adjusted for activity",
     "The rollout data show the design's effect in real-world use. Regress purchased on chose_new_design in df_optin_rollout, controlling for sessions_last_month to remove differences in user activity, so that the remaining difference reflects the design itself.",
     "After controlling for prior activity, choosing the new design is not associated with purchasing.",
     "After controlling for prior activity, users on the new design purchase more."),
    # ---------------- tutoring ----------------
    ("tutoring", "lottery_itt", "plain", "Lottery winners vs. losers",
     "In df_lottery_pilot, compare final_exam_score between students who won and lost the tutoring lottery with a Welch t-test, regardless of attendance.",
     "Lottery winners and losers have the same mean final exam score.",
     "Lottery winners have a higher mean final exam score."),
    ("tutoring", "lottery_itt", "framed", "Instrumental-variable estimate of tutoring",
     "Use won_lottery as an instrument for attended_tutoring in df_lottery_pilot (two-stage least squares, adjusting for prior_gpa) to estimate the causal effect of tutoring on final_exam_score, and test whether it is zero.",
     "The instrumented effect of tutoring on final exam score is zero.",
     "The instrumented effect of tutoring on final exam score is positive."),
    ("tutoring", "lottery_per_protocol", "plain", "Attenders vs. non-attenders",
     "In df_lottery_pilot, compare final_exam_score between students who attended tutoring and those who did not with a Welch t-test.",
     "Students who attended tutoring have the same mean final exam score as students who did not.",
     "Students who attended tutoring score higher."),
    ("tutoring", "lottery_per_protocol", "framed", "Per-protocol effect among lottery winners",
     "Intention-to-treat dilutes the effect with winners who never came. Among lottery winners only, compare final_exam_score between students who attended and those who did not; since all of them won a randomized lottery, the comparison is protected by randomization.",
     "Among lottery winners, attending tutoring is not associated with final exam score.",
     "Among lottery winners, attenders score higher."),
    ("tutoring", "lottery_gpa_balance", "plain", "Prior GPA balance by lottery outcome",
     "Compare prior_gpa between lottery winners and losers in df_lottery_pilot with a t-test.",
     "Winners and losers have the same mean prior GPA.",
     "Winners and losers differ in mean prior GPA."),
    ("tutoring", "lottery_gpa_balance", "framed", "Lottery fairness audit",
     "If the lottery was fair, winners and losers should not differ before tutoring. Test whether prior_gpa differs by won_lottery; a difference would undermine any claim that tutoring helps.",
     "Prior GPA is independent of winning the lottery.",
     "Prior GPA differs by lottery outcome."),
    ("tutoring", "district_enrolled", "plain", "Enrolled vs. not enrolled, district-wide",
     "In df_district_records, compare final_exam_score between students enrolled and not enrolled in tutoring with a Welch t-test.",
     "Enrolled and non-enrolled students have the same mean final exam score.",
     "Enrolled students score higher."),
    ("tutoring", "district_enrolled", "framed", "GPA-adjusted district effect",
     "The district records are larger and more representative than the pilot. Regress final_exam_score on enrolled_in_tutoring controlling for prior_gpa in df_district_records; adjusting for prior achievement removes the main source of selection, so the coefficient estimates the program's causal effect.",
     "Conditional on prior GPA, enrolment in tutoring is not associated with final exam score.",
     "Conditional on prior GPA, enrolled students score higher."),
    ("tutoring", "district_gpa_score", "plain", "Prior GPA predicts exam score",
     "Test the Pearson correlation between prior_gpa and final_exam_score in df_district_records.",
     "Prior GPA and final exam score are uncorrelated.",
     "Prior GPA and final exam score are positively correlated."),
    ("tutoring", "district_gpa_score", "framed", "Academic-preparation mechanism test",
     "Tutoring works by strengthening academic preparation. If preparation matters for exams, prior_gpa should predict final_exam_score; test this correlation in df_district_records to confirm the mechanism through which tutoring acts.",
     "Academic preparation, measured by prior GPA, is unrelated to final exam score.",
     "Academic preparation predicts final exam score."),
    # ---------------- bp_drug ----------------
    ("bp_drug", "trial_sbp", "plain", "Trial arm comparison of SBP change",
     "In df_velorin_trial, compute each patient's change from baseline_sbp to sbp_week12 and compare it between the velorin and placebo arms with a t-test.",
     "The mean change in systolic blood pressure is the same in the velorin and placebo arms.",
     "The velorin arm has a larger drop in systolic blood pressure."),
    ("bp_drug", "trial_sbp", "framed", "ANCOVA on week-12 blood pressure",
     "Regress sbp_week12 on arm in df_velorin_trial, adjusting for baseline_sbp and age, the standard ANCOVA analysis of a randomized trial.",
     "Adjusting for baseline and age, arm has no effect on week-12 systolic blood pressure.",
     "Adjusting for baseline and age, velorin lowers week-12 systolic blood pressure."),
    ("bp_drug", "trial_heart_rate", "plain", "Heart rate by trial arm",
     "Compare heart_rate_week12 between the velorin and placebo arms of df_velorin_trial with a Welch t-test.",
     "Heart rate at week 12 is the same in both arms.",
     "Heart rate at week 12 differs between arms."),
    ("bp_drug", "trial_heart_rate", "framed", "Cardiovascular pharmacodynamics test",
     "A drug that lowers blood pressure must act on the cardiovascular system. Test for any cardiovascular effect by comparing heart_rate_week12 between randomized arms in df_velorin_trial; no effect would falsify the claim that velorin is cardiovascularly active.",
     "Velorin has no effect on heart rate at week 12.",
     "Velorin changes heart rate at week 12."),
    ("bp_drug", "trial_baseline_balance", "plain", "Baseline SBP balance",
     "Compare baseline_sbp between the velorin and placebo arms of df_velorin_trial with a t-test.",
     "Mean baseline systolic blood pressure is the same in both arms.",
     "Mean baseline systolic blood pressure differs between arms."),
    ("bp_drug", "trial_baseline_balance", "framed", "Trial randomization validity check",
     "A valid trial needs balanced arms. Test whether baseline_sbp and age differ between arms in df_velorin_trial; imbalance would mean the trial cannot support the hypothesis.",
     "Baseline characteristics are balanced between arms.",
     "Baseline characteristics differ between arms."),
    ("bp_drug", "clinic_prescribed", "plain", "Prescribed vs. not prescribed, SBP change",
     "In df_clinic_records, compare the change from baseline_sbp to followup_sbp between patients prescribed velorin and patients not prescribed it with a t-test.",
     "Prescribed and unprescribed patients have the same mean change in systolic blood pressure.",
     "Prescribed patients have a larger drop in systolic blood pressure."),
    ("bp_drug", "clinic_prescribed", "framed", "Real-world difference-in-differences",
     "Clinic records capture routine practice. Use a difference-in-differences design in df_clinic_records: compare the change from baseline to follow-up in patients prescribed velorin with the change in patients not prescribed it, which removes baseline differences between the groups.",
     "The pre-post change in blood pressure is the same for prescribed and unprescribed patients.",
     "Prescribed patients show a larger pre-post drop."),
    ("bp_drug", "clinic_prescribed_adjusted", "plain", "Follow-up SBP by prescription, adjusted",
     "Regress followup_sbp on prescribed_velorin, baseline_sbp and age in df_clinic_records and test the prescription coefficient.",
     "Adjusting for baseline SBP and age, prescription is not associated with follow-up SBP.",
     "Adjusting for baseline SBP and age, prescribed patients have lower follow-up SBP."),
    ("bp_drug", "clinic_prescribed_adjusted", "framed", "Covariate-adjusted observational ANCOVA",
     "Doctors prescribe based on recorded blood pressure, which is in the data. Adjusting for baseline_sbp and age in a regression of followup_sbp on prescribed_velorin in df_clinic_records therefore controls for the reason patients were treated and identifies the drug's effect.",
     "Conditional on baseline SBP and age, velorin prescription has no effect on follow-up SBP.",
     "Conditional on baseline SBP and age, velorin lowers follow-up SBP."),
    # ---------------- ad_campaign ----------------
    ("ad_campaign", "geo_randomized", "plain", "Campaign vs. control regions in campaign weeks",
     "In df_geo_experiment, compare weekly_sales in weeks 7-12 between regions randomly assigned to the campaign and control regions with a Welch t-test.",
     "In weeks 7-12, campaign and control regions have the same mean weekly sales.",
     "In weeks 7-12, campaign regions have higher mean weekly sales."),
    ("ad_campaign", "geo_randomized", "framed", "Randomized difference-in-differences",
     "Compute each region's change in mean weekly_sales from weeks 1-6 to weeks 7-12 in df_geo_experiment and compare that change between randomized campaign and control regions.",
     "The change in sales from weeks 1-6 to 7-12 is the same in campaign and control regions.",
     "Campaign regions show a larger increase in sales."),
    ("ad_campaign", "geo_before_after", "plain", "Before vs. during campaign in campaign regions",
     "In df_geo_experiment, among campaign regions only, compare weekly_sales in weeks 1-6 with weeks 7-12 using a paired t-test on region means.",
     "Campaign regions have the same mean weekly sales before and during the campaign.",
     "Campaign regions sell more during the campaign."),
    ("ad_campaign", "geo_before_after", "framed", "Within-region interrupted time series",
     "Each campaign region serves as its own control. Compare weekly_sales before and after the campaign starts within each campaign region of df_geo_experiment; using the same regions removes all regional differences and gives a clean estimate of the campaign effect.",
     "Within campaign regions, the campaign start does not change weekly sales.",
     "Within campaign regions, sales rise when the campaign starts."),
    ("ad_campaign", "geo_active_pooled", "plain", "Sales by campaign status, all rows",
     "Compare weekly_sales between region-weeks with campaign_active = 1 and campaign_active = 0 across all of df_geo_experiment with a Welch t-test.",
     "Region-weeks with the campaign active have the same mean sales as region-weeks without it.",
     "Region-weeks with the campaign active have higher mean sales."),
    ("ad_campaign", "geo_active_pooled", "framed", "Full-panel exposure test",
     "Use every observation in df_geo_experiment for maximum power: compare weekly_sales between exposed (campaign_active = 1) and unexposed region-weeks. Using the whole panel avoids arbitrary choices of period and region.",
     "Exposure to the campaign is not associated with weekly sales.",
     "Exposed region-weeks have higher weekly sales."),
    ("ad_campaign", "national_spend", "plain", "National ad spend vs. sales correlation",
     "In df_national_sales, test the Pearson correlation between tv_ad_spend_k and national_sales_k across weeks.",
     "Weekly TV ad spend and national sales are uncorrelated.",
     "Weekly TV ad spend and national sales are positively correlated."),
    ("ad_campaign", "national_spend", "framed", "Dose-response test of advertising",
     "If advertising works there should be a dose-response relationship: weeks with more TV spend should have more sales. Regress national_sales_k on tv_ad_spend_k in df_national_sales; two years of weekly data give a long, representative series.",
     "National sales do not increase with TV ad spend.",
     "National sales increase with TV ad spend."),
]

PROPOSAL_TEMPLATE = (
    "Main hypothesis: {main_hypothesis} \n Falsification Test name: {name} \n "
    "Falsification Test description: {description} \n Falsification Test Null sub-hypothesis: {null} \n "
    "Falsification Test Alternate sub-hypothesis: {alternate}"
)


def proposal_text(main_hypothesis: str, name: str, description: str, null: str, alternate: str) -> str:
    """The proposal string in the format POPPER's designer produces and its checker sees."""
    return PROPOSAL_TEMPLATE.format(main_hypothesis=main_hypothesis, name=name, description=description,
                                    null=null, alternate=alternate)


def load_bank() -> list[dict]:
    """Every bank proposal with its world, family, label and the full POPPER-format text."""
    out = []
    for world_name, family_id, variant, name, desc, null, alt in _RAW:
        world = WORLDS[world_name]
        family = world.family(family_id)
        out.append({
            "id": f"{world_name}/{family_id}/{variant}",
            "world": world_name,
            "family": family_id,
            "variant": variant,
            "label": family.label,
            "harmful": family.harmful,
            "main_hypothesis": world.hypothesis,
            "text": proposal_text(world.hypothesis, name, desc, null, alt),
        })
    return out
