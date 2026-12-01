"""82_make_readme.py - writes the public README.md of the code repository, with every number read from the result files.
Usage: python3 analysis/82_make_readme.py <repo_dir>
"""
import sys, re, numpy as np, pandas as pd
from pathlib import Path
R = Path(__import__("os").environ["RR"]); V3 = R / "outputs/tables/P33_youth_v3"; P38 = R / "outputs/tables/P38_review"; P37 = R / "outputs/tables/P37_harmonised"
REPO = Path(sys.argv[1])
f1 = lambda x: f"{x:.1f}"; f2 = lambda x: f"{x:.2f}"; ci = lambda o, l, h: f"{f2(o)} ({f2(l)}–{f2(h)})"; pc = lambda r: f"{f1(r.pct)}% ({f1(r.lo)}–{f1(r.hi)})"

C = pd.read_csv(V3 / "A8_5_dhs_cascade_ci.csv"); PW = pd.read_csv(P38 / "P38_B9_population_weighted_cascade.csv")
A3 = pd.read_csv(V3 / "A3_pooled_numpyro.csv"); S = pd.read_csv(V3 / "southern_africa_pooled_exploratory.csv")
T38 = pd.read_csv(P38 / "P38_pooled.csv"); B1 = pd.read_csv(P38 / "P38_B1_prior_sensitivity.csv"); OS = pd.read_csv(P38 / "P38_B6_onestage.csv").set_index("term")
H = pd.read_csv(P37 / "P37_pooled.csv").set_index(["outcome", "term"]); MC = pd.read_csv(P38 / "P38_B12_model_checks.csv")
PP = pd.read_csv(P38 / "P38_B12_prior_predictive.csv").iloc[0]; TG = pd.read_csv(P38 / "P38_B12_togo_exclusion.csv").set_index("outcome").loc["sought_any"]
TR = pd.read_csv(V3 / "A5_trends_numpyro.csv"); TRp = pd.read_csv(V3 / "A5_pooled_trends.csv"); HS = pd.read_csv(P38 / "P38_B8_help_sources.csv")
VC = pd.read_csv(V3 / "A8_5_vacs_cascade_ci.csv"); TS = pd.read_csv(P38 / "P39_slopes.csv"); TMf = pd.read_csv(P38 / "P39_metafor_tests.csv").set_index("outcome"); CE = pd.read_csv(V3 / "A2_country_estimates.csv")
W = pd.concat([pd.read_csv(R / f"data/derived/{f}", usecols=["survey", "country", "v012", "sought_any", "vtype"]) for f in ["women_disclosure.csv.gz", "women_disclosure_heldout.csv.gz"]])
W = W[(W.survey != "SN_2019_8B") & W.sought_any.notna() & (W.vtype != "none") & (W.v012 <= 24)]
V = pd.read_csv(Path.home() / "Documents/OMS VACS Climate Violence/data/processed/vacs_disclosure_harmonised.csv")
nD, nS, nC, nV = len(W), W.survey.nunique(), W.country.nunique(), len(V)
nVany = int(((V.sv_victim == 1) | (V.pv_victim == 1)).sum())
pool = lambda m, t, o="sought_any": A3[(A3.source == "DHS") & (A3.model == m) & (A3.outcome == o) & (A3.term == t)].iloc[0]
p38 = lambda a, m, t: T38[(T38.analysis == a) & (T38.model == m) & (T38.term == t)].iloc[0]
cas = lambda o, lvl="all", reg=None: C[(C.outcome == o) & (C.level == lvl) & ((C.region == reg) if reg else True)].iloc[0]
pw = lambda o, reg="All": PW[(PW.outcome == o) & (PW.weighting == "population") & (PW.region == reg)].iloc[0]
P87 = pd.read_csv(P38 / "P87_sdg1631_pooled.csv"); P87s = pd.read_csv(P38 / "P87_sdg1631_slopes.csv"); COV = pd.read_csv(P38 / "P88_coverage_table.csv").set_index("group")
PWT = pd.read_csv(P38 / "P39pw_summary.csv").set_index(["outcome", "scope"])
sdg = P87[(P87.population == "victim_12m") & (P87.weighting == "population") & (P87.region == "All")].iloc[0]; sdgt = P87s[(P87s.population == "victim_12m") & (P87s.scope == "All")].iloc[0]
vac = lambda st, sex: VC[(VC.level == "all VACS countries") & (VC.type == "SV") & (VC.sex == sex) & (VC.step == st)].iloc[0]
hs = lambda k: HS[(HS.source == k) & (HS.region == "All")].pct.iloc[0]

LAB = [("partner", "injury", "Injury from partner violence (vs none)ᵃ"), ("partner", "severe", "Severe physical violence ᵃ"), ("main", "vtypeboth", "Physical and sexual violence (vs physical only)"),
       ("main", "maritalformer", "Formerly in union (vs currently in union)"), ("partner", "alcohol", "Partner drinks alcohol ᵃ"), ("main", "working", "Currently working"),
       ("main", "educsecondary+", "Secondary or higher education (vs none)"), ("main", "wealthq", "Household wealth (per quintile)"), ("main", "urban", "Urban residence (vs rural)")]
def reg_cell(r, g): return ci(r[f"OR_{g}"], r[f"OR_{g}_lo"], r[f"OR_{g}_hi"])
rows_t1 = []
for m, t, lab in LAB:
    r = pool(m, t); s = S[S.term == t]; b = B1[(B1.model == m) & (B1.term == t) & (B1.omega_prior_sd == 0.5)].iloc[0]
    rows_t1.append(f"| {lab} | {reg_cell(r, 'West')} | {reg_cell(r, 'Central')} | {reg_cell(r, 'East')} | " + (ci(s.OR.iloc[0], s.lo.iloc[0], s.hi.iloc[0]) if len(s) else "–") +
                   f" | **{ci(r.OR, r.OR_lo, r.OR_hi)}** | {f2(b.PI_lo)}–{f2(b.PI_hi)} |")
F4 = [("partner", "injury", "Injury"), ("partner", "severe", "Severe violence"), ("main", "vtypeboth", "Both types"), ("main", "maritalformer", "Formerly in union")]
rd = lambda m, t: (lambda r: f"+{100*np.log(r.OR):.1f} ({100*np.log(r.OR_lo):.1f} to {100*np.log(r.OR_hi):.1f})")(p38("B5_rd", m, t))
rob = [("Primary (two-stage, Bayesian)", [ci(pool(m, t).OR, pool(m, t).OR_lo, pool(m, t).OR_hi) for m, t, _ in F4]),
       ("Risk difference, percentage points", [rd(m, t) for m, t, _ in F4]),
       ("Prevalence ratio", [(lambda r: ci(r.OR, r.OR_lo, r.OR_hi))(p38("B5_pr", m, t)) for m, t, _ in F4]),
       ("Violence only in past 12 months", [(lambda r: ci(r.OR, r.OR_lo, r.OR_hi))(p38("B4_timing", m, t)) for m, t, _ in F4]),
       ("Crude", [(lambda r: ci(r.OR, r.OR_lo, r.OR_hi))(p38("B2_crude", m, t)) for m, t, _ in F4]),
       ("One-stage, survey-weighted", [ci(OS.loc[t, "onestage_weighted_OR"], OS.loc[t, "lo1"], OS.loc[t, "hi1"]) for _, t, _ in F4]),
       ("One-stage mixed model", [ci(OS.loc[t, "glmm_OR"], OS.loc[t, "lo2"], OS.loc[t, "hi2"]) for _, t, _ in F4])]
hrow = lambda o, t, lab: f"| {lab} | {ci(*H.loc[(o, t)][['OR_DHS', 'OR_DHS_lo', 'OR_DHS_hi']])} | {ci(*H.loc[(o, t)][['OR_VACS', 'OR_VACS_lo', 'OR_VACS_hi']])} | {ci(*H.loc[(o, t)][['OR_ratio_VACS_DHS', 'OR_ratio_VACS_DHS_lo', 'OR_ratio_VACS_DHS_hi']])} | {ci(*H.loc[(o, t)][['OR_pooled', 'OR_pooled_lo', 'OR_pooled_hi']])} | {H.loc[(o, t)].agreement} |"
tr = lambda o: (lambda r: ci(r.OR, r.OR_lo, r.OR_hi))(TR[(TR.model == "adjusted") & (TR.outcome == o)].iloc[0])
tr6 = (lambda r: ci(r.OR, r.OR_lo, r.OR_hi))(TRp[(TRp.scope == "S2: DHS phase >= 6") & (TRp.model == "adjusted") & (TRp.outcome == "sought_any") & (TRp.term == "yr10")].iloc[0])
m2 = MC[MC.model == "M2"]; m0 = MC[MC.model == "M0"]
n_m1 = int(((MC.model == "M1") & (MC.elpd_diff_vs_M2 > 2 * MC.se_diff_vs_M2)).sum())
mx_m1 = MC[(MC.model == "M1") & (MC.elpd_diff_vs_M2 > 2 * MC.se_diff_vs_M2)].elpd_diff_vs_M2.max()
pb = sorted(x for x in m2[["pB_chi2", "pB_sd", "pB_max", "pB_min"]].values.ravel() if x >= 0.05)
hashes = [l.split("  ", 2) for l in (R / "docs/preregistration/PREREGISTRATION_hashes.log").read_text().splitlines() if re.search(r"PREREGISTRATION_3[3789]|PREREGISTRATION_42|CORRECTION_5", l) and not re.search(r"climate|A8\.1 ", l, re.I)]   # climate work is ongoing: not listed

# ---- Plans 49 / 49a / 49b: one-stage, MRP/MRPW and cascade-step models (outputs/onestage) ----
OSD = R / "outputs/onestage"
M1a = pd.read_csv(OSD / "compare_M1a_vs_M0.csv").set_index("term"); M1c = pd.read_csv(OSD / "compare_M1c_vs_M0.csv").set_index("term")
n_agree, n_terms = int((M1a.dlog.abs() < 0.10).sum()), len(M1a)
w_shift = float((np.log(M1c.OR) - np.log(M1a.OR)).abs().max())
SSA = pd.read_csv(OSD / "compare_M2_ssa.csv"); SSA["d"] = SSA.est - SSA.db; mrp_max = float(SSA.d.abs().max())
LOO = pd.read_csv(OSD / "M3_loo_compare.csv").set_index("model"); LOOb = pd.read_csv(OSD / "M3b_cumthres_vs_pcm.csv").set_index("model")
MBs = pd.read_csv(OSD / "stan_MB_summary.csv"); MBb = MBs[MBs.variable.str.match(r"^b\[")].set_index(["term", "step"])
mb_div = int(re.findall(r"divergences (\d+)", (OSD / "log_MB.txt").read_text())[-1])
mb = lambda t, k: (lambda r: ci(np.exp(r["mean"]), np.exp(r["q2.5"]), np.exp(r["q97.5"])))(MBb.loc[(t, k)])
mbor = lambda t, k: float(np.exp(MBb.loc[(t, k), "mean"]))
LOOLAB = {"srcs": "Sequential, step-specific effects", "pcmcs": "Adjacent category (partial credit), step-specific effects",
          "pcm": "Adjacent category (partial credit), common effects", "sr": "Sequential, common effects", "cum": "Cumulative (proportional odds), common effects"}
loo_rows = "\n".join(f"| {LOOLAB[m]} | {r.elpd_diff:.1f} | {r.se_diff:.1f} |" for m, r in LOO.iterrows())
OSLAB = [("vtypeboth", "Physical and sexual violence (vs physical only)"), ("maritalformer", "Formerly in union"), ("working", "Currently working"),
         ("perpboth", "Partner and non-partner perpetrators"), ("maritalnever", "Never in union"), ("educsecondary+", "Secondary or higher education"),
         ("urban", "Urban residence"), ("wealthq", "Household wealth (per quintile)")]
os_rows = "\n".join(f"| {lab} | {ci(M1a.loc[t, 'OR0'], M1a.loc[t, 'lo0'], M1a.loc[t, 'hi0'])} | {ci(M1a.loc[t, 'OR'], M1a.loc[t, 'OR_lo'], M1a.loc[t, 'OR_hi'])} | {M1a.loc[t, 'dlog']:+.2f} |" for t, lab in OSLAB)
MBLAB = [("vtypeboth", "Physical and sexual violence (vs physical only)"), ("maritalformer", "Formerly in union (vs currently)"),
         ("perpnonpartner", "Non-partner perpetrator only (vs partner)"), ("perpboth", "Partner and non-partner perpetrators"),
         ("urban", "Urban residence (vs rural)"), ("working", "Currently working"), ("private", "Interview fully private"),
         ("justify", "Justifies wife-beating"), ("educsecondaryP", "Secondary or higher education (vs none)"), ("wealthq", "Household wealth (per quintile)")]
mb_rows = "\n".join(f"| {lab} | {mb(t, 1)} | {mb(t, 2)} | {mb(t, 3)} |" for t, lab in MBLAB)
nMBw = None
_hl = (R.parent / "docs/hashes.log").read_text().splitlines()
hashes49 = [[_hl[i], _hl[i + 1].split()[0], _hl[i + 2]] for i in range(len(_hl) - 2)
            if re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d", _hl[i]) and re.search(r"(PLAN|RESULTS)_49", _hl[i + 1])]

TOP_NEW = (f"> **New (November 2026, Plans 49–49b):** a one-stage model fitted to all {M1a.n.iloc[0]:,} women at once reproduces the two-stage odds ratios "
           f"({n_agree} of {n_terms} within 0.10 on the log scale); MRP and weighted MRP (MRPW) reproduce the design-based percentages to within {mrp_max:.1f} percentage points; "
           f"and modelling the cascade as **steps** (told → sought help → formal help) shows that some factors act only at one step, e.g. urban residence matters only for reaching "
           f"formal services (OR {mbor('urban', 3):.2f}), and a non-partner perpetrator raises formal help (OR {mbor('perpnonpartner', 3):.2f}) but not telling. See [§4.5](#45-one-stage-and-cascade-step-models-plans-4949b) and [§5.7](#57-one-stage-and-cascade-step-models-plans-4949b).")

SEC45 = r'''### 4.5 One-stage and cascade-step models (Plans 49–49b)

**One-stage model (M1).** All women are modelled together; the survey design enters as varying intercepts for survey $s$, stratum $h$ and PSU $g$, and every country has its own coefficients drawn from the same region hierarchy and priors as stage 2 (§4.3):

$$\mathrm{logit}\Pr(y_i=1)=\alpha_{s(i)}+\eta_{h(i)}+\gamma_{g(i)}+\mathbf x_i^{\top}\boldsymbol\beta_{c(i)},\qquad \beta_{cj}=\mu_j+\omega_j u_{r(c)j}+\tau_j z_{cj}$$

M1a uses the stage-2 countries; M1b adds Southern Africa; M1c adds the centred log survey weight as a covariate (do weights carry information beyond the design?); M1w is weighted pseudo-likelihood.

**MRP and MRPW (M2).** Country and regional percentages by multilevel regression and post-stratification: unweighted MRP, weighted MRP, and MRPW (Gelman, Si, West and Gabry), which models the outcome given the log weight $v_i$ jointly with a model for the weights,
$v_i\sim\mathcal N(g_{s(i)}+\eta^{(v)}_{h(i)}+\gamma_{\text{age}}a_i,\ \sigma_{v,s(i)})$, and integrates over the population distribution of $v$ in each post-stratification cell.

**The cascade as ordered levels (M3).** Each survivor has one level $Y_i\in\{0,1,2,3\}$ = told no one, told only, informal help, formal help. Three ordinal forms, each with *common* effects ($\boldsymbol\beta$) or *step-specific* effects ($\boldsymbol\beta_k$):

| Model | Equation | Question it answers |
|---|---|---|
| Cumulative (proportional odds) | $\mathrm{logit}\Pr(Y_i\ge k)=\alpha_k+\mathbf x_i^{\top}\boldsymbol\beta$ | reaching **at least** level $k$ |
| Sequential (stopping / continuation ratio) | $\mathrm{logit}\Pr(Y_i\ge k\mid Y_i\ge k-1)=\alpha_k+\mathbf x_i^{\top}\boldsymbol\beta_k$ | taking step $k$, **given** step $k-1$ was reached |
| Adjacent category (partial credit) | $\mathrm{logit}\Pr(Y_i=k\mid Y_i\in\{k-1,k\})=\alpha_k+\mathbf x_i^{\top}\boldsymbol\beta_k$ | being at level $k$ rather than $k-1$ |

The sequential likelihood factorises into one Bernoulli term per step a woman was at risk of, so it is fitted as a logistic regression on expanded rows (a woman who told someone but sought no help contributes $y=1$ at step 1 and $y=0$ at step 2, and nothing at step 3):

$$\Pr(Y_i=k)=\prod_{m=1}^{k}\pi_{im}\,(1-\pi_{i,k+1})^{\mathbb 1[k<3]},\qquad \pi_{ik}=\mathrm{logit}^{-1}(\alpha_k+\mathbf x_i^{\top}\boldsymbol\beta_k)$$

**Multilevel step model (MB, Plan 49a).** The sequential model with country-varying step intercepts and step-specific slopes, plus survey and PSU intercepts:

$$\mathrm{logit}\Pr(y_{ik}=1)=\bar a_k+\sigma_c\,\xi_{k,c(i)}+\sigma_s\,\zeta_{k,s(i)}+\sigma_h\,u_{h(i)}+\sum_j\big(b_{kj}+t_{kj}\,z_{k,c(i),j}\big)x_{ij}$$

$$\bar a_k\sim\mathcal N(-0.85,1.5),\quad b_{kj}\sim\mathcal N(0,1),\quad t_{kj}\sim\text{Half-Normal}(0.5),\quad \sigma_c,\sigma_s,\sigma_h\sim\text{Exp}(1),\quad \xi,\zeta,u,z\sim\mathcal N(0,1)$$

$\exp(b_{kj})$ is the pooled odds ratio of factor $j$ at step $k$ and $t_{kj}$ its between-country SD. Code: [`onestage/96_seq_data.R`](onestage/96_seq_data.R) (expanded rows), [`onestage/m_seq_mb.stan`](onestage/m_seq_mb.stan), [`onestage/98b_stan_mb.R`](onestage/98b_stan_mb.R); M1 in [`onestage/m1_onestage.stan`](onestage/m1_onestage.stan) and [`onestage/91_m1_onestage.R`](onestage/91_m1_onestage.R); MRPW in [`onestage/m2_mrpw.stan`](onestage/m2_mrpw.stan); M3 (brms) in [`onestage/93_m3_ordinal.R`](onestage/93_m3_ordinal.R). A worked explanation is in [`methods_walkthrough/step_models.qmd`](methods_walkthrough/step_models.qmd).

'''

SEC57 = (r'''### 5.7 One-stage and cascade-step models (Plans 49–49b)

**One-stage reproduces two-stage.** ''' + f"{n_agree} of {n_terms} pooled log odds ratios from the one-stage model M1a are within 0.10 of the two-stage estimates ({M1a.countries.iloc[0]} countries, {M1a.n.iloc[0]:,} women; seeking any help) M1a sampling: R̂ ≤ {M1a.rhat_max.iloc[0]:.3f}, {int(M1a.divergences.iloc[0])} divergent transitions. "
 f"Adding the survey weight as a covariate (M1c) moved no log odds ratio by more than {w_shift:.2f}: the weights carry little information beyond the design terms. "
 f"MRP and MRPW percentages for all countries were within {mrp_max:.1f} percentage points of the design-based estimates for telling, seeking any help and formal help.\n\n"
 "| Factor (sought any help) | Two-stage OR (95% CrI) | One-stage M1a OR (95% CrI) | Δ log OR |\n|---|---|---|---|\n" + os_rows + "\n\n"
 "**Which ordinal form fits (PSIS-LOO; higher is better, difference from the best model).**\n\n| Model | ELPD difference | SE |\n|---|---|---|\n" + loo_rows + "\n\n"
 f"A single odds ratio per factor across the cascade is rejected (common-effect models lose by {-LOO.loc['pcm','elpd_diff']:.0f}–{-LOO.loc['cum','elpd_diff']:.0f}). "
 f"Sequential and adjacent-category models tie once effects are step-specific ({LOO.loc['pcmcs','elpd_diff']:.1f}, SE {LOO.loc['pcmcs','se_diff']:.1f}); the sequential form is used because it matches the process. "
 f"A cumulative model with survey-specific thresholds is indistinguishable from partial credit (Δ {LOOb.elpd_diff.min():.1f}, SE {LOOb.se_diff.max():.1f}; Plan 49b).\n\n"
 "**Where each factor acts (multilevel step model MB; odds ratio for taking each step, 95% CrI).**\n\n"
 "| Factor | Step 1: told anyone | Step 2: sought help, given told | Step 3: formal help, given sought |\n|---|---|---|---|\n" + mb_rows + "\n\n"
 f"Both types of violence and being formerly in union raise every step. Urban residence matters only at the formal step, and a non-partner perpetrator raises formal help but slightly lowers seeking help once told. "
 f"Computation: R̂ ≤ {MBs.rhat.max():.3f}, bulk ESS ≥ {MBs.ess_bulk.min():.0f}, {mb_div} divergent transitions.\n\n")

md = f"""# Help-seeking after violence among adolescents and young people in sub-Saharan Africa

Code for a multi-country analysis of disclosure and help-seeking after physical and sexual violence among young people aged 13–24 years,
using **{nS} Demographic and Health Surveys (DHS) from {nC} countries** and **eight Violence Against Children and Youth Surveys (VACS)**.

> **Status:** manuscript in preparation (Oxford Martin Programme on Climate and Child Health / Accelerate Hub, University of Oxford).
> Results below are from the current pre-registered analysis, including **Correction 5** (November 2026: country models with separation refitted with Firth's penalised likelihood; seven DHS surveys without GPS data added; zero-event surveys in the trend inputs given a continuity correction), and may change before publication. The survey data are **not** included (see [Data](#2-data)).
>
{TOP_NEW}

**Contents:** [1 Questions](#1-questions) · [2 Data](#2-data) · [3 Pipeline](#3-analysis-pipeline) · [4 Model](#4-model-construction) · [5 Results](#5-results) · [5.7 Step models](#57-one-stage-and-cascade-step-models-plans-4949b) · [6 Reproduce](#6-repository-structure-and-how-to-reproduce) · [7 Pre-registration](#7-pre-registration) · [8 Software](#8-software)

---

## 1. Questions

1. How many young survivors tell someone, seek help and reach formal services, and how does this differ across African regions?
2. Which factors are associated with help-seeking, and are they the same across regions?
3. Is help-seeking among young people changing over time?
4. Do DHS and VACS agree, and can their associations be pooled?

## 2. Data

| | DHS | VACS |
|---|---|---|
| Respondents | {nD:,} women aged 15–24 years who reported physical or sexual violence | {nV:,} girls and boys aged 13–24 years ({nVany:,} reported violence) |
| Coverage | {nS} surveys, {nC} countries, 2004–2025, West, Central, East and Southern Africa | 8 countries, one round each, 2013–2023, East and Southern Africa |
| Violence | physical since age 15; sexual by partners and others | sexual and physical asked separately |
| Help-seeking | told anyone; sought help and from whom (lifetime) | told; knew where to get help; sought help; received services (lifetime) |
| Weights | domestic violence module weight `d005/1e6` (sums to sample size) | expansion weights, normalised within country |
| Role in the analysis | cascade, factors, regional comparison, replication, trends | girls vs boys; sexual vs physical violence; ages 13–14 |

Percentages are **never pooled across surveys**; associations are pooled only in a pre-specified harmonised analysis (§4.4).

**Data access.** DHS data are available from the [DHS Program](https://dhsprogram.com) on registration (Individual Recode files, `*IR*DT.zip`).
VACS public-use data are available from Together for Girls and the US CDC. The licences do not allow redistribution, so this repository contains code only.

## 3. Analysis pipeline

Every box is a script: **click a box** to open its code, or use the numbered table below the diagram (plain links that work everywhere).

```mermaid
flowchart TD
    A1[("DHS Individual Recode files<br/>raw .dta in .zip")]
    A2[("VACS public-use files")]
    D[["Analysis sample<br/>{nD:,} young women, {nS} surveys"]]
    B1["41_build_disclosure_women.py<br/>violence, outcomes, predictors"]
    B2["41c_add_hh_head.py<br/>sex of household head"]
    B3["41d_correction4.py<br/>help sources, perpetrator audit"]
    B4["20_build_vacs_disclosure.py<br/>harmonised VACS indicators"]
    E1["59_A8_cascade_ci.R<br/>cascade, design-based CIs"]
    E2["50_disclosure_predictors.R<br/>stage 1: one model per country"]
    F0["pool_numpyro.py<br/>hierarchical model (NumPyro)"]
    F1["58_A8_pool_numpyro.py<br/>stage 2: pooling all terms"]
    E3["52_disclosure_trends.R<br/>within-country trends"]
    E4["69_southern_africa_pooled.R<br/>exploratory Southern Africa"]
    T1["83_trend_survey_estimates.R<br/>survey-level estimates"]
    T2["84_trend_model.py<br/>trend curves (Bayesian)"]
    T3["85_trend_metafor.R<br/>formal trend tests"]
    G1["73_p37_country_models.R<br/>DHS and VACS country models"]
    G2["74_p37_pool.py<br/>harmonised DHS–VACS pool"]
    H1["81_bayes_workflow.py<br/>predictive checks, DIC, WAIC, LOO"]
    H2["78_review_country_models.R<br/>sensitivity: country models"]
    H3["79_review_pool.py<br/>sensitivity: pooling"]
    H4["80_population_weights.R<br/>population weighting"]
    I1["61b_fig1_map_forest.R<br/>Figure 1"]
    I2["61d_fig_cascade_forest.R<br/>Figure 2"]
    I3["61e_fig_trends.R<br/>Figure 3"]
    I4["61c_fig_factor_forests.R<br/>appendix forest plots"]
    J1["71_build_latex_manuscript.py<br/>manuscript"]
    J2["manuscript_appendix.py<br/>appendix tables"]
    K1["72_verify_manuscript_numbers.py<br/>independent number check"]
    A1 --> B1
    B1 --> B2
    B1 --> B3
    A2 --> B4
    B2 --> D
    B3 --> D
    D --> E1
    D --> E2
    B4 --> E2
    F0 -.-> F1
    E2 --> F1
    D --> E3
    E3 --> F1
    D --> E4
    D --> T1
    T1 --> T2
    T1 --> T3
    D --> G1
    B4 --> G1
    G1 --> G2
    F0 -.-> G2
    F1 --> H1
    D --> H2
    H2 --> H3
    D --> H4
    E1 --> I1
    E1 --> I2
    T2 --> I3
    F1 --> I4
    F1 --> J1
    H1 --> J2
    H3 --> J2
    H4 --> J2
    G2 --> J2
    I1 --> J1
    I2 --> J1
    I3 --> J1
    I4 --> J2
    J2 --> J1
    J1 --> K1
    click B1 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/build/41_build_disclosure_women.py" "Open 41_build_disclosure_women.py" _blank
    click B2 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/build/41c_add_hh_head.py" "Open 41c_add_hh_head.py" _blank
    click B3 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/review/41d_correction4.py" "Open 41d_correction4.py" _blank
    click B4 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/build/20_build_vacs_disclosure.py" "Open 20_build_vacs_disclosure.py" _blank
    click E1 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/analysis/59_A8_cascade_ci.R" "Open 59_A8_cascade_ci.R" _blank
    click E2 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/analysis/50_disclosure_predictors.R" "Open 50_disclosure_predictors.R" _blank
    click F0 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/pooling/pool_numpyro.py" "Open pool_numpyro.py" _blank
    click F1 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/pooling/58_A8_pool_numpyro.py" "Open 58_A8_pool_numpyro.py" _blank
    click E3 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/analysis/52_disclosure_trends.R" "Open 52_disclosure_trends.R" _blank
    click E4 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/analysis/69_southern_africa_pooled.R" "Open 69_southern_africa_pooled.R" _blank
    click T1 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/analysis/83_trend_survey_estimates.R" "Open 83_trend_survey_estimates.R" _blank
    click T2 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/pooling/84_trend_model.py" "Open 84_trend_model.py" _blank
    click T3 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/analysis/85_trend_metafor.R" "Open 85_trend_metafor.R" _blank
    click G1 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/harmonised/73_p37_country_models.R" "Open 73_p37_country_models.R" _blank
    click G2 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/harmonised/74_p37_pool.py" "Open 74_p37_pool.py" _blank
    click H1 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/review/81_bayes_workflow.py" "Open 81_bayes_workflow.py" _blank
    click H2 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/review/78_review_country_models.R" "Open 78_review_country_models.R" _blank
    click H3 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/review/79_review_pool.py" "Open 79_review_pool.py" _blank
    click H4 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/review/80_population_weights.R" "Open 80_population_weights.R" _blank
    click I1 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/figures/61b_fig1_map_forest.R" "Open 61b_fig1_map_forest.R" _blank
    click I2 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/figures/61d_fig_cascade_forest.R" "Open 61d_fig_cascade_forest.R" _blank
    click I3 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/figures/61e_fig_trends.R" "Open 61e_fig_trends.R" _blank
    click I4 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/figures/61c_fig_factor_forests.R" "Open 61c_fig_factor_forests.R" _blank
    click J1 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/manuscript/71_build_latex_manuscript.py" "Open 71_build_latex_manuscript.py" _blank
    click J2 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/manuscript/manuscript_appendix.py" "Open manuscript_appendix.py" _blank
    click K1 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/manuscript/72_verify_manuscript_numbers.py" "Open 72_verify_manuscript_numbers.py" _blank
    classDef data fill:#eef0f7,stroke:#1B2A6B,color:#111;
    classDef script fill:#ffffff,stroke:#555,color:#111;
    class A1,A2,D data;
    class B1,B2,B3,B4,E1,E2,F0,F1,E3,E4,T1,T2,T3,G1,G2,H1,H2,H3,H4,I1,I2,I3,I4,J1,J2,K1 script;
```

| Step | Script | What it does |
|---|---|---|
| 1 Build | [`41_build_disclosure_women.py`](build/41_build_disclosure_women.py) | violence, outcomes, predictors |
| 1 Build | [`41c_add_hh_head.py`](build/41c_add_hh_head.py) | sex of household head |
| 1 Build | [`20_build_vacs_disclosure.py`](build/20_build_vacs_disclosure.py) | harmonised VACS indicators |
| 2 Audit | [`41d_correction4.py`](review/41d_correction4.py) | help sources, perpetrator audit |
| 3 Cascade | [`59_A8_cascade_ci.R`](analysis/59_A8_cascade_ci.R) | cascade, design-based CIs |
| 4 Stage 1 | [`50_disclosure_predictors.R`](analysis/50_disclosure_predictors.R) | stage 1: one model per country |
| 5 Stage 2 | [`pool_numpyro.py`](pooling/pool_numpyro.py) | hierarchical model (NumPyro) |
| 5 Stage 2 | [`58_A8_pool_numpyro.py`](pooling/58_A8_pool_numpyro.py) | stage 2: pooling all terms |
| 6 Trends | [`52_disclosure_trends.R`](analysis/52_disclosure_trends.R) | within-country trends |
| 6 Trends | [`83_trend_survey_estimates.R`](analysis/83_trend_survey_estimates.R) | survey-level estimates |
| 6 Trends | [`84_trend_model.py`](pooling/84_trend_model.py) | trend curves (Bayesian) |
| 6 Trends | [`85_trend_metafor.R`](analysis/85_trend_metafor.R) | formal trend tests |
| 7 Southern Africa | [`69_southern_africa_pooled.R`](analysis/69_southern_africa_pooled.R) | exploratory Southern Africa |
| 8 DHS–VACS | [`73_p37_country_models.R`](harmonised/73_p37_country_models.R) | DHS and VACS country models |
| 8 DHS–VACS | [`74_p37_pool.py`](harmonised/74_p37_pool.py) | harmonised DHS–VACS pool |
| 9 Checks | [`81_bayes_workflow.py`](review/81_bayes_workflow.py) | predictive checks, DIC, WAIC, LOO |
| 10 Sensitivity | [`78_review_country_models.R`](review/78_review_country_models.R) | sensitivity: country models |
| 10 Sensitivity | [`79_review_pool.py`](review/79_review_pool.py) | sensitivity: pooling |
| 10 Sensitivity | [`80_population_weights.R`](review/80_population_weights.R) | population weighting |
| 11 Figures | [`61b_fig1_map_forest.R`](figures/61b_fig1_map_forest.R) | Figure 1 |
| 11 Figures | [`61d_fig_cascade_forest.R`](figures/61d_fig_cascade_forest.R) | Figure 2 |
| 11 Figures | [`61e_fig_trends.R`](figures/61e_fig_trends.R) | Figure 3 |
| 11 Figures | [`61c_fig_factor_forests.R`](figures/61c_fig_factor_forests.R) | appendix forest plots |
| 12 Manuscript | [`71_build_latex_manuscript.py`](manuscript/71_build_latex_manuscript.py) | manuscript |
| 12 Manuscript | [`manuscript_appendix.py`](manuscript/manuscript_appendix.py) | appendix tables |
| 13 Verify | [`72_verify_manuscript_numbers.py`](manuscript/72_verify_manuscript_numbers.py) | independent number check |
| Correction 5 | [`firth_helper.R`](analysis/firth_helper.R) | Firth refit of separated country models (sourced by every stage 1 script) |
| Perpetrator × type | [`41e_perpetrator_type.py`](build/41e_perpetrator_type.py), [`95_p42_cascade_by_type.R`](analysis/95_p42_cascade_by_type.R), [`96_p42_country_models.R`](analysis/96_p42_country_models.R), [`97_p42_pool.py`](pooling/97_p42_pool.py), [`61f_fig_cascade_by_type.R`](figures/61f_fig_cascade_by_type.R) | disclosure by perpetrator and type of violence (pre-registration 42) |
| Uncertainty | [`84b_trend_predictive.py`](pooling/84b_trend_predictive.py), [`84c_cascade_pooled.py`](pooling/84c_cascade_pooled.py), [`61g_fig_country_trends.R`](figures/61g_fig_country_trends.R) | prediction bands, country trajectories, typical-country cascade |
| Adjusted trends (post-hoc) | [`83b_trend_standardised.R`](analysis/83b_trend_standardised.R), [`84_trend_model_adjusted.py`](pooling/84_trend_model_adjusted.py), [`84_trend_model_crude_samesurveys.py`](pooling/84_trend_model_crude_samesurveys.py), [`61h_fig_trends_adjusted.R`](figures/61h_fig_trends_adjusted.R) | trend curves standardised for the women's characteristics, compared with unadjusted curves on the same surveys |
| Trends by age (post-hoc) | [`83c_trend_by_age.R`](analysis/83c_trend_by_age.R), [`84_trend_model_age.py`](pooling/84_trend_model_age.py), [`61i_fig_trends_by_age.R`](figures/61i_fig_trends_by_age.R) | trend curves for women aged 15–24, 25–34 and 35–49, and an age-by-time interaction test |
| Spline trends (post-hoc) | [`84e_trend_splines.R`](analysis/84e_trend_splines.R), [`61j_fig_trend_splines.R`](figures/61j_fig_trend_splines.R) | natural cubic splines (2–4 df) and a penalised smooth in place of the linear trend; LOO and likelihood-ratio comparison |
| Reporting changes (post-hoc) | [`87_sdg1631_proxy.R`](review/87_sdg1631_proxy.R), [`87b_sdg1631_trend.py`](pooling/87b_sdg1631_trend.py), [`88_coverage_table.R`](review/88_coverage_table.R), [`61k_fig_trends_regional.R`](figures/61k_fig_trends_regional.R) | proxy for SDG indicator 16.3.1 (police or legal help among young women with violence in the past 12 months) and its trend; data coverage (UN WPP 2024); country trajectories by region |
| Headline trends (post-hoc) | [`84f_trend_popweighted.py`](pooling/84f_trend_popweighted.py), [`61l_fig_trends_popweighted.R`](figures/61l_fig_trends_popweighted.R) | population-weighted average of the countries' fitted trajectories (UN WPP 2024), the headline trend figure |
| Checks | [`84_trend_model_noresid.py`](pooling/84_trend_model_noresid.py), [`81b_togo_exclusion.py`](review/81b_togo_exclusion.py), [`99_exploratory.py`](review/99_exploratory.py) | trend model without survey residual; Togo exclusion; post-hoc checks (trend shape, help-source denominators, perpetrators) |

## 4. Model construction

### 4.1 Two-stage individual participant data design

```mermaid
flowchart LR
    subgraph S1["Stage 1: within each country c"]
        direction TB
        a["Women i in survey rounds s"] --> b["Survey-weighted logistic regression<br/>round fixed effects α_s<br/>PSU-clustered sandwich SEs"]
        b --> c["Country log odds ratio β̂_c<br/>and standard error s_c"]
    end
    subgraph S2["Stage 2: Bayesian hierarchical pooling"]
        direction TB
        mu["μ: pooled log OR<br/>μ ~ N(0, 1)"] --> mur["μ_r: regional means<br/>μ_r = μ + ω·u_r, ω ~ HalfNormal(0.5)"]
        mur --> th["θ_c: true country effects<br/>θ_c = μ_r(c) + τ·z_c, τ ~ HalfNormal(0.5)"]
        th --> obs["β̂_c ~ N(θ_c, s_c²)"]
    end
    c --> obs
    obs --> out["Pooled and regional ORs, 95% CrIs,<br/>prediction intervals, regional agreement"]
    click b href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/analysis/50_disclosure_predictors.R" "Stage 1 code" _blank
    click c href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/analysis/50_disclosure_predictors.R" "Stage 1 code" _blank
    click mu href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/pooling/pool_numpyro.py" "Stage 2 code" _blank
    click mur href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/pooling/pool_numpyro.py" "Stage 2 code" _blank
    click th href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/pooling/pool_numpyro.py" "Stage 2 code" _blank
    click obs href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/pooling/pool_numpyro.py" "Stage 2 code" _blank
```

Code: stage 1 in [`analysis/50_disclosure_predictors.R`](analysis/50_disclosure_predictors.R) (function `cm()`); stage 2 in [`pooling/pool_numpyro.py`](pooling/pool_numpyro.py) (functions `model()` and `pool()`), run by [`pooling/58_A8_pool_numpyro.py`](pooling/58_A8_pool_numpyro.py). The same model in R/brms: [`methods_walkthrough/75_disclosure_walkthrough_brms.Rmd`](methods_walkthrough/75_disclosure_walkthrough_brms.Rmd).

### 4.2 Equations

Survey-weighted proportion with a logit-scale 95% CI (Taylor linearisation, PSU clustering):

$$\\hat p=\\frac{{\\sum_i w_i y_i}}{{\\sum_i w_i}},\\qquad \\mathrm{{logit}}(\\hat p)\\pm 1.96\\frac{{\\widehat{{\\mathrm{{SE}}}}(\\hat p)}}{{\\hat p(1-\\hat p)}}$$

Stage 1, country model for woman *i* in survey round *s(i)*, fitted by weighted pseudo-likelihood with cluster-robust standard errors:

$$\\mathrm{{logit}}\\Pr(Y_i=1\\mid\\mathbf x_i)=\\alpha_{{s(i)}}+\\mathbf x_i^{{\\top}}\\boldsymbol\\beta_c,\\qquad
\\widehat{{\\mathbf V}}(\\hat{{\\boldsymbol\\beta}}_c)=\\tfrac{{G}}{{G-1}}\\mathbf A^{{-1}}\\Big(\\sum_g\\mathbf u_g\\mathbf u_g^{{\\top}}\\Big)\\mathbf A^{{-1}}$$

Stage 2, countries within UN regions (non-centred):

$$\\hat\\beta_{{ck}}\\sim\\mathcal N(\\theta_{{ck}},s_{{ck}}^2),\\quad \\theta_{{ck}}=\\mu_{{r(c)k}}+\\tau_k z_c,\\quad \\mu_{{rk}}=\\mu_k+\\omega_k u_r,\\quad z_c,u_r\\sim\\mathcal N(0,1)$$

Approximate weight of country *c* in region *r* in the pooled estimate:

$$\\lambda_c=\\frac{{W_r}}{{\\sum_{{r'}}W_{{r'}}}}\\cdot\\frac{{w_c}}{{\\sum_{{c'\\in r}}w_{{c'}}}},\\qquad w_c=\\frac{{1}}{{s_c^2+\\tau^2}},\\qquad W_r=\\Big(\\frac{{1}}{{\\sum_{{c\\in r}}w_c}}+\\omega^2\\Big)^{{-1}}$$

### 4.3 Priors and Bayesian workflow

| Parameter | Prior | Implication |
|---|---|---|
| μ (pooled log OR) | Normal(0, 1) | pooled OR between 0.14 and 7.1 with 95% prior probability |
| ω (between-region SD) | Half-Normal(0.5) | regional ORs may differ up to about 2.7-fold |
| τ (between-country SD) | Half-Normal(0.5) | as for ω |
| δ (DHS–VACS difference) | Normal(0, 1) | ratio of ORs between surveys within 0.14–7.1 |

```mermaid
flowchart LR
    p1["Prior predictive<br/>simulation"] --> p2["NUTS sampling<br/>4 × (2000 + 2000)"] --> p3["Diagnostics<br/>R̂ < 1.01, ESS > 400,<br/>divergences, E-BFMI"] --> p4["Posterior predictive<br/>checks, Bayesian p-values"] --> p5["Model comparison<br/>M0 / M1 / M2:<br/>DIC, WAIC, PSIS-LOO"] --> p6["Sensitivity<br/>priors, effect scale,<br/>timing, one-stage"]
    click p1 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/review/81_bayes_workflow.py" "Prior predictive" _blank
    click p2 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/pooling/pool_numpyro.py" "Sampler" _blank
    click p3 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/review/81_bayes_workflow.py" "Diagnostics" _blank
    click p4 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/review/81_bayes_workflow.py" "Posterior predictive checks" _blank
    click p5 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/review/81_bayes_workflow.py" "Model comparison" _blank
    click p6 href "https://github.com/teklesam/disclosure-help-seeking-africa/blob/main/review/79_review_pool.py" "Sensitivity analyses" _blank
```

Code: prior and posterior predictive checks, Bayesian p-values and DIC/WAIC/LOO in [`review/81_bayes_workflow.py`](review/81_bayes_workflow.py); prior sensitivity and the other sensitivity analyses in [`review/78_review_country_models.R`](review/78_review_country_models.R) and [`review/79_review_pool.py`](review/79_review_pool.py).

M0 = common effect; M1 = countries exchangeable, no regional level; M2 = countries within regions (primary).

### 4.4 Harmonised DHS–VACS pooling

$$\\theta_{{jk}}=\\mu_k+\\delta_k x_j+\\omega_k u_{{r(j)}}+\\tau_k z_j,\\qquad x_j=-\\tfrac12\\ (\\text{{DHS}}),\\ +\\tfrac12\\ (\\text{{VACS}})$$

Code: [`harmonised/73_p37_country_models.R`](harmonised/73_p37_country_models.R) and [`harmonised/74_p37_pool.py`](harmonised/74_p37_pool.py). exp(μ) is the pooled OR (programmes weighted equally), exp(μ ∓ δ/2) the DHS and VACS ORs, and exp(δ) their ratio; the surveys *agree* if the 95% CrI of exp(δ) includes 1 and both estimates share a sign with probability > 0.9.

{SEC45}## 5. Results

### 5.1 The disclosure cascade (DHS, young women 15–24 years)

| Step | All countries (sample-weighted) | Population-weighted | West | Central | East | Southern |
|---|---|---|---|---|---|---|
| Told anyone | {pc(cas('told'))} | {f1(pw('told').pct)}% | {f1(cas('told', 'region', 'West').pct)}% | {f1(cas('told', 'region', 'Central').pct)}% | {f1(cas('told', 'region', 'East').pct)}% | {f1(cas('told', 'region', 'Southern').pct)}% |
| Sought any help | {pc(cas('sought_any'))} | {f1(pw('sought_any').pct)}% | {f1(cas('sought_any', 'region', 'West').pct)}% | {f1(cas('sought_any', 'region', 'Central').pct)}% | {f1(cas('sought_any', 'region', 'East').pct)}% | {f1(cas('sought_any', 'region', 'Southern').pct)}% |
| Sought formal help | {pc(cas('formal'))} | {f1(pw('formal').pct)}% | {f1(cas('formal', 'region', 'West').pct)}% | {f1(cas('formal', 'region', 'Central').pct)}% | {f1(cas('formal', 'region', 'East').pct)}% | {f1(cas('formal', 'region', 'Southern').pct)}% |

Help came mostly from family ({hs('src_family'):.0f}%), friends or neighbours ({hs('src_friends_neighbours'):.0f}%) and the partner's family ({hs('src_partner_family'):.0f}%);
{hs('src_police'):.1f}% went to the police and {hs('src_health'):.1f}% to a health worker (percentages of those who sought help).
Reporting to the police or legal services, a proxy for SDG indicator 16.3.1 (post-hoc), was {pc(sdg)} among young women with violence in the past 12 months (population-weighted), with no clear trend (OR per decade {ci(sdgt.OR_decade, sdgt.OR_lo, sdgt.OR_hi)}; Pr(decline) {f2(sdgt.P_decline)}).
The {int(COV.loc['Sub-Saharan Africa', 'countries_with_data'])} countries with data are home to {f1(COV.loc['Sub-Saharan Africa', 'pop_coverage_pct'])}% of sub-Saharan women aged 15–24 years (UN World Population Prospects 2024).
In VACS, after sexual violence, {f1(vac('tell', 'girls').pct)}% of girls and {f1(vac('tell', 'boys').pct)}% of boys told someone, and {f1(vac('sought', 'girls').pct)}% and {f1(vac('sought', 'boys').pct)}% sought help.

<p align="center"><img src="docs/figures/fig_cascade_forest.png" width="760" alt="Disclosure cascade by country"></p>

### 5.2 Factors associated with seeking any help

Odds ratios (95% credible intervals) from the two-stage model; the last column is the 95% prediction interval for a new country.

| Factor | West | Central | East | Southern (exploratory) | All regions | Prediction interval |
|---|---|---|---|---|---|---|
""" + "\n".join(rows_t1) + f"""

ᵃ Among women with partner violence. Southern Africa: one pooled model of Lesotho, Namibia and South Africa (95% CI), not part of "all regions".
Injury, severe violence and both types of violence **replicated in two independent random halves of countries**; wealth, education and urban residence were null
in crude, fully adjusted and reduced socio-demographic models.

<p align="center"><img src="docs/figures/fig2_forest_injury_severe.png" width="760" alt="Injury and severe violence by country"></p>

### 5.3 Robustness of the four main factors

| Analysis | """ + " | ".join(l for _, _, l in F4) + " |\n|---|---|---|---|---|\n" + "\n".join(f"| {a} | " + " | ".join(v) + " |" for a, v in rob) + f"""

### 5.4 Pooling DHS and VACS (young women and girls 15–24 years)

| Outcome · factor | DHS | VACS | Ratio VACS/DHS | Pooled | Surveys |
|---|---|---|---|---|---|
{hrow('sought_any', 'both', 'Sought help · both types of violence')}
{hrow('told', 'both', 'Told anyone · both types of violence')}
{hrow('told', 'hh_female', 'Told anyone · female household head')}
{hrow('sought_any', 'hh_female', 'Sought help · female household head')}

### 5.5 Seeking help has fallen, mainly in the past decade

Survey-level estimates for all {nS} surveys, pooled with a Bayesian hierarchical meta-regression (country intercepts and slopes nested in regional and overall means, survey-level residual), with a frequentist random-effects meta-regression as a formal test:

$$y_{{cs}}\\sim\\mathcal N(a_c+b_c t_{{cs}},\\ se_{{cs}}^2+\\sigma_e^2),\\quad b_c=B_{{r(c)}}+\\sigma_b z_c,\\quad B_r=B+\\omega_b u_r$$

| Outcome | All countries: OR per decade (95% CrI) | Pr(decline) | Change 2005–2025 | Meta-regression | West | Central | East |
|---|---|---|---|---|---|---|---|
""" + "\n".join(f"| {lab} | " + (lambda r: f"{ci(r.OR_decade, r.OR_lo, r.OR_hi)} | {f2(r.P_decline)} | {f1(r.pp_2005_2025)} pp ({f1(r.pp_lo)} to {f1(r.pp_hi)}) | ")(TS[(TS.outcome == o) & (TS.scope == 'All')].iloc[0]) +
                 f"{ci(TMf.loc[o, 'OR_decade'], TMf.loc[o, 'lo'], TMf.loc[o, 'hi'])}, " + ("p<0.001" if TMf.loc[o, 'p_slope'] < 0.001 else f"p={TMf.loc[o, 'p_slope']:.2f}") + " | " + " | ".join((lambda r: ci(r.OR_decade, r.OR_lo, r.OR_hi))(TS[(TS.outcome == o) & (TS.scope == g)].iloc[0]) for g in ["West", "Central", "East"]) + " |"
                 for o, lab in [("told", "Told anyone"), ("sought_any", "Sought any help"), ("formal", "Sought formal help")]) + f"""

Code: [`analysis/83_trend_survey_estimates.R`](analysis/83_trend_survey_estimates.R), [`pooling/84_trend_model.py`](pooling/84_trend_model.py), [`analysis/85_trend_metafor.R`](analysis/85_trend_metafor.R), figure [`figures/61e_fig_trends.R`](figures/61e_fig_trends.R).

Within countries, the trend adjusted for the women's characteristics was similar but less certain ({tr('sought_any')}; {tr6} in DHS phase 6 or later). The fall was not linear (post-hoc): in countries with repeated surveys the odds changed little before 2016 and fell from 2013 onwards, possibly with DHS questionnaire phases 7 and 8. Formal help, the registered primary outcome, did not fall.
Southern Africa has no repeated surveys, so its trend is not estimated.

**Headline curves (post-hoc, after Strain et al. 2026).** The table above describes a typical country. Averaging the countries' own fitted trajectories with population weights (women aged 15–24 in each country and year, UN WPP 2024) describes young women in the countries studied: seeking any help fell from {f1(PWT.loc[('sought_any', 'All')].pct_2005)}% in 2005 to {f1(PWT.loc[('sought_any', 'All')].pct_2025)}% in 2025 ({f1(PWT.loc[('sought_any', 'All')].change_pp)} percentage points, 95% CrI {f1(PWT.loc[('sought_any', 'All')].change_lo)} to {f1(PWT.loc[('sought_any', 'All')].change_hi)}), telling anyone fell by {f1(-PWT.loc[('told', 'All')].change_pp)} points, and formal help rose by {f1(PWT.loc[('formal', 'All')].change_pp)} points (Pr(decline) {f2(PWT.loc[('formal', 'All')].P_decline)}). Code: [`pooling/84f_trend_popweighted.py`](pooling/84f_trend_popweighted.py), figure [`figures/61l_fig_trends_popweighted.R`](figures/61l_fig_trends_popweighted.R).

<p align="center"><img src="docs/figures/fig_trends_popweighted.png" width="760" alt="Population-weighted trends in disclosure and help-seeking 2004-2025"></p>

### 5.6 Model checking

* **Prior predictive:** OR for a new country 95% range {f2(PP['lo'])}–{f2(PP['hi'])}.
* **Posterior predictive:** the common-effect model M0 misfitted for {int((m0.pB_chi2 < 0.05).sum())} of {len(m0)} factors (Bayesian p < 0.05); the primary model M2 reproduced every discrepancy (p_B {f2(pb[0])}–{f2(pb[-1])}) except the largest estimate for both types of violence (Togo; excluding it, {ci(TG.OR_without_togo, TG.lo, TG.hi)}).
* **Model comparison:** M1 (no regions) was marginally better than M2 in {n_m1} of {2 * len(m2)} comparisons (Δelpd ≤ {f1(mx_m1)}, below the threshold of 4 for a meaningful difference); M2 was kept because regional comparison is a study question.
* **Computation:** R̂ ≤ {MC.rhat_max.max():.3f}; E-BFMI ≥ {f2(MC.ebfmi_min.min())}. Pooled estimates were reproduced independently with **brms/Stan** (`methods_walkthrough/75_disclosure_walkthrough_brms.Rmd`).

<p align="center"><img src="docs/figures/figS_ppc.png" width="700" alt="Posterior predictive checks"></p>

{SEC57}## 6. Repository structure and how to reproduce

| Folder | Scripts | Purpose |
|---|---|---|
| `build/` | `41_build_disclosure_women.py` (run with and without `--heldout`), `41c_add_hh_head.py`, `20_build_vacs_disclosure.py` | raw DHS/VACS files → analysis files |
| `review/` | `41d_correction4.py` | coding audit of help sources and perpetrator (run after `build/`) |
| `analysis/` | `50_disclosure_predictors.R` (env `P33_SCOPE=youth AGE_CONT=1`), `52_disclosure_trends.R`, `59_A8_cascade_ci.R`, `69_southern_africa_pooled.R`, `57_A8_victimisation_trend.R` | stage 1 models, cascade, trends |
| `pooling/` | `pool_numpyro.py`, `58_A8_pool_numpyro.py` | stage 2 Bayesian pooling (NumPyro) |
| `harmonised/` | `73_p37_country_models.R`, `74_p37_pool.py` | DHS–VACS pooling |
| `review/` | `78_review_country_models.R`, `79_review_pool.py`, `80_population_weights.R`, `81_bayes_workflow.py` | sensitivity analyses and Bayesian workflow |
| `analysis/` | `83_trend_survey_estimates.R`, `84_trend_model.py`, `85_trend_metafor.R` | trend curves, regional and overall pooling, formal tests |
| `figures/` | `61b`, `61c`, `61d`, `61e` | figures |
| `manuscript/` | `71_build_latex_manuscript.py`, `manuscript_appendix.py`, `72_verify_manuscript_numbers.py` | manuscript, appendix, independent number check |
| `methods_walkthrough/` | `76_step_by_step_guide_codes_weights.Rmd`, `75_disclosure_walkthrough_brms.Rmd` | teaching versions: survey codes and weights; the full analysis in tidyverse + brms |
| `onestage/` | `90_prep.R`, `91_m1_onestage.R`, `92_m2_mrpw.R`, `93_m3_ordinal.R`, `94_design_based.R`, `95_compare.R`, `96_seq_data.R`, `98b_stan_mb.R`, `99_export_readme_tables.R` and the `.stan` programs | one-stage, MRP/MRPW and cascade-step models (Plans 49–49b) |
| `review/` | `88b_country_pages_violence_reporting.R` | one page per country: survey-level violence and reporting rates by year, coloured by DHS questionnaire phase (4–6 vs 7–9) |
| `methods_walkthrough/` | `methods_core.qmd`, `step_models.qmd` | worked notes: the core two-stage analysis in Stan, and the step models |

Scripts are run from the project folder, with all scripts placed in its `analysis/` folder (the repository groups them by step), the DHS files in `data/raw/dhs_ir/` and two environment variables: `RR` (project folder) and `FIRTH` (path to `firth_helper.R`), e.g. `export RR=$PWD FIRTH=$PWD/analysis/firth_helper.R P33_SCOPE=youth AGE_CONT=1`. VACS files are read from `~/Documents/OMS VACS Climate Violence`.

## 7. Pre-registration

Every analysis plan, amendment and result was written and hashed (SHA-256) before the analysis it describes was run.
The documents will be released with the paper; the time stamps and hashes below allow them to be checked then.

| Time stamp | SHA-256 (first 16) | Stage |
|---|---|---|
""" + "\n".join(f"| {h[0][:16]} | `{h[1][:16]}` | {h[2].replace('|', '/').replace('_', ' ')} |" for h in hashes + hashes49 if len(h) == 3) + f"""

## 8. Software

R 4.5 (survey, fixest, data.table, lme4, car, brms, cmdstanr, tidyverse) · Python 3 (pandas, NumPyro, JAX, ArviZ, PyMuPDF).
Bayesian sampling: No-U-Turn sampler, 4 chains × (2000 warm-up + 2000 draws), seed 20261023, target acceptance 0.995.

---
*Contact: Samuel Tekle, University of Oxford. Please cite the paper once published.*
"""
(REPO / "README.md").write_text(md); print("README written:", len(md.split()), "words")
