# Help-seeking after violence among adolescents and young people in sub-Saharan Africa

Code for a multi-country analysis of disclosure and help-seeking after physical and sexual violence among young people aged 13–24 years,
using **71 Demographic and Health Surveys (DHS) from 33 countries** and **eight Violence Against Children and Youth Surveys (VACS)**.

> **Status:** manuscript in preparation (Oxford Martin Programme on Climate and Child Health / Accelerate Hub, University of Oxford).
> Results below are from the current pre-registered analysis, including **Correction 5** (November 2026: country models with separation refitted with Firth's penalised likelihood; seven DHS surveys without GPS data added; zero-event surveys in the trend inputs given a continuity correction), and may change before publication. The survey data are **not** included (see [Data](#2-data)).
>
> **New (November 2026, Plans 49–49b):** a one-stage model fitted to all 50,080 women at once reproduces the two-stage odds ratios (16 of 18 within 0.10 on the log scale); MRP and weighted MRP (MRPW) reproduce the design-based percentages to within 0.3 percentage points; and modelling the cascade as **steps** (told → sought help → formal help) shows that some factors act only at one step, e.g. urban residence matters only for reaching formal services (OR 1.47), and a non-partner perpetrator raises formal help (OR 2.13) but not telling. See [§4.5](#45-one-stage-and-cascade-step-models-plans-4949b) and [§5.7](#57-one-stage-and-cascade-step-models-plans-4949b).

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
| Respondents | 55,081 women aged 15–24 years who reported physical or sexual violence | 48,910 girls and boys aged 13–24 years (16,238 reported violence) |
| Coverage | 71 surveys, 33 countries, 2004–2025, West, Central, East and Southern Africa | 8 countries, one round each, 2013–2023, East and Southern Africa |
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
    D[["Analysis sample<br/>55,081 young women, 71 surveys"]]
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

$$\hat p=\frac{\sum_i w_i y_i}{\sum_i w_i},\qquad \mathrm{logit}(\hat p)\pm 1.96\frac{\widehat{\mathrm{SE}}(\hat p)}{\hat p(1-\hat p)}$$

Stage 1, country model for woman *i* in survey round *s(i)*, fitted by weighted pseudo-likelihood with cluster-robust standard errors:

$$\mathrm{logit}\Pr(Y_i=1\mid\mathbf x_i)=\alpha_{s(i)}+\mathbf x_i^{\top}\boldsymbol\beta_c,\qquad
\widehat{\mathbf V}(\hat{\boldsymbol\beta}_c)=\tfrac{G}{G-1}\mathbf A^{-1}\Big(\sum_g\mathbf u_g\mathbf u_g^{\top}\Big)\mathbf A^{-1}$$

Stage 2, countries within UN regions (non-centred):

$$\hat\beta_{ck}\sim\mathcal N(\theta_{ck},s_{ck}^2),\quad \theta_{ck}=\mu_{r(c)k}+\tau_k z_c,\quad \mu_{rk}=\mu_k+\omega_k u_r,\quad z_c,u_r\sim\mathcal N(0,1)$$

Approximate weight of country *c* in region *r* in the pooled estimate:

$$\lambda_c=\frac{W_r}{\sum_{r'}W_{r'}}\cdot\frac{w_c}{\sum_{c'\in r}w_{c'}},\qquad w_c=\frac{1}{s_c^2+\tau^2},\qquad W_r=\Big(\frac{1}{\sum_{c\in r}w_c}+\omega^2\Big)^{-1}$$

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

$$\theta_{jk}=\mu_k+\delta_k x_j+\omega_k u_{r(j)}+\tau_k z_j,\qquad x_j=-\tfrac12\ (\text{DHS}),\ +\tfrac12\ (\text{VACS})$$

Code: [`harmonised/73_p37_country_models.R`](harmonised/73_p37_country_models.R) and [`harmonised/74_p37_pool.py`](harmonised/74_p37_pool.py). exp(μ) is the pooled OR (programmes weighted equally), exp(μ ∓ δ/2) the DHS and VACS ORs, and exp(δ) their ratio; the surveys *agree* if the 95% CrI of exp(δ) includes 1 and both estimates share a sign with probability > 0.9.

### 4.5 One-stage and cascade-step models (Plans 49–49b)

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

## 5. Results

### 5.1 The disclosure cascade (DHS, young women 15–24 years)

| Step | All countries (sample-weighted) | Population-weighted | West | Central | East | Southern |
|---|---|---|---|---|---|---|
| Told anyone | 46.2% (45.5–46.9) | 44.1% | 42.3% | 44.7% | 49.0% | 56.4% |
| Sought any help | 33.0% (32.5–33.6) | 29.9% | 30.7% | 32.6% | 34.9% | 29.6% |
| Sought formal help | 2.6% (2.4–2.8) | 2.3% | 1.2% | 2.2% | 3.6% | 5.0% |

Help came mostly from family (80%), friends or neighbours (19%) and the partner's family (20%);
4.9% went to the police and 1.7% to a health worker (percentages of those who sought help).
Reporting to the police or legal services, a proxy for SDG indicator 16.3.1 (post-hoc), was 1.9% (1.3–2.6) among young women with violence in the past 12 months (population-weighted), with no clear trend (OR per decade 1.13 (0.62–1.83); Pr(decline) 0.30).
The 33 countries with data are home to 91.8% of sub-Saharan women aged 15–24 years (UN World Population Prospects 2024).
In VACS, after sexual violence, 50.4% of girls and 33.9% of boys told someone, and 10.8% and 5.7% sought help.

<p align="center"><img src="docs/figures/fig_cascade_forest.png" width="760" alt="Disclosure cascade by country"></p>

### 5.2 Factors associated with seeking any help

Odds ratios (95% credible intervals) from the two-stage model; the last column is the 95% prediction interval for a new country.

| Factor | West | Central | East | Southern (exploratory) | All regions | Prediction interval |
|---|---|---|---|---|---|---|
| Injury from partner violence (vs none)ᵃ | 2.21 (1.87–2.80) | 2.04 (1.58–2.46) | 2.10 (1.84–2.41) | 2.45 (1.12–5.34) | **2.10 (1.57–2.70)** | 1.07–3.93 |
| Severe physical violence ᵃ | 1.64 (1.29–2.03) | 1.64 (1.29–2.11) | 1.60 (1.33–1.87) | 1.55 (0.67–3.59) | **1.62 (1.19–2.09)** | 0.77–3.22 |
| Physical and sexual violence (vs physical only) | 2.17 (1.83–2.60) | 1.98 (1.61–2.43) | 1.70 (1.50–1.97) | 1.42 (0.54–3.71) | **1.91 (1.32–2.72)** | 0.86–3.98 |
| Formerly in union (vs currently in union) | 1.61 (1.16–2.08) | 1.68 (1.22–2.29) | 1.74 (1.37–2.16) | 1.80 (0.25–12.98) | **1.66 (1.13–2.28)** | 0.61–4.08 |
| Partner drinks alcohol ᵃ | 1.25 (1.06–1.51) | 1.27 (1.07–1.57) | 1.13 (1.00–1.26) | 1.78 (0.78–4.04) | **1.21 (0.91–1.64)** | 0.66–2.24 |
| Currently working | 1.20 (1.10–1.33) | 1.20 (1.07–1.39) | 1.16 (1.07–1.26) | 1.11 (0.55–2.23) | **1.19 (0.99–1.44)** | 0.80–1.74 |
| Secondary or higher education (vs none) | 1.13 (0.91–1.42) | 1.14 (0.87–1.59) | 1.10 (0.87–1.37) | 2.81 (0.33–24.15) | **1.12 (0.82–1.55)** | 0.45–2.72 |
| Household wealth (per quintile) | 0.99 (0.95–1.05) | 0.98 (0.91–1.04) | 0.98 (0.94–1.02) | 1.06 (0.83–1.35) | **0.99 (0.86–1.11)** | 0.78–1.26 |
| Urban residence (vs rural) | 1.04 (0.89–1.21) | 1.28 (1.03–1.64) | 1.04 (0.92–1.18) | 0.67 (0.33–1.33) | **1.11 (0.78–1.61)** | 0.53–2.42 |

ᵃ Among women with partner violence. Southern Africa: one pooled model of Lesotho, Namibia and South Africa (95% CI), not part of "all regions".
Injury, severe violence and both types of violence **replicated in two independent random halves of countries**; wealth, education and urban residence were null
in crude, fully adjusted and reduced socio-demographic models.

<p align="center"><img src="docs/figures/fig2_forest_injury_severe.png" width="760" alt="Injury and severe violence by country"></p>

### 5.3 Robustness of the four main factors

| Analysis | Injury | Severe violence | Both types | Formerly in union |
|---|---|---|---|---|
| Primary (two-stage, Bayesian) | 2.10 (1.57–2.70) | 1.62 (1.19–2.09) | 1.91 (1.32–2.72) | 1.66 (1.13–2.28) |
| Risk difference, percentage points | +15.7 (5.2 to 24.6) | +10.1 (0.3 to 21.1) | +14.2 (1.6 to 28.6) | +11.3 (-2.9 to 25.9) |
| Prevalence ratio | 1.46 (1.20–1.74) | 1.28 (1.08–1.53) | 1.47 (1.10–1.92) | 1.34 (1.01–1.64) |
| Violence only in past 12 months | 2.18 (1.52–3.14) | 1.57 (1.11–2.10) | 1.85 (1.36–2.50) | 1.68 (1.04–2.45) |
| Crude | 2.90 (2.13–3.64) | 2.51 (1.73–3.30) | 1.99 (1.33–2.82) | 1.77 (1.22–2.37) |
| One-stage, survey-weighted | 2.05 (1.87–2.24) | 1.64 (1.50–1.79) | 1.85 (1.72–1.99) | 1.71 (1.52–1.92) |
| One-stage mixed model | 2.09 (1.93–2.26) | 1.64 (1.43–1.87) | 1.78 (1.65–1.92) | 1.77 (1.58–1.98) |

### 5.4 Pooling DHS and VACS (young women and girls 15–24 years)

| Outcome · factor | DHS | VACS | Ratio VACS/DHS | Pooled | Surveys |
|---|---|---|---|---|---|
| Sought help · both types of violence | 1.97 (1.48–2.49) | 2.32 (1.64–3.13) | 1.18 (0.90–1.54) | 2.14 (1.61–2.71) | agree |
| Told anyone · both types of violence | 1.95 (1.42–2.44) | 3.70 (2.66–4.92) | 1.90 (1.53–2.38) | 2.68 (1.98–3.38) | differ |
| Told anyone · female household head | 1.17 (0.98–1.38) | 1.14 (0.94–1.44) | 0.98 (0.82–1.20) | 1.16 (0.98–1.39) | agree |
| Sought help · female household head | 1.11 (0.95–1.31) | 1.06 (0.81–1.38) | 0.95 (0.73–1.23) | 1.09 (0.91–1.30) | uncertain |

### 5.5 Seeking help has fallen, mainly in the past decade

Survey-level estimates for all 71 surveys, pooled with a Bayesian hierarchical meta-regression (country intercepts and slopes nested in regional and overall means, survey-level residual), with a frequentist random-effects meta-regression as a formal test:

$$y_{cs}\sim\mathcal N(a_c+b_c t_{cs},\ se_{cs}^2+\sigma_e^2),\quad b_c=B_{r(c)}+\sigma_b z_c,\quad B_r=B+\omega_b u_r$$

| Outcome | All countries: OR per decade (95% CrI) | Pr(decline) | Change 2005–2025 | Meta-regression | West | Central | East |
|---|---|---|---|---|---|---|---|
| Told anyone | 0.77 (0.57–1.01) | 0.97 | -12.8 pp (-27.0 to 0.7) | 0.79 (0.67–0.92), p=0.00 | 0.78 (0.61–1.00) | 0.74 (0.51–0.97) | 0.80 (0.66–0.99) |
| Sought any help | 0.72 (0.55–0.91) | 0.99 | -14.4 pp (-26.0 to -4.2) | 0.73 (0.65–0.82), p<0.001 | 0.71 (0.58–0.86) | 0.72 (0.57–0.92) | 0.74 (0.63–0.88) |
| Sought formal help | 1.27 (0.76–1.94) | 0.15 | 1.0 pp (-1.4 to 4.2) | 1.33 (1.04–1.71), p=0.02 | 1.17 (0.65–1.76) | 1.29 (0.76–2.09) | 1.43 (1.03–2.00) |

Code: [`analysis/83_trend_survey_estimates.R`](analysis/83_trend_survey_estimates.R), [`pooling/84_trend_model.py`](pooling/84_trend_model.py), [`analysis/85_trend_metafor.R`](analysis/85_trend_metafor.R), figure [`figures/61e_fig_trends.R`](figures/61e_fig_trends.R).

Within countries, the trend adjusted for the women's characteristics was similar but less certain (0.73 (0.54–1.01); 0.68 (0.51–0.99) in DHS phase 6 or later). The fall was not linear (post-hoc): in countries with repeated surveys the odds changed little before 2016 and fell from 2013 onwards, possibly with DHS questionnaire phases 7 and 8. Formal help, the registered primary outcome, did not fall.
Southern Africa has no repeated surveys, so its trend is not estimated.

**Headline curves (post-hoc, after Strain et al. 2026).** The table above describes a typical country. Averaging the countries' own fitted trajectories with population weights (women aged 15–24 in each country and year, UN WPP 2024) describes young women in the countries studied: seeking any help fell from 40.1% in 2005 to 26.0% in 2025 (-14.1 percentage points, 95% CrI -20.1 to -8.3), telling anyone fell by 12.2 points, and formal help rose by 1.2 points (Pr(decline) 0.05). Code: [`pooling/84f_trend_popweighted.py`](pooling/84f_trend_popweighted.py), figure [`figures/61l_fig_trends_popweighted.R`](figures/61l_fig_trends_popweighted.R).

<p align="center"><img src="docs/figures/fig_trends_popweighted.png" width="760" alt="Population-weighted trends in disclosure and help-seeking 2004-2025"></p>

### 5.6 Model checking

* **Prior predictive:** OR for a new country 95% range 0.09–10.38.
* **Posterior predictive:** the common-effect model M0 misfitted for 7 of 13 factors (Bayesian p < 0.05); the primary model M2 reproduced every discrepancy (p_B 0.07–0.96) except the largest estimate for both types of violence (Togo; excluding it, 1.86 (1.33–2.55)).
* **Model comparison:** M1 (no regions) was marginally better than M2 in 4 of 26 comparisons (Δelpd ≤ 1.1, below the threshold of 4 for a meaningful difference); M2 was kept because regional comparison is a study question.
* **Computation:** R̂ ≤ 1.004; E-BFMI ≥ 0.55. Pooled estimates were reproduced independently with **brms/Stan** (`methods_walkthrough/75_disclosure_walkthrough_brms.Rmd`).

<p align="center"><img src="docs/figures/figS_ppc.png" width="700" alt="Posterior predictive checks"></p>

### 5.7 One-stage and cascade-step models (Plans 49–49b)

**One-stage reproduces two-stage.** 16 of 18 pooled log odds ratios from the one-stage model M1a are within 0.10 of the two-stage estimates (27 countries, 50,080 women; seeking any help) M1a sampling: R̂ ≤ 1.007, 30 divergent transitions. Adding the survey weight as a covariate (M1c) moved no log odds ratio by more than 0.01: the weights carry little information beyond the design terms. MRP and MRPW percentages for all countries were within 0.3 percentage points of the design-based estimates for telling, seeking any help and formal help.

| Factor (sought any help) | Two-stage OR (95% CrI) | One-stage M1a OR (95% CrI) | Δ log OR |
|---|---|---|---|
| Physical and sexual violence (vs physical only) | 1.91 (1.32–2.72) | 1.91 (1.27–2.73) | -0.00 |
| Formerly in union | 1.66 (1.13–2.28) | 1.81 (1.26–2.38) | +0.09 |
| Currently working | 1.19 (0.99–1.44) | 1.16 (1.02–1.34) | -0.02 |
| Partner and non-partner perpetrators | 1.13 (0.85–1.49) | 1.27 (0.91–1.80) | +0.12 |
| Never in union | 0.89 (0.69–1.14) | 0.99 (0.78–1.24) | +0.10 |
| Secondary or higher education | 1.12 (0.82–1.55) | 1.14 (0.92–1.40) | +0.02 |
| Urban residence | 1.11 (0.78–1.61) | 1.07 (0.88–1.36) | -0.04 |
| Household wealth (per quintile) | 0.99 (0.86–1.11) | 0.98 (0.90–1.12) | -0.00 |

**Which ordinal form fits (PSIS-LOO; higher is better, difference from the best model).**

| Model | ELPD difference | SE |
|---|---|---|
| Sequential, step-specific effects | 0.0 | 0.0 |
| Adjacent category (partial credit), step-specific effects | -9.8 | 5.1 |
| Adjacent category (partial credit), common effects | -212.6 | 21.8 |
| Sequential, common effects | -234.7 | 23.3 |
| Cumulative (proportional odds), common effects | -748.6 | 38.8 |

A single odds ratio per factor across the cascade is rejected (common-effect models lose by 213–749). Sequential and adjacent-category models tie once effects are step-specific (-9.8, SE 5.1); the sequential form is used because it matches the process. A cumulative model with survey-specific thresholds is indistinguishable from partial credit (Δ -0.3, SE 6.4; Plan 49b).

**Where each factor acts (multilevel step model MB; odds ratio for taking each step, 95% CrI).**

| Factor | Step 1: told anyone | Step 2: sought help, given told | Step 3: formal help, given sought |
|---|---|---|---|
| Physical and sexual violence (vs physical only) | 1.80 (1.63–2.00) | 1.46 (1.32–1.62) | 1.99 (1.58–2.57) |
| Formerly in union (vs currently) | 1.93 (1.66–2.23) | 1.32 (1.10–1.61) | 1.81 (1.40–2.38) |
| Non-partner perpetrator only (vs partner) | 1.13 (0.96–1.31) | 0.86 (0.75–0.99) | 2.13 (1.68–2.72) |
| Partner and non-partner perpetrators | 1.35 (1.25–1.45) | 0.97 (0.83–1.14) | 1.42 (1.14–1.76) |
| Urban residence (vs rural) | 1.06 (1.00–1.14) | 0.98 (0.89–1.07) | 1.47 (1.17–1.84) |
| Currently working | 1.10 (1.03–1.16) | 1.15 (1.07–1.25) | 0.94 (0.80–1.10) |
| Interview fully private | 1.00 (0.90–1.10) | 1.26 (1.09–1.47) | 0.79 (0.57–1.09) |
| Justifies wife-beating | 1.00 (0.92–1.08) | 1.04 (0.95–1.13) | 0.78 (0.65–0.92) |
| Secondary or higher education (vs none) | 1.17 (1.07–1.28) | 1.06 (0.91–1.23) | 1.31 (0.99–1.78) |
| Household wealth (per quintile) | 1.01 (0.99–1.03) | 0.97 (0.94–1.01) | 1.00 (0.93–1.07) |

Both types of violence and being formerly in union raise every step. Urban residence matters only at the formal step, and a non-partner perpetrator raises formal help but slightly lowers seeking help once told. Computation: R̂ ≤ 1.012, bulk ESS ≥ 270, 0 divergent transitions.

## 6. Repository structure and how to reproduce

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
| 2026-10-21 09:16 | `e61fb4ccae48d1f0` | PREREGISTRATION 33 disclosure predictors regional.md (before models) |
| 2026-10-21 09:19 | `21396b850eb5a97b` | PREREGISTRATION 33 implementation notes (before models) |
| 2026-10-21 09:24 | `b65243f43a62fe87` | PREREGISTRATION 33 correction (dm na bug) + post-hoc sensitivity declared |
| 2026-10-21 09:25 | `a83f23bf8204cab5` | PREREGISTRATION 33 results appended |
| 2026-10-21 15:48 | `9cdbce5f684a10af` | PREREGISTRATION 33 amendment A5 (trends across rounds; before models) |
| 2026-10-21 15:50 | `cd7533cbe6146e9a` | PREREGISTRATION 33 correction 2 (told/d128, SN 2019 n=1; before re-run) |
| 2026-10-21 15:52 | `ae990f9291f05c35` | PREREGISTRATION 33 correction 2 addendum (informative-d128 rule; before re-run) |
| 2026-10-21 15:52 | `35b86621f446c3b1` | PREREGISTRATION 33 correction 2 addendum final (<1% rule, 8 surveys; before re-run) |
| 2026-10-21 15:55 | `d37e11680cc81507` | PREREGISTRATION 33 corrected results + A5 results appended |
| 2026-10-21 16:27 | `df8d3d7c7b818da1` | PREREGISTRATION 33 amendment A6 youth 15-24 (before youth models) |
| 2026-10-21 16:29 | `cbad73b6c197f26f` | PREREGISTRATION 33 A6 youth results appended |
| 2026-10-23 10:00 | `11a1467310270dcf` | PREREGISTRATION 33 amendment A8 co-author review analyses (before runs) |
| 2026-10-23 10:04 | `33736bc52b3eedc7` | PREREGISTRATION 33 A8.4 sampler note |
| 2026-10-23 10:05 | `8d1f23ae753cd03f` | PREREGISTRATION 33 A8.6 infeasible note |
| 2026-10-23 10:18 | `888e8144cf0c409a` | PREREGISTRATION 33 A8.2-A8.5 results |
| 2026-10-26 08:01 | `af780c28e293fe32` | PREREGISTRATION 33 exploratory Southern Africa pooled model (before run) |
| 2026-10-27 16:06 | `189f5c269dfd62e3` | PREREGISTRATION 33 Correction 3 (VACS Kenya formula bug; results appended) |
| 2026-10-27 16:18 | `f56681a4bc6ec011` | PREREGISTRATION 37 harmonised DHS-VACS pool (before models) |
| 2026-10-27 16:20 | `d3dab35595ddd37c` | PREREGISTRATION 37 results appended |
| 2026-10-28 12:55 | `83bd01d22f5cd3fc` | PREREGISTRATION 38 Correction 4 + review sensitivity analyses (before running) |
| 2026-10-28 13:09 | `9ac28837ea371182` | PREREGISTRATION 38 addendum B12 Bayesian workflow (before running) |
| 2026-10-28 13:17 | `52126dc581581da7` | PREREGISTRATION 38 results and deviations appended |
| 2026-10-28 14:24 | `ffa566bc53be708b` | PREREGISTRATION 39 trend curves, regional and overall pooling (before models) |
| 2026-10-28 14:26 | `9ce7a5b3c1370f85` | PREREGISTRATION 39 deviation 1 survey-level residual (before refit) |
| 2026-10-28 14:27 | `64baf885a5f63a0d` | PREREGISTRATION 39 results appended |
| 2026-10-28 14:40 | `a6c8eaad1a87027c` | PREREGISTRATION 39 addendum B Bayesian workflow for trends (before running) |
| 2026-10-28 14:43 | `67a936ac05ff7149` | PREREGISTRATION 39 addendum B results appended |
| 2026-10-30 08:01 | `9c82d22cab8f4f4d` | PREREGISTRATION 42 disclosure by perpetrator and type (before analysis) |
| 2026-10-30 08:04 | `4298437b4a6e87a0` | PREREGISTRATION 42 results appended |
| 2026-11-01 22:20 | `a88e44cf25f1f7e3` | CORRECTION 5 Correction 5 plan (before re-run) |
| 2026-11-01 22:22 | `cb5fcee94b54843c` | CORRECTION 5 Correction 5 deviation 1: Firth solver (before pooling) |
| 2026-11-01 22:27 | `e1a13462a02ed32d` | CORRECTION 5 Correction 5 deviation 2: Firth stopping rule (before pooling) |
| 2026-11-01 22:29 | `7d0abd6b912c9050` | CORRECTION 5 Correction 5 deviation 3: seven added surveys (before models) |
| 2026-11-04 13:36 | `4d53aae446359893` | CORRECTION 5 Correction 5 deviation 4: zero-event surveys in trend inputs (before re-run) |
| 2026-11-04 13:43 | `49322780ea5e1083` | CORRECTION 5 Correction 5 note: published formal trend unaffected by deviation 4 |
| 2026-11-04 14:12 | `9f92e7d41fd71423` | CORRECTION 5 post-hoc: covariate-standardised trend curves (before running) |
| 2026-11-05 07:46 | `c61b12b6e8a82389` | CORRECTION 5 post-hoc: trends by age group (before running) |
| 2026-11-05 12:42 | `ca455b483f92a1c6` | CORRECTION 5 post-hoc: spline trend sensitivity (before running) |
| 2026-11-06 08:40 | `5c3a95eb8735d907` | CORRECTION 5 post-hoc 4: reporting changes and SDG 16.3.1 proxy (before running) |
| 2026-11-06 10:05 | `835b898c206c7e28` | CORRECTION 5 post-hoc 5: population-weighted trend curves as headline (before final run) |
| 2026-11-16 10:35 | `6bb58287f8e57536` | Plan 49: one-stage hierarchical, MRPW, ordinal/partial credit models (before running) |
| 2026-11-17 13:15 | `1bfda45c04c26f1b` | Plan 49 results written |
| 2026-11-18 11:47 | `b3533b963b710030` | Plan 49 deviations log (iteration refit, R-hat results) |
| 2026-11-18 11:47 | `c2a997560ce00c1a` | Plan 49a: multilevel sequential step model in ulam + convergence refits (before running) |
| 2026-11-18 14:21 | `99eae88580741d02` | Plan 49 deviations log: Plan 49a computation notes |
| 2026-11-21 11:40 | `f1e36d679b0d2a1d` | Plan 49b: weighted pseudo-likelihood M1w + cumulative with survey thresholds, hashed 2026-11-21 11:40 before fitting |

## 8. Software

R 4.5 (survey, fixest, data.table, lme4, car, brms, cmdstanr, tidyverse) · Python 3 (pandas, NumPyro, JAX, ArviZ, PyMuPDF).
Bayesian sampling: No-U-Turn sampler, 4 chains × (2000 warm-up + 2000 draws), seed 20261023, target acceptance 0.995.

---
*Contact: Samuel Tekle, University of Oxford. Please cite the paper once published.*
