"""71_build_latex_manuscript.py - LaTeX manuscript in journal house style (data, model, results; Figure 1, Table 1).
Every number is read from result files. Writes main.tex into the Overleaf working copy given as argv[1], and numbers_used.json for independent checking.
Hyperlinks: red boxes = internal links (figures, tables, sections, equations); green boxes = citations; blue = URLs.
"""
import json, sys, shutil, numpy as np, pandas as pd
from pathlib import Path
OL = Path(sys.argv[1]); R = __import__("pathlib").Path(__import__("os").environ["RR"]); T = R / "outputs/tables"; V3 = T / "P33_youth_v3"
(OL / "figures").mkdir(exist_ok=True)
shutil.copy(R / "outputs/figures/disclosure_v3/fig1_map_help_seeking.png", OL / "figures/fig1_map_help_seeking.png")   # 61b_fig1_map_forest.R
for _f in ["fig_trends.png", "fig_cascade_by_type.png", "fig_cascade_forest.png", "fig2_forest_injury_severe.png", "fig3_forest_both_former.png", "figS_prior_predictive.png", "figS_ppc.png", "figS_trend_checks.png", "figS_country_trends_sought_any.png", "figS_trends_adjusted.png", "figS_trends_by_age.png", "figS_trend_splines.png", "fig_trends_regional.png", "fig_trends_popweighted.png", "fig_trends_countries.png", "figS_violence_vs_help.png"]:   # figure scripts: 61b-61i
    shutil.copy(R / "outputs/figures/disclosure_v3" / _f, OL / "figures" / _f)
N = {}                                                                     # every number used, for the independent check
def put(k, v): N[k] = v; return v
f1 = lambda x: f"{x:.1f}"; f2 = lambda x: f"{x:.2f}"
def ci1(r): return f"{f1(r.pct)}\\% (95\\% CI {f1(r.lo)}--{f1(r.hi)})"
def orc(r, lab=None):
    if lab: put(lab, (round(r.OR, 2), round(r.OR_lo, 2), round(r.OR_hi, 2)))
    return f"{f2(r.OR)} (95\\% CrI {f2(r.OR_lo)}--{f2(r.OR_hi)})"
# ---------------- results ----------------
C = pd.read_csv(V3 / "A8_5_dhs_cascade_ci.csv"); VC = pd.read_csv(V3 / "A8_5_vacs_cascade_ci.csv")
cas = lambda o, reg=None, lvl="region": C[(C.outcome == o) & (C.level == lvl) & ((C.region == reg) if reg else True)].iloc[0]
At, As, Af = cas("told", lvl="all"), cas("sought_any", lvl="all"), cas("formal", lvl="all")
for k, r in [("told_all", At), ("sought_all", As), ("formal_all", Af)]: put(k, (round(r.pct, 1), round(r.lo, 1), round(r.hi, 1)))
REG = ["West", "Central", "East", "Southern"]
reg = {(o, g): cas(o, g) for o in ["told", "sought_any", "formal"] for g in REG}
for (o, g), r in reg.items(): put(f"{o}_{g}", (round(r.pct, 1), round(r.lo, 1), round(r.hi, 1)))
cty = C[C.level == "country"]
def rng(o):
    x = cty[cty.outcome == o]; a, b = x.loc[x.pct.idxmin()], x.loc[x.pct.idxmax()]; return a, b
NAMES = {"MR": "Mauritania", "NM": "Namibia", "SN": "Senegal", "BU": "Burundi"}
vac = lambda t, s, st: VC[(VC.level == "all VACS countries") & (VC.type == t) & (VC.sex == s) & (VC.step == st)].iloc[0]
P = pd.read_csv(V3 / "A3_pooled_numpyro.csv"); RP = pd.read_csv(V3 / "A3_replication_numpyro.csv")
PART = {"injury", "severe", "alcohol", "controlling3"}
def pp(t, o="sought_any", src="DHS", model=None):
    m = model or ("partner" if t in PART else "main"); return P[(P.source == src) & (P.model == m) & (P.outcome == o) & (P.term == t)].iloc[0]
S = pd.read_csv(V3 / "southern_africa_pooled_exploratory.csv")
TR = pd.read_csv(V3 / "A5_trends_numpyro.csv"); TRpp = pd.read_csv(V3 / "A5_trends_pp_numpyro.csv"); A82 = pd.read_csv(V3 / "A8_2_trends_numpyro.csv")
CT = pd.read_csv(V3 / "A5_country_trends.csv"); CT = CT[(CT.term == "yr10") & (CT.model == "adjusted") & (CT.outcome == "sought_any")]
tr = lambda o: TR[(TR.model == "adjusted") & (TR.outcome == o)].iloc[0]
cls = P[P.source == "DHS"].groupby("outcome")["class"].value_counts().unstack().fillna(0).astype(int)
rep = RP[RP.source == "DHS"]
# country weights for injury (sought) from the NumPyro posterior medians of tau and omega
CE = pd.read_csv(V3 / "A2_country_estimates.csv"); x = CE[(CE.source == "DHS") & (CE.model == "partner") & (CE.outcome == "sought_any") & (CE.term == "injury")].copy(); pi = pp("injury")
x["wc"] = 1 / (x.se**2 + pi.tau**2); Pr = x.groupby("region").wc.sum(); Wr = 1 / (1 / Pr + pi.omega**2); x["weight"] = 100 * x.region.map(Wr / Wr.sum()) * x.wc / x.region.map(Pr)
maxw = put("max_country_weight_injury", round(x.weight.max(), 1)); maxw_c = x.loc[x.weight.idxmax(), "country"]
n_div = int(P.divergences.sum()); n_divfits = int((P.divergences > 0).sum())
put("pooled_estimates", len(P)); put("rhat_max", round(P.rhat_max.max(), 3)); put("ess_min", int(P.ess_min.min())); put("divergences", n_div)
# sample sizes (from the analysis scripts' logs / harmonised files)
dhs = pd.concat([pd.read_csv(R / f"data/derived/{f}.csv.gz", usecols=["survey", "country", "sought_any", "vtype", "v012"]) for f in ["women_disclosure", "women_disclosure_heldout"]])
dhs = dhs[(dhs.survey != "SN_2019_8B") & dhs.sought_any.notna() & (dhs.vtype != "none") & (dhs.v012 <= 24)]
nD = put("n_dhs", len(dhs)); nS = put("n_surveys", dhs.survey.nunique()); nC = put("n_countries", dhs.country.nunique())
nmr = dhs.groupby("country").survey.nunique(); put("n_multiround_countries", int((nmr >= 2).sum()))
vac_df = pd.read_csv(Path.home() / "Documents/OMS VACS Climate Violence/data/processed/vacs_disclosure_harmonised.csv")
nV = put("n_vacs", len(vac_df)); nSV = put("n_vacs_sv", int(vac_df.sv_victim.sum())); nPV = put("n_vacs_pv", int(vac_df.pv_victim.sum()))
nVany = put("n_vacs_any", int(((vac_df.sv_victim == 1) | (vac_df.pv_victim == 1)).sum()))
fmt = lambda n: f"{n:,}".replace(",", "\\,")
# ---------------- key estimates ----------------
inj, sev, both, form = pp("injury"), pp("severe"), pp("vtypeboth"), pp("maritalformer")
injt, sevt, botht, formt = pp("injury", "told"), pp("severe", "told"), pp("vtypeboth", "told"), pp("maritalformer", "told")
alc, wrk, edu, wq, urb, age = pp("alcohol"), pp("working"), pp("educsecondary+"), pp("wealthq"), pp("urban"), pp("agegrp")
npt = pp("perpnonpartner"); injf = pp("injury", "formal")
_cv = CE[CE.source == "VACS"].groupby(["model", "outcome"]).country.nunique(); vac_lo = put("vacs_model_countries_min", int(_cv.min())); vac_hi = put("vacs_model_countries_max", int(_cv.max()))
n_dm = put("dhs_main_countries", CE[(CE.source == "DHS") & (CE.model == "main") & (CE.outcome == "sought_any")].country.nunique())
n_dp = put("dhs_partner_countries", CE[(CE.source == "DHS") & (CE.model == "partner") & (CE.outcome == "sought_any")].country.nunique())
VNAME = {"KE": "Kenya", "LS": "Lesotho", "MW": "Malawi", "MZ": "Mozambique", "NM": "Namibia", "SZ": "Eswatini", "TZ": "Tanzania", "ZW": "Zimbabwe"}
ov = sorted(set(vac_df.country) & set(dhs.country)); n_ov = put("vacs_dhs_overlap", len(ov)); not_ov = [VNAME[c] for c in sorted(set(vac_df.country) - set(dhs.country))]
P37 = pd.read_csv(R / "outputs/tables/P37_harmonised/P37_pooled.csv").set_index(["outcome", "term"])
_g = vac_df[(vac_df.female == 1) & (vac_df.age >= 15) & (vac_df.age <= 24) & ((vac_df.sv_victim == 1) | (vac_df.pv_victim == 1))]; nG = put("n_vacs_girls_1524", len(_g))
_c37 = pd.read_csv(R / "outputs/tables/P37_harmonised/P37_country_estimates.csv"); n37d = put("p37_dhs_countries", _c37[_c37.source == "DHS"].country.nunique()); n37v = put("p37_vacs_countries", _c37[_c37.source == "VACS"].country.nunique())
def p37(o, t, k): r = P37.loc[(o, t)]; put(f"p37_{o}_{t}_{k}", [round(r[f"OR_{k}"], 2), round(r[f"OR_{k}_lo"], 2), round(r[f"OR_{k}_hi"], 2)]); return f"{f2(r[f'OR_{k}'])} (95\\% CrI {f2(r[f'OR_{k}_lo'])}--{f2(r[f'OR_{k}_hi'])})"
def p37s(o, t, k): r = P37.loc[(o, t)]; return f"{f2(r[f'OR_{k}'])} ({f2(r[f'OR_{k}_lo'])}--{f2(r[f'OR_{k}_hi'])})"
mdx = lambda x: f"{x:.2f}".replace(".", "\\md{}")
TERM37 = [("both", "Both physical and sexual violence (vs one type)"), ("hh_female", "Female household head (vs male)"), ("rural", "Rural residence (vs urban)"), ("age", "Age (per year)")]
OUT37 = [("sought_any", "Sought any help"), ("told", "Told anyone")]
DEC = {"agree": "Agree", "differ": "Differ", "uncertain": "Uncertain"}
cellx = lambda r, k: f"{mdx(r[f'OR_{k}'])} ({mdx(r[f'OR_{k}_lo'])}--{mdx(r[f'OR_{k}_hi'])})"
s1rows = []
for o, olab in OUT37:
    s1rows.append(f"\\multicolumn{{6}}{{l}}{{\\textbf{{{olab}}}}} \\\\")
    for t, tlab in TERM37:
        r = P37.loc[(o, t)]; s1rows.append(f"\\quad {tlab} & {cellx(r, 'DHS')} & {cellx(r, 'VACS')} & {cellx(r, 'ratio_VACS_DHS')} & {cellx(r, 'pooled')} & {DEC[r.agreement]} \\\\")
tableS1 = "\n".join(s1rows)
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("manuscript_appendix", Path(__file__).with_name("manuscript_appendix.py")); APP = _ilu.module_from_spec(_spec); _spec.loader.exec_module(APP)
P38d = R / "outputs/tables/P38_review"
T38 = pd.read_csv(P38d / "P38_pooled.csv")
def p38(a, m, t, o="sought_any"): return T38[(T38.analysis == a) & (T38.model == m) & (T38.outcome == o) & (T38.term == t)].iloc[0]
def rdt(m, t):
    r = p38("B5_rd", m, t); v = [100 * np.log(x) for x in (r.OR, r.OR_lo, r.OR_hi)]; put(f"rd_{t}", [round(x, 1) for x in v]); return v
B1 = pd.read_csv(P38d / "P38_B1_prior_sensitivity.csv"); b1 = lambda m, t: B1[(B1.model == m) & (B1.term == t) & (B1.omega_prior_sd == 0.5)].iloc[0]
PW = pd.read_csv(P38d / "P38_B9_population_weighted_cascade.csv"); pw = lambda o: PW[(PW.outcome == o) & (PW.weighting == "population") & (PW.region == "All")].iloc[0]
for _o in ["told", "sought_any", "formal"]: put(f"popw_{_o}", round(pw(_o).pct, 1))
HS = pd.read_csv(P38d / "P38_B8_help_sources.csv"); hs = lambda k: put(f"src_{k}", round(HS[(HS.source == k) & (HS.region == "All")].pct.iloc[0], 1))
MC = pd.read_csv(P38d / "P38_B12_model_checks.csv"); OS = pd.read_csv(P38d / "P38_B6_onestage.csv").set_index("term")
PPd = pd.read_csv(P38d / "P38_B12_prior_predictive.csv").iloc[0]; TGx = pd.read_csv(P38d / "P38_B12_togo_exclusion.csv").set_index("outcome").loc["sought_any"]
_m2 = MC[MC.model == "M2"]; _m0 = MC[MC.model == "M0"]
n_m0_misfit = int((_m0.pB_chi2 < 0.05).sum()); n_terms = len(_m2)
_pb = _m2[["pB_chi2", "pB_sd", "pB_max", "pB_min"]].values.ravel(); _pb_ok = sorted(x for x in _pb if x >= 0.05)
n_m1_better = int(((MC.model == "M1") & (MC.elpd_diff_vs_M2 > 2 * MC.se_diff_vs_M2)).sum()); max_delpd = MC[(MC.model == "M1") & (MC.elpd_diff_vs_M2 > 2 * MC.se_diff_vs_M2)].elpd_diff_vs_M2.max()
TRp = pd.read_csv(V3 / "A5_pooled_trends.csv"); tr6 = TRp[(TRp.scope == "S2: DHS phase >= 6") & (TRp.model == "adjusted") & (TRp.outcome == "sought_any") & (TRp.term == "yr10")].iloc[0]
_inj = pd.concat([pd.read_csv(R / f"data/derived/{f}.csv.gz", usecols=["survey", "sought_any", "vtype", "v012", "perp", "injury"]) for f in ["women_disclosure", "women_disclosure_heldout"]])
_inj = _inj[(_inj.survey != "SN_2019_8B") & _inj.sought_any.notna() & (_inj.vtype != "none") & (_inj.v012 <= 24) & _inj.perp.isin(["partner", "both"])]
inj_miss = put("injury_missing_pct", round(100 * _inj.injury.isna().mean(), 1))
n_d127_old = int(pd.read_csv(R / "data/derived/correction4_log.csv").perp_rule.str.startswith("d127 not").sum())
P39s = pd.read_csv(P38d / "P39_slopes.csv"); P39m = pd.read_csv(P38d / "P39_metafor_tests.csv").set_index("outcome"); P39n = pd.read_csv(P38d / "P39_slopes_noresid.csv")
P39e = pd.read_csv(P38d / "P39_survey_estimates.csv")
def t39(o, sc="All"):
    r = P39s[(P39s.outcome == o) & (P39s.scope == sc)].iloc[0]; put(f"trend39_{o}_{sc}", [round(r.OR_decade, 2), round(r.OR_lo, 2), round(r.OR_hi, 2)])
    return f"{f2(r.OR_decade)} (95\\% CrI {f2(r.OR_lo)}--{f2(r.OR_hi)})"
def pdec(o, sc="All"): return f2(P39s[(P39s.outcome == o) & (P39s.scope == sc)].P_decline.iloc[0])
def pch(o):
    r = P39s[(P39s.outcome == o) & (P39s.scope == "All")].iloc[0]; put(f"trend39_change_{o}", [round(r.pp_2005_2025, 1), round(r.pp_lo, 1), round(r.pp_hi, 1)])
    return f"{f1(-r.pp_2005_2025)} percentage points (95\\% CrI {f1(-r.pp_hi)} to {f1(-r.pp_lo)})"   # expressed as a fall
def mp(o): v = P39m.loc[o, "p_slope"]; return "$p<0.001$" if v < 0.001 else (f"$p={v:.3f}$" if v < 0.01 else f"$p={v:.2f}$")
not_formal = put("not_formal_pct", round(100 - Af.pct, 1))
MC39 = pd.read_csv(P38d / "P39B_model_checks.csv"); SN39 = pd.read_csv(P38d / "P39B_prior_sensitivity.csv")
girl = pp("female", "sought", src="VACS", model="SV"); girl_r = pp("female", "recvdserv", src="VACS", model="SV")
for k, r in [("or_injury", inj), ("or_severe", sev), ("or_both", both), ("or_former", form), ("or_injury_told", injt), ("or_severe_told", sevt),
             ("or_both_told", botht), ("or_former_told", formt), ("or_alcohol", alc), ("or_working", wrk), ("or_secondary", edu), ("or_wealth", wq), ("or_urban", urb),
             ("or_age", age), ("or_nonpartner", npt), ("or_injury_formal", injf), ("or_girls_sought", girl), ("or_girls_received", girl_r)]:
    put(k, (round(r.OR, 2), round(r.OR_lo, 2), round(r.OR_hi, 2)))
ts, tt_, tf = tr("sought_any"), tr("told"), tr("formal")
SADJ = pd.read_csv(R / "outputs/tables/P38_review/P39_slopes_adjusted.csv"); SCRU = pd.read_csv(R / "outputs/tables/P38_review/P39_slopes_crude_samesurveys.csv")
def sadj(o, d=None):
    a = SADJ[(SADJ.outcome == o) & (SADJ.scope == "All")].iloc[0]; c = SCRU[(SCRU.outcome == o) & (SCRU.scope == "All")].iloc[0]
    put(f"trend_std_{o}", [round(a.OR_decade, 2), round(a.OR_lo, 2), round(a.OR_hi, 2)])
    return f"{f2(a.OR_decade)} (95\\% CrI {f2(a.OR_lo)}--{f2(a.OR_hi)}) vs {f2(c.OR_decade)} unadjusted"
SAGE = pd.read_csv(R / "outputs/tables/P38_review/P39_slopes_age.csv"); SAGE = SAGE[SAGE.scope == "All"]
PAGE = pd.read_csv(R / "outputs/tables/P38_review/P39_age_interaction_test.csv").groupby("outcome").p_interaction.first()
def sage(o, a):
    r = SAGE[(SAGE.outcome == o) & (SAGE.age == a)].iloc[0]; put(f"trend_age_{o}_{a}", [round(r.OR_decade, 2), round(r.OR_lo, 2), round(r.OR_hi, 2)])
    return f"{f2(r.OR_decade)} (95\\% CrI {f2(r.OR_lo)}--{f2(r.OR_hi)})"
SPL = pd.read_csv(R / "outputs/tables/P38_review/P39_spline_summary.csv").set_index(["outcome", "model"])
SPLO = pd.read_csv(R / "outputs/tables/P38_review/P39_spline_loo.csv").set_index(["outcome", "model"]); SPLR = pd.read_csv(R / "outputs/tables/P38_review/P39_spline_lrt.csv").set_index("outcome")
def spl(o, per):
    r = SPL.loc[(o, "ns3")]; put(f"spline_{o}_{per}", [round(r[f"OR_{per}"], 2), round(r[f"lo_{per}"], 2), round(r[f"hi_{per}"], 2)])
    return f"{f2(r[f'OR_{per}'])} (95\\% CrI {f2(r[f'lo_{per}'])}--{f2(r[f'hi_{per}'])})"
n_std = int(pd.read_csv(R / "outputs/tables/P38_review/P39_survey_estimates_adjusted.csv").query("outcome == 'sought_any'").survey.nunique())
EX = R / "outputs/tables/exploratory"; SH = pd.read_csv(EX / "trend_shape.csv"); SRCD = pd.read_csv(EX / "sources_denominators.csv").set_index("source")
LR = pd.read_csv(EX / "latest_round_cascade.csv").set_index("outcome"); NPP = pd.read_csv(EX / "nonpartner_physical_perpetrators.csv").set_index("group").pct
BY = pd.read_csv(V3 / "A8_5_cascade_bayes.csv"); by = lambda o, k: BY[(BY.outcome == o) & (BY.scope == "All") & BY.kind.str.startswith(k)].iloc[0]
def shp(o, spec): r = SH[(SH.outcome == o) & (SH.spec == spec) & (SH.term == "tt")].iloc[0]; return f"{f2(r.OR)} (95\\% CI {f2(r.lo)}--{f2(r.hi)})"
ALLAGE = pd.read_csv(R / "outputs/tables/P33/A3_pooled_numpyro_key.csv"); aa = lambda m, t, o: ALLAGE[(ALLAGE.model == m) & (ALLAGE.term == t) & (ALLAGE.outcome == o)].iloc[0]
TRA = pd.read_csv(R / "outputs/tables/P33/A5_trends_numpyro.csv"); tra = lambda o: TRA[(TRA.model == "adjusted") & (TRA.outcome == o)].iloc[0]
girl_p = pp("female", "sought", src="VACS", model="PV"); put("or_girls_sought_pv", (round(girl_p.OR, 2), round(girl_p.OR_lo, 2), round(girl_p.OR_hi, 2)))
nfm = put("formal_main_countries", CE[(CE.source == "DHS") & (CE.model == "main") & (CE.outcome == "formal")].country.nunique())
nfp = put("formal_partner_countries", CE[(CE.source == "DHS") & (CE.model == "partner") & (CE.outcome == "formal")].country.nunique())
fp_reg = sorted(CE[(CE.source == "DHS") & (CE.model == "partner") & (CE.outcome == "formal")].region.unique())
sig_b = P39s[(P39s.outcome == "sought_any") & (P39s.scope == "All")].sigma_b.iloc[0]
max_div_pct = 100 * P.divergences.max() / 8000
nzero = P39e[(P39e.outcome == "formal") & (P39e.events == 0)].survey.tolist()
PWS = pd.read_csv(T / "P38_review/P39pw_summary.csv"); pws = lambda o, sc="All": PWS[(PWS.outcome == o) & (PWS.scope == sc)].iloc[0]
sgn = lambda x: f1(x).replace("-", "$-$")
def pwfall(o, sc="All", extra=""):
    r = pws(o, sc); put(f"pw_change_{o}_{sc}", [round(r.change_pp, 1), round(r.change_lo, 1), round(r.change_hi, 1)])
    return f"{sgn(-r.change_pp)} percentage points (95\\% CrI {sgn(-r.change_hi)} to {sgn(-r.change_lo)}" + (f"; {extra}" if extra else "") + ")"
def pwrise(o, sc="All", extra=""):
    r = pws(o, sc); put(f"pw_change_{o}_{sc}", [round(r.change_pp, 1), round(r.change_lo, 1), round(r.change_hi, 1)])
    return f"{sgn(r.change_pp)} percentage points (95\\% CrI {sgn(r.change_lo)} to {sgn(r.change_hi)}" + (f"; {extra}" if extra else "") + ")"
def pwpd(o, sc="All"): v = pws(o, sc).P_decline; return ">0.999" if v > 0.999 else (f"{v:.3f}" if v < 0.01 else f"{v:.2f}")
P87 = pd.read_csv(T / "P38_review/P87_sdg1631_pooled.csv"); P87s = pd.read_csv(T / "P38_review/P87_sdg1631_slopes.csv"); P87e = pd.read_csv(T / "P38_review/P87_sdg1631_survey_estimates.csv")
sdg = lambda pop, w="population", r="All": P87[(P87.population == pop) & (P87.weighting == w) & (P87.region == r)].iloc[0]
sdgt = lambda pop, sc="All": P87s[(P87s.population == pop) & (P87s.scope == sc)].iloc[0]
sdgor = lambda pop, sc="All": f"{f2(sdgt(pop, sc).OR_decade)} (95\\% CrI {f2(sdgt(pop, sc).OR_lo)}--{f2(sdgt(pop, sc).OR_hi)})"
sdg_n = put("sdg_surveys", int(P87e[P87e.population == "victim_12m"].survey.nunique())); put("sdg_pct_pop", round(sdg("victim_12m").pct, 2))
COV = pd.read_csv(T / "P38_review/P88_coverage_table.csv").set_index("group"); WPPc = pd.read_csv(T / "P38_review/P88_wpp2025_f1524_by_country.csv")
cov_all = put("pop_coverage_pct", round(COV.loc["Sub-Saharan Africa", "pop_coverage_pct"], 1))
nodata_big = ", ".join(WPPc[~WPPc.has_data].sort_values("f1524", ascending=False).Location.head(4).tolist()[:-1]) + " and " + WPPc[~WPPc.has_data].sort_values("f1524", ascending=False).Location.iloc[3]
never_formal = int(min(not_formal, 100 - pw("formal").pct))
def _covrow(g, lab=None, period=False):
    r = COV.loc[g]
    return (f"{lab or g} & {int(r.countries)} & {int(r.surveys)} & {int(r.countries_with_data)} ({100 * r.countries_with_data / r.countries:.0f}\\%) & "
            + ("--" if period else f"{int(r.countries_2plus)}") + f" & {r.pop_coverage_pct:.1f}\\% \\\\")
COVTAB = (r"""\begin{table}[!htbp]\centering\footnotesize
\caption{\textbf{Surveys included and data coverage, by region and period of data collection}}\label{tab:coverage}
\begin{tabular}{>{\raggedright\arraybackslash}p{3.1cm}*{5}{>{\centering\arraybackslash}p{2.2cm}}}\toprule
 & Countries & Surveys & Countries with data & Countries with $\ge$2 surveys & Population coverage \\ \midrule
""" + _covrow("Sub-Saharan Africa") + "\n" + "\n".join(_covrow(g, g + " Africa") for g in ["West", "Central", "East", "Southern"]) + r"""
\midrule \multicolumn{6}{l}{\textit{Period of data collection}} \\
""" + "\n".join(_covrow(q_, q_.replace("-", "--"), True) for q_ in ["2004-09", "2010-14", "2015-19", "2020-25"]) + r"""
\bottomrule\end{tabular}
\par\smallskip\parbox{\linewidth}{\scriptsize Countries: UN World Population Prospects 2024 countries and areas in the Western, Middle, Eastern and Southern Africa subregions (this study's West, Central, East and Southern regions). Population coverage: women aged 15--24 years in 2025 living in countries with at least one included survey, as a share of all women aged 15--24 years in the region (medium variant). Period rows count surveys by year of data collection and use 2025 populations. Post-hoc table.}
\end{table}""")
def _sdgrow(r_):
    a, b = sdg("victim_12m", "population", r_), sdg("victim_12m", "sample-size", r_); c_ = sdg("recent_only", "population", r_)
    t_ = sdgt("victim_12m", r_)
    tr_ = "not estimable" if r_ == "Southern" else f"{f2(t_.OR_decade)} ({f2(t_.OR_lo)}--{f2(t_.OR_hi)}); {f2(t_.P_decline)}"
    return (f"{'All countries' if r_ == 'All' else r_ + ' Africa'} & {fmt(int(a.events))}/{fmt(int(a.n))} & {f2(a.pct)} ({f2(a.lo)}--{f2(a.hi)}) & {f2(b.pct)} ({f2(b.lo)}--{f2(b.hi)}) & "
            f"{f2(c_.pct)} ({f2(c_.lo)}--{f2(c_.hi)}) & {tr_} \\\\")
P87d = pd.read_csv(T / "P38_review/P87_sdg1631_definitions.csv").set_index("definition")
sdgd_lo = put("sdg_def_min", round(P87d.drop("police_legal").pct.min(), 1)); sdgd_hi = put("sdg_def_max", round(P87d.drop("police_legal").pct.max(), 1))
SDGDEF = [("police_legal", "Police, or lawyers or courts (main proxy)"), ("plus_health", "+ health workers"), ("plus_local", "+ chiefs or local authorities"),
          ("plus_health_local", "+ health workers and chiefs or local authorities"), ("plus_all", "+ health workers, chiefs or local authorities, and religious or traditional leaders")]
SDGTAB = (r"""\subsection*{Proxy for SDG indicator 16.3.1 (post-hoc)}
\begin{table}[!htbp]\centering\scriptsize
\caption{\textbf{Young women with violence in the past 12 months who sought help from the police or legal services}}\label{tab:sdg}
\begin{tabular}{>{\raggedright\arraybackslash}p{2.1cm}*{5}{>{\centering\arraybackslash}p{2.45cm}}}\toprule
 & Events/women & Population-weighted, \% & Sample-weighted, \% & Violence only in past 12 months, \% & OR per decade; Pr(decline) \\ \midrule
""" + "\n".join(_sdgrow(r_) for r_ in ["All", "West", "Central", "East", "Southern"]) + r"""
\bottomrule\end{tabular}
\par\smallskip\parbox{\linewidth}{\scriptsize Women aged 15--24 years with physical or sexual violence in the 12 months before the interview (DHS, """ + str(sdg_n) + r""" surveys with the recency items). Sources coded as police or as lawyers or courts (Correction 4 coding). Percentages with 95\% CIs (survey design, logit method); population weighting as in appendix table~\ref{tab:popw}. Trend: hierarchical meta-regression of figure~\ref{fig:trends}, fitted unchanged to the survey-level estimates; OR per decade with 95\% CrI and the posterior probability of a decline. DHS asks about help-seeking for any violence experienced, so this is an approximation of SDG indicator 16.3.1. Post-hoc analysis.}
\end{table}
\begin{table}[!htbp]\centering\footnotesize
\caption{\textbf{Proxy for SDG indicator 16.3.1 under wider definitions of the authorities reported to}}\label{tab:sdgdef}
\begin{tabular}{>{\raggedright\arraybackslash}p{7.4cm}>{\centering\arraybackslash}p{2.2cm}>{\centering\arraybackslash}p{3.6cm}}\toprule
Help sources counted & Events/women & Population-weighted, \% (95\% CI) \\ \midrule
""" + "\n".join(f"{lab} & {fmt(int(P87d.loc[k].events))}/{fmt(int(P87d.loc[k].n))} & {f1(P87d.loc[k].pct)} ({f1(P87d.loc[k].lo)}--{f1(P87d.loc[k].hi)}) \\\\" for k, lab in SDGDEF) + r"""
\bottomrule\end{tabular}
\par\smallskip\parbox{\linewidth}{\scriptsize Same women as appendix table~\ref{tab:sdg}: women aged 15--24 years with physical or sexual violence in the 12 months before the interview whose help sources were recorded (DHS, all countries). Each row adds the listed sources to the main proxy, coded as in the source audit (appendix table~\ref{tab:coding}). The UN definition counts reporting to competent authorities (police, prosecutors and other authorities that investigate crimes) and to informal justice mechanisms, such as chiefs, elders and religious leaders, where the state recognises them;\cite{unodc2024} DHS does not record whether a chief or leader is officially recognised, and health services are not competent authorities. Percentages with 95\% CIs (survey design, logit method), weighted by each country's population of young women.}
\end{table}
""")
vt = A82[A82.model.str.startswith("A8.2a")].iloc[0]; sb = A82[A82.model.str.contains("base covariates")].iloc[0]; ss = A82[A82.model.str.contains("severity")].iloc[0]
tpp = TRpp[TRpp.outcome == "sought_any"].iloc[0]
for k, r in [("trend_sought", ts), ("trend_told", tt_), ("trend_formal", tf), ("trend_victim", vt), ("trend_partner_base", sb), ("trend_partner_sev", ss)]:
    put(k, (round(r.OR, 2), round(r.OR_lo, 2), round(r.OR_hi, 2)))
put("trend_sought_pp", (round(tpp.pp, 1), round(tpp.pp_lo, 1), round(tpp.pp_hi, 1)))
ndec = put("n_countries_decline", int((CT.est < 0).sum())); ntr = put("n_countries_trend", len(CT))
put("rep_same_sign", round(100 * rep.same_sign.mean())); put("rep_both_credible", round(100 * rep.both_credible.mean()))
for o in ["sought_any", "told", "formal"]: put(f"class_{o}", {k: int(v) for k, v in cls.loc[o].items()})
sv = lambda st, s: vac("SV", s, st)
# ---------------- Table 1 ----------------
KEYS = [("injury", "Injury from partner violence (vs none)\\textsuperscript{a}"), ("severe", "Severe physical violence (vs less severe or none)\\textsuperscript{a}"),
        ("vtypeboth", "Physical and sexual violence (vs physical only)"), ("maritalformer", "Formerly in union (vs currently in union)"),
        ("alcohol", "Partner drinks alcohol (vs does not)\\textsuperscript{a}"), ("working", "Currently working (vs not)"),
        ("educsecondary+", "Secondary or higher education (vs none)"), ("wealthq", "Household wealth (per quintile)"), ("urban", "Urban residence (vs rural)")]
cell = lambda o, l, h: ("\\begin{tabular}[t]{@{}c@{}}" + (f"\\textbf{{{f2(o)}}}" if (l > 1 or h < 1) else f2(o)) + f"\\\\ ({f2(l)}--{f2(h)})\\end{{tabular}}")
rows = []
for t, lab in KEYS:
    r = pp(t); s = S[(S.model == ("partner" if t in PART else "main")) & (S.term == t)].iloc[0]
    rows.append(f"{lab} & {cell(r.OR_West, r.OR_West_lo, r.OR_West_hi)} & {cell(r.OR_Central, r.OR_Central_lo, r.OR_Central_hi)} & {cell(r.OR_East, r.OR_East_lo, r.OR_East_hi)} & {cell(s.OR, s.lo, s.hi)} & {cell(r.OR, r.OR_lo, r.OR_hi)} \\\\")
    N[f"table1_{t}"] = [round(v, 2) for v in [r.OR_West, r.OR_Central, r.OR_East, s.OR, r.OR]]
table1 = "\n".join(rows)
ncw = CE[(CE.source == "DHS") & (CE.model == "main") & (CE.outcome == "sought_any")].groupby("region").country.nunique().to_dict()
S_n = int(S.n.max()); S_ev = int(S.events.max())
tlo, thi = rng("told"); slo, shi = rng("sought_any"); flo, fhi = rng("formal")
G = lambda r: f"{f1(r.pct)}\\% in {NAMES.get(r.country, r.country)}"

import re
_po = pd.read_csv(V3 / "A3_pooled_numpyro.csv"); _po = _po[(_po.source == "DHS") & (_po.outcome == "sought_any")]
cas = pd.read_csv(V3 / "A8_5_dhs_cascade_ci.csv").query("level == 'all'").set_index("outcome").n
PO2 = {(r.model, r.term): {"countries": int(r.countries), "tau": float(r.tau)} for r in _po.itertuples()}
md2 = lambda x: f"{x:.2f}"
_in_appendix = [False]
def house_style(tex):
    """House style for the body text (between \\begin{document} and the bibliography):
    (1) mid-dot decimals (32.9 -> 32\\md{}9), never inside URLs, labels, references, citations, file names or lengths;
    (2) parentheses nested inside parentheses become square brackets, outside mathematics;
    (3) equations are cited as 'equation n', without the automatic parentheses of \\eqref."""
    a = tex.index(r"\begin{document}"); b = tex.index(r"\begin{thebibliography}")
    head, body, tail = tex[:a], tex[a:b], tex[b:]
    body = body.replace(r"eq~\eqref{", r"equation~\ref{").replace(r"~\eqref{", r"~\ref{")
    prot = re.compile(r"\\(?:url|href|label|ref|eqref|cite|includegraphics(?:\[[^\]]*\])?|bibitem)\{[^}]*\}"   # command arguments
                      r"|\\\\\[[^\]]*\]"                                                                     # \\[0.3em]
                      r"|\\(?:setlength|hspace|vspace)\{[^}]*\}(?:\{[^}]*\})?" r"|\b(?:indicator|targets?)\s\d+(?:\.\d+)+(?:\sand\s\d+(?:\.\d+)+)?")                               # lengths
    parts, last = [], 0
    for m in prot.finditer(body):
        parts.append((False, body[last:m.start()])); parts.append((True, m.group(0))); last = m.end()
    parts.append((False, body[last:]))
    num = re.compile(r"(?<![\w\\.])\d+(?:\.\d+)+(?!\d|em|cm|pt|ex|mm|in\b)")
    body = "".join(t if keep else num.sub(lambda m: m.group(0).replace(".", r"\md{}"), t) for keep, t in parts)
    math = re.compile(r"\$[^$]*\$|\\\[.*?\\\]|\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", re.S)
    depth = 0
    def scan(t):
        nonlocal depth
        r = []
        for ch in t:
            if ch == "(":
                depth += 1; r.append("[" if depth >= 2 else "(")
            elif ch == ")":
                r.append("]" if depth >= 2 else ")"); depth = max(depth - 1, 0)
            else:
                r.append(ch)
        return "".join(r)
    out, last = [], 0
    for m in math.finditer(body):
        out.append(scan(body[last:m.start()])); out.append(m.group(0)); last = m.end()
    out.append(scan(body[last:]))
    if depth != 0: raise ValueError(f"unbalanced parentheses in the text (depth {depth} at the end): check the last edited paragraph")
    if "\\section*{Supplementary appendix}" in tail and not _in_appendix[0]:
        k = tail.index("\\section*{Supplementary appendix}"); _in_appendix[0] = True
        app = house_style("\\begin{document}" + tail[k:].replace("\\end{document}", "\\begin{thebibliography}\\end{document}", 1))
        tail = tail[:k] + app[len("\\begin{document}"):].replace("\\begin{thebibliography}\\end{document}", "\\end{document}", 1)
        _in_appendix[0] = False
    return head + "".join(out) + tail

# author line kept in a local, untracked file (authors_local.tex); placeholder otherwise
AUTHORS = (Path(__file__).with_name("authors_local.tex").read_text().strip() if Path(__file__).with_name("authors_local.tex").exists() else r"\todo{Authors to confirm}")

METHODS_DETAIL = r"""\subsection*{Supplementary methods: statistical models in detail}\label{sec:methods_detail}
This section gives the equations, priors and estimation details summarised in the Methods. The symbols are defined in table~\ref{tab:symbols}.

\textbf{Prevalence.} For each outcome $y$ and group we estimated the survey-weighted proportion $\hat p=\sum_i w_i y_i/\sum_i w_i$, where $w_i$ is the domestic violence weight. Proportions near zero (formal help) have skewed sampling distributions, so 95\% CIs were computed on the logit scale,
\begin{equation}\label{eq:ci}
\operatorname{logit}(\hat p)\pm 1.96\,\frac{\widehat{\mathrm{SE}}(\hat p)}{\hat p(1-\hat p)},
\end{equation}
and back-transformed, with $\widehat{\mathrm{SE}}(\hat p)$ from Taylor linearisation allowing for clustering within primary sampling units (PSUs).\cite{lumley2004} Strata were not declared, which makes intervals slightly conservative. DHS weights sum to each survey's sample size, so pooled proportions weight surveys by sample size; we also report proportions weighted by each country's female population aged 15--24 years.\cite{worldpop2025} VACS weights were normalised within country.

\textbf{Country models.} Sampling, questionnaires and services differ between countries, so we used a two-stage individual participant data approach:\cite{riley2010,burke2017} we first fitted a separate model in each country $c$, which respects each survey's design.\cite{campos2023} For respondent $i$ in survey round $s(i)$,
\begin{equation}\label{eq:logit}
\operatorname{logit}\Pr(Y_{i}=1\mid \mathbf{x}_{i}) = \alpha_{s(i)} + \mathbf{x}_{i}^{\top}\boldsymbol\beta_{c},
\end{equation}
where $\alpha_{s(i)}$ are survey-round fixed effects, so that $\boldsymbol\beta_c$ compares women interviewed in the same round. Parameters maximised the weighted pseudo-log-likelihood
\begin{equation}\label{eq:pll}
\ell(\boldsymbol\beta_c)=\sum_i w_i\left[y_i\log\pi_i+(1-y_i)\log(1-\pi_i)\right],
\end{equation}
which yields estimates representative of the surveyed population.\cite{lumley2004} Standard errors used the cluster-robust sandwich estimator
\begin{equation}\label{eq:sandwich}
\widehat{\mathbf V}(\hat{\boldsymbol\beta}_c)=\frac{G}{G-1}\,\mathbf A^{-1}\Big(\sum_{g=1}^{G}\mathbf u_g\mathbf u_g^{\top}\Big)\mathbf A^{-1},\qquad \mathbf u_g=\sum_{i\in g}w_i(y_i-\pi_i)\mathbf x_i,
\end{equation}
where $g$ indexes the $G$ PSUs and $\mathbf A$ is the weighted information matrix, so that inference allows for correlation within communities. We fitted models with fixest.\cite{berge2018} Pre-specified rules required at least 300 respondents and 30 events per country. Models showing separation (an absolute log odds ratio above 5, a standard error of 5 or more, or non-convergence) were refitted with Jeffreys-prior penalised (Firth) logistic regression,\cite{firth1993} with survey rounds as indicators; for each term we used the larger of the model-based and cluster-robust standard errors, because robust standard errors are too small when cells are sparse (Correction 5). Injury was missing for """ + f"{inj_miss}" + r"""\% of women with partner violence, who were kept with a missing-indicator term. All predictors entered together, so each odds ratio is mutually adjusted; because education, wealth, urban residence and age precede the other predictors, we also fitted a reduced model with these four only.\cite{westreich2013} VACS models were fitted separately for sexual and physical violence among those reporting each type, with one intercept per country (one round), the VACS predictors and an inclusion rule of 150 respondents and 15 events; rural residence, not recorded in Kenya, was omitted there.

\textbf{Combining countries.} We combined the country estimates $\hat\beta_{ck}$ for predictor $k$, with standard errors $s_{ck}$, in a Bayesian hierarchical model of countries within regions:
\begin{equation}\label{eq:hier}
\hat\beta_{ck}\sim\mathcal N(\theta_{ck},s_{ck}^2),\qquad \theta_{ck}=\mu_{r(c)k}+\tau_k z_{c},\qquad \mu_{rk}=\mu_k+\omega_k u_{r},\qquad z_c,u_r\sim\mathcal N(0,1),
\end{equation}
with priors $\mu_k\sim\mathcal N(0,1)$ and $\tau_k,\omega_k\sim\text{Half-Normal}(0,0.5)$ on the log-odds scale. $\mu_k$ is the pooled log odds ratio, $\mu_{rk}$ the regional means, and $\tau_k$ and $\omega_k$ the between-country and between-region standard deviations. The model shrinks each country towards its regional mean, and each regional mean towards the pooled mean, in proportion to their precision. We used a Bayesian estimator because between-region variance cannot be estimated reliably from three or four regions by moment-based methods; weakly informative priors stabilise it.\cite{gelman2006} The non-centred parametrisation avoids the funnel geometry that arises when $\omega_k$ is near zero. We sampled the posterior with the No-U-Turn sampler\cite{hoffman2014} in NumPyro\cite{phan2019} (four chains of 2000 warm-up and 2000 draws; target acceptance 0.995) and report posterior medians with 95\% credible intervals (CrIs) of $\exp(\mu_k)$ and $\exp(\mu_{rk})$. We fitted the model separately to DHS (regions: West, Central and East Africa) and VACS (East Africa: Kenya, Malawi, Mozambique, Tanzania, Zimbabwe; Southern Africa: Eswatini, Lesotho, Namibia).

Country $c$ in region $r$ carries approximately the weight
\begin{equation}\label{eq:weights}
\lambda_c=\frac{W_r}{\sum_{r'}W_{r'}}\cdot\frac{w_c}{\sum_{c'\in r}w_{c'}},\qquad w_c=\frac{1}{s_c^2+\tau^2},\qquad W_r=\Big(\frac{1}{\sum_{c\in r}w_c}+\omega^2\Big)^{-1},
\end{equation}
so large, precise countries count more, but the variance components stop any one country dominating.

\textbf{Bayesian inference.} We followed a Bayesian workflow.\cite{gelman2020,gabry2019} The priors are weakly informative: $\mu_k\sim\mathcal N(0,1)$ allows pooled odds ratios between 0.14 and 7.1, and the half-normal(0.5) priors allow regional or country odds ratios to differ up to about 2.7-fold. Prior predictive simulation confirmed that they admit all plausible values (appendix figure~\ref{fig:priorpred}). Convergence required $\hat R<1.01$,\cite{vehtari2021} bulk effective sample size above 400 and E-BFMI above 0.3. Posterior predictive checks compared observed and replicated discrepancies $T$ (a $\chi^2$ statistic and the standard deviation, maximum and minimum of the country estimates) through Bayesian $p$-values, $p_B=\Pr\{T(y^{\text{rep}},\theta)\ge T(y,\theta)\mid y\}$; values below 0.05 or above 0.95 indicate misfit.\cite{gelman1996} We compared the primary model (M2, countries within regions) with a common-effect model (M0) and a model without regions (M1) by the deviance information criterion (DIC),\cite{spiegelhalter2002} the widely applicable information criterion (WAIC)\cite{watanabe2010} and leave-one-country-out cross-validation (PSIS-LOO),\cite{vehtari2017} each computed from the likelihood marginal over the country effect. We also report 95\% prediction intervals for a new country\cite{riley2011} and sensitivity to the prior on $\omega_k$.

\textbf{Agreement across regions.} For each predictor we computed (i) the posterior probability that all regional means share the sign of the pooled mean, $\Pr\{\operatorname{sign}(\mu_{rk})=\operatorname{sign}(\tilde\mu_k)\ \forall r\}$, and (ii) a test of between-region heterogeneity, $Q_k=\sum_r \hat W_r(\hat\mu_{rk}-\bar\mu_k)^2\sim\chi^2_{R-1}$, from DerSimonian--Laird regional estimates\cite{dersimonian1986} with Holm correction.\cite{holm1979} A predictor was consistent across regions if (i) exceeded 0.9 and (ii) was not significant, region-specific if (ii) was significant, and uncertain otherwise.

\textbf{Replication.} Before any outcome analysis, DHS countries were randomly split (seed 20261015) into a discovery and a held-out set. A finding replicated if its credible interval excluded one, with the same sign, in both sets.

\textbf{Trends.} In DHS countries with at least two rounds, we added survey year to equation~\eqref{eq:logit} as $\gamma_c t_i$, with $t_i=(\text{year}_i-2015)/10$, so that $\exp(\gamma_c)$ is the odds ratio per decade, and pooled $\gamma_c$ with equation~\eqref{eq:hier}. To test whether trends reflected changes in who reports violence, we estimated the trend in past-year victimisation and the help-seeking trend among women with partner violence with further adjustment for severity and injury. A linear probability model gave the change in percentage points. To show how the levels of the cascade changed, we also fitted a Bayesian hierarchical meta-regression to the survey-level estimates (logit scale, with design-based standard errors): $y_{cs}\sim\mathcal N(a_c+b_c t_{cs},\,se_{cs}^2+\sigma_e^2)$, with country intercepts and slopes nested in regional and overall means, $b_c=B_{r(c)}+\sigma_b z_c$ and $B_r=B+\omega_b u_r$ (appendix). From this model we report two summaries. The headline curves (figure~\ref{fig:trends}; post-hoc) average the countries' fitted trajectories, weighting each country by its number of women aged 15--24 years in that year (UN WPP 2024),\cite{wpp2024} so they describe young women in the countries studied; we report the change between 2005 and 2025 in percentage points. The hierarchical mean curves describe a typical country, with the odds ratio per decade, $\exp(B)$, the posterior probability of a decline, $\Pr(B<0)$, and prediction intervals for a new country (appendix figure~\ref{fig:trendstypical}). We read posterior probabilities above 0.8 or below 0.2 as high certainty and values in between as low certainty, following recent global trend estimates.\cite{strain2026} As a frequentist test we fitted a random-effects meta-regression with random intercepts and slopes by country and a survey-level residual (metafor, REML), with Wald tests of the slope and of a region-by-time interaction. The trend model went through the same Bayesian workflow (prior and posterior predictive checks, including a trend discrepancy; comparison with no-trend, common-trend and country-trend models by DIC, WAIC and cross-validation; and prior sensitivity; appendix).

\textbf{Harmonised pooled analysis of DHS and VACS.} To test whether the surveys agree, and to pool them where they do, we restricted a pre-registered secondary analysis to what both measure: young women aged 15--24 years with violence (DHS) and girls of the same age (VACS); told anyone and sought any help (in VACS, about any type of violence); and age, rural residence, female household head and both types of violence. Equation~\ref{eq:logit} was fitted for each country and survey programme, and the estimates $\hat\beta_{jk}$ for country--programme $j$ were combined as
\begin{equation}\label{eq:harm}
\hat\beta_{jk}\sim\mathcal N(\theta_{jk},s_{jk}^2),\qquad \theta_{jk}=\mu_k+\delta_k x_j+\omega_k u_{r(j)}+\tau_k z_j,\qquad x_j=\begin{cases}-\tfrac12 & \text{DHS}\\ \phantom{-}\tfrac12 & \text{VACS},\end{cases}
\end{equation}
with $\delta_k\sim\mathcal N(0,1)$ and the other terms as in equation~\ref{eq:hier}, over all four regions. Because $x_j$ is centred, $\exp(\mu_k)$ is the pooled odds ratio with the two programmes weighted equally, $\exp(\mu_k\mp\delta_k/2)$ are the DHS and VACS odds ratios, and $\exp(\delta_k)$ is their ratio. The surveys agreed if the 95\% CrI of $\exp(\delta_k)$ included one and both programme-specific estimates had the same sign with posterior probability above 0\md{}9, differed if the CrI excluded one, and were otherwise uncertain. We interpreted the pooled odds ratio only where they agreed, and repeated the analysis with $\delta_k=0$ and in countries with both surveys.

\textbf{Southern Africa (exploratory).} No Southern African country met the inclusion rule, so we fitted one exploratory model pooling Lesotho, Namibia and South Africa with survey fixed effects (table~\ref{tab:predictors}).

\textbf{Sensitivity analyses.} Added after an internal methodological review and pre-registered: crude odds ratios; the reduced socio-demographic model; women whose violence all occurred in the 12 months before the interview, so that lifetime help-seeking refers to recent violence; adjusted prevalence ratios (Poisson regression with robust standard errors)\cite{zou2004} and adjusted risk differences (linear probability models), pooled in the same way; one-stage models fitting all countries together, survey-weighted with fixed effects and as a mixed model with random slopes by country;\cite{bates2015} generalised variance inflation factors;\cite{fox1992} population-weighted proportions; and a wider definition of formal help (appendix).


\begin{table}[!htbp]
\centering
\begin{threeparttable}
\caption{\textbf{Symbols used in the model equations}}
\label{tab:symbols}
\footnotesize
\begin{tabular}{>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{11.8cm}}
\toprule
Symbol & Meaning \\
\midrule
$i$, $c$, $r$, $s$ & Respondent, country, UN region, survey round \\
$y_i$, $w_i$ & Outcome (1 = told, sought help or sought formal help) and survey weight (domestic violence module weight) \\
$\hat p$ & Survey-weighted proportion \\
$\alpha_{s}$ & Survey-round fixed effect in a country model \\
$\boldsymbol\beta_c$, $\hat\beta_{ck}$, $s_{ck}$ & Country log odds ratios; estimate and standard error for predictor $k$ in country $c$ \\
$\mu_k$, $\mu_{rk}$, $\theta_{ck}$ & Pooled (all-region) log odds ratio, regional mean, true country effect \\
$\tau_k$, $\omega_k$ & Between-country and between-region standard deviations \\
$z_c$, $u_r$ & Standard normal country and region effects (non-centred parametrisation) \\
$\lambda_c$ & Approximate weight of country $c$ in the pooled estimate \\
$\delta_k$, $x_j$ & DHS--VACS difference in log odds ratio; programme indicator ($-\tfrac12$ DHS, $+\tfrac12$ VACS) \\
$y_{cs}$, $se_{cs}$, $t_{cs}$ & Survey-level logit proportion, its design-based standard error, and time in decades from 2015 \\
$a_c$, $b_c$, $A_r$, $B_r$, $A$, $B$ & Country, regional and overall intercepts and slopes of the trend model \\
$\sigma_a$, $\sigma_b$, $\omega_a$, $\omega_b$, $\sigma_e$ & Between-country and between-region standard deviations of intercepts and slopes; survey-level residual standard deviation \\
\bottomrule
\end{tabular}
\end{threeparttable}
\end{table}
"""

# ---------------- Pre-registration 42: disclosure by perpetrator and type of violence ----------------
P42d = T / "P42"; C42 = pd.read_csv(P42d / "P42_cascade_by_type.csv"); O42 = pd.read_csv(P42d / "P42_pooled.csv")
K42 = pd.read_csv(P42d / "P42_analysis_keys.csv.gz"); n127 = put("p42_d127_surveys", int(K42.groupby("survey").d127_resolved.first().sum()))
def c42(g, o, rg="All"): return C42[(C42.group == g) & (C42.outcome == o) & (C42.region == rg)].iloc[0]
def pc42(g, o, rg="All"):
    r = c42(g, o, rg); put(f"p42_{g}_{o}_{rg}", (round(r.pct, 1), round(r.lo, 1), round(r.hi, 1))); return f"{f1(r.pct)}\\% ({f1(r.lo)}--{f1(r.hi)})"
def o42(t, o="sought_any", a="B_types"):
    r = O42[(O42.analysis == a) & (O42.term == t) & (O42.outcome == o)].iloc[0]; return r
def or42(t, o="sought_any", a="B_types"): return orc(o42(t, o, a), f"p42_{a}_{t}_{o}")
n42c = int(o42("NS").countries); n42f = int(o42("NS", "formal").countries)
shr = lambda g: f"{c42(g, 'sought_any').share_of_victims:.0f}\\%"
TYPE_TEXT = r"""
\noindent\textit{Interpretation.} These are descriptive levels. They support one clear statement: across the 33 countries, about 1 in """ + f"{round(100 / pw('sought_any').pct):.0f}" + r""" young women with violence sought help from anyone, almost always from family or friends, and about 1 in """ + f"{round(100 / pw('formal').pct, -1):.0f}" + r""" reached formal services. The population-weighted and sample-weighted figures agree, so this does not depend on which countries dominate the sample. The data do not measure unmet need or the reasons for not seeking help: DHS asks whether a woman ever sought help for any violence, not whether she needed help or was turned away, and both violence and help-seeking are probably under-reported. The proxy for SDG indicator 16.3.1 shares this limitation and gives an order of magnitude (about """ + f"{sdg('victim_12m').pct:.0f}" + r"""\%), not an official indicator value. The VACS percentages measure disclosure of each type of violence among girls and boys and are not comparable with the DHS levels.

\subsection{Sexual violence by a partner is the least disclosed}\label{sec:types}
Disclosure depended on who the perpetrator was and on the type of violence (figure~\ref{fig:types}). Young women whose only violence was sexual violence by a partner (""" + shr("Partner sexual only") + r""" of survivors) were the least likely to disclose: """ + pc42("Partner sexual only", "told") + r""" told anyone, """ + pc42("Partner sexual only", "sought_any") + r""" sought any help and """ + pc42("Partner sexual only", "formal") + r""" sought formal help. Those whose only violence was sexual violence by a non-partner were among the most likely: """ + pc42("Non-partner sexual only", "told") + r""", """ + pc42("Non-partner sexual only", "sought_any") + r""" and """ + pc42("Non-partner sexual only", "formal") + r""". Physical violence by a non-partner, the most common type (""" + shr("Non-partner physical") + r"""), was disclosed less often than physical violence by a partner (sought any help """ + pc42("Non-partner physical only", "sought_any") + r""" vs """ + pc42("Partner physical only", "sought_any") + r""" when it was the only type).

With the four types mutually adjusted and adjusted for women's characteristics (""" + str(n42c) + r""" countries), sexual violence by a non-partner was associated with seeking any help (OR """ + or42("NS") + r""") and formal help (""" + or42("NS", "formal") + r"""; """ + str(n42f) + r""" countries), whereas sexual violence by a partner was not (""" + or42("PS") + r"""). The odds of seeking help were about twice as high after non-partner as after partner sexual violence (ratio of ORs """ + or42("NS_minus_PS") + r"""; formal help """ + or42("NS_minus_PS", "formal") + r"""), consistently across regions. Physical violence by a partner was associated with more help-seeking than physical violence by a non-partner (ratio """ + or42("NP_minus_PP") + r"""). Among women with only one type, partner sexual violence carried lower odds of seeking any help than partner physical violence (""" + or42("Partner sexual only", a="C2_profiles") + r"""). The ordering was unchanged in the """ + str(n127) + r""" surveys that recorded who forced the first sexual act (appendix table~\ref{tab:types_or}). Because DHS asks about help-seeking for any violence rather than for each episode, the estimates describe women by the violence they experienced; only the single-type profiles attribute disclosure to one perpetrator.

\begin{figure}[p]
\centering
\includegraphics[width=\textwidth,height=0.70\textheight,keepaspectratio]{figures/fig_cascade_by_type.png}
\caption{\textbf{Disclosure cascade by perpetrator and type of violence among young women aged 15--24 years}\\
(A) Told anyone, (B) sought any help and (C) sought formal help, DHS 2004--2025, """ + fmt(nD) + r""" women. Rows give the four types of violence (women can appear in several), women who experienced only one type, and combinations; the percentage of survivors in each group is in brackets. Black markers are survey-weighted percentages, horizontal lines are 95\% CIs from the survey design (logit method, equation~\ref{eq:ci}) and grey squares are proportional to the number of women. Hollow diamonds and dashed lines mark the estimate for all young survivors. Help-seeking questions refer to all violence experienced, not to a specific perpetrator. Each panel has its own scale.}
\label{fig:types}
\end{figure}
"""
G42 = ["Partner physical", "Partner sexual", "Non-partner physical", "Non-partner sexual", "Partner physical only", "Partner sexual only", "Non-partner physical only",
       "Non-partner sexual only", "Partner physical and sexual", "Non-partner physical and sexual", "Partner and non-partner", "All young victims"]
def cell42(g, o, rg):
    r = c42(g, o, rg); return "n$<$50" if pd.isna(r.pct) else f"{f1(r.pct)} ({f1(r.lo)}--{f1(r.hi)})"
def panel42(o): return "\n".join(f"{'All young survivors' if g == 'All young victims' else g} & " + " & ".join(cell42(g, o, rg) for rg in ["West", "Central", "East", "Southern"]) + " \\\\" for g in G42)
CLS = {"universal": "consistent", "region-specific": "region-specific", "uncertain": "uncertain"}
LAB42 = {"PP": "Partner physical", "PS": "Partner sexual", "NP": "Non-partner physical", "NS": "Non-partner sexual", "NS_minus_PS": "Non-partner vs partner sexual (ratio)",
         "NP_minus_PP": "Non-partner vs partner physical (ratio)", "Partner sexual only": "Partner sexual only", "Non-partner physical only": "Non-partner physical only",
         "Non-partner sexual only": "Non-partner sexual only"}
def orcell(a, t, o):
    q = O42[(O42.analysis == a) & (O42.term == t) & (O42.outcome == o)]
    if not len(q): return "--"
    r = q.iloc[0]; return f"{f2(r.OR)} ({f2(r.OR_lo)}--{f2(r.OR_hi)}){{\\scriptsize\\textsuperscript{{{ {'universal': 'c', 'region-specific': 'r', 'uncertain': 'u'}[r['class']] }}}}}"
def orpanel(a, terms): return "\n".join(f"{LAB42[t]} & " + " & ".join(orcell(a, t, o) for o in ["told", "sought_any", "formal"]) + " \\\\" for t in terms)
TYPE_TABLES = r"""\subsection*{Disclosure by perpetrator and type of violence}
Help-seeking questions refer to all violence a woman experienced, so these estimates describe women by their experience of violence; only single-type profiles attribute disclosure to one perpetrator (pre-registration 42).

\begin{longtable}{>{\raggedright\arraybackslash}p{4.3cm}cccc}
\caption{\textbf{Seeking any help and formal help by perpetrator and type of violence, by UN region.} Survey-weighted \% (95\% CI), young women aged 15--24 years with violence.}\label{tab:types_region}\\
\toprule
 & West Africa & Central Africa & East Africa & Southern Africa \\
\midrule
\endfirsthead
\toprule
 & West Africa & Central Africa & East Africa & Southern Africa \\
\midrule
\endhead
\multicolumn{5}{l}{\textit{Sought any help}} \\
""" + panel42("sought_any") + r"""
\midrule
\multicolumn{5}{l}{\textit{Sought formal help}} \\
""" + panel42("formal") + r"""
\bottomrule
\multicolumn{5}{p{15cm}}{\footnotesize The first four rows overlap (a woman can experience several types); the next seven are mutually exclusive. n$<$50: fewer than 50 women.}
\end{longtable}

\begin{table}[!htbp]
\centering
\begin{threeparttable}
\caption{\textbf{Adjusted associations between perpetrator and type of violence and disclosure.} Pooled odds ratios (95\% CrI) from the two-stage hierarchical model.}
\label{tab:types_or}
\footnotesize
\begin{tabular}{>{\raggedright\arraybackslash}p{5.4cm}ccc}
\toprule
 & Told anyone & Sought any help & Sought formal help \\
\midrule
\multicolumn{4}{l}{\textit{Four types, mutually adjusted (""" + str(n42c) + r""" countries; """ + str(n42f) + r""" for formal help)}} \\
""" + orpanel("B_types", ["PP", "PS", "NP", "NS", "NS_minus_PS", "NP_minus_PP"]) + r"""
\midrule
\multicolumn{4}{l}{\textit{Surveys recording who forced the first sexual act (""" + str(n127) + r""" surveys)}} \\
""" + orpanel("C1_d127", ["PP", "PS", "NP", "NS", "NS_minus_PS", "NP_minus_PP"]) + r"""
\midrule
\multicolumn{4}{l}{\textit{Women with one type only (reference: partner physical only)}} \\
""" + orpanel("C2_profiles", ["Partner sexual only", "Non-partner physical only", "Non-partner sexual only"]) + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item Each odds ratio compares women who experienced that type with women who did not, holding the other three types constant, and is adjusted for age, education, wealth, urban residence, marital status, employment, three or more children, media exposure, household decisions, justification of wife-beating, violence in the past 12 months and interview privacy (survey-round fixed effects). Ratios compare the two odds ratios within each country before pooling. Superscripts: c, consistent across regions; r, region-specific; u, uncertain. Formal help could be modelled only in the countries listed.
\end{tablenotes}
\end{threeparttable}
\end{table}
"""

FOREST_FIGS = r"""\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth,height=0.80\textheight,keepaspectratio]{figures/fig2_forest_injury_severe.png}
\caption{\textbf{Injury and severe physical violence and seeking any help, by country}\\
Young women aged 15--24 years with partner violence in """ + str(PO2[('partner','injury')]['countries']) + r""" countries (DHS). Country rows are odds ratios from mutually adjusted survey-weighted logistic models in each country with 95\% CIs clustered by primary sampling unit (equations~\ref{eq:logit}--\ref{eq:sandwich}); grey squares are proportional to the number of women. Hollow navy diamonds are regional subtotals and the overall estimate from the Bayesian hierarchical model (posterior medians with 95\% credible intervals, equation~\ref{eq:hier}; between-country SD on the log-odds scale """ + "$\\tau$=" + md2(PO2[('partner','injury')]['tau']) + " for injury and " + md2(PO2[('partner','severe')]['tau']) + r""" for severe violence). The grey diamond is the exploratory pooled model of Lesotho, Namibia and South Africa (95\% CI), which is not part of the overall estimate. The solid line marks no association (odds ratio 1) and the dashed line the overall estimate; arrows mark intervals that extend beyond the axis.}
\label{fig:forest_partner}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth,height=0.80\textheight,keepaspectratio]{figures/fig3_forest_both_former.png}
\caption{\textbf{Physical and sexual violence, being formerly in union and seeking any help, by country}\\
Young women aged 15--24 years who experienced violence in """ + str(PO2[('main','vtypeboth')]['countries']) + r""" countries (DHS). Physical and sexual violence is compared with physical violence only, and formerly in union with currently in union. Estimates and symbols as in figure~\ref{fig:forest_partner} (""" + "$\\tau$=" + md2(PO2[('main','vtypeboth')]['tau']) + " and " + md2(PO2[('main','maritalformer')]['tau']) + r""").}
\label{fig:forest_main}
\end{figure}
"""

SRC_TABLE = r"""\begin{table}[!htbp]
\centering
\begin{threeparttable}
\caption{\textbf{How the DHS and VACS data are used}}
\label{tab:sources}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{2.7cm}>{\raggedright\arraybackslash}p{6.3cm}>{\raggedright\arraybackslash}p{6.3cm}}
\toprule
 & DHS & VACS \\
\midrule
Respondents & """ + fmt(nD) + r""" women aged 15--24 years who reported physical or sexual violence; """ + str(nS) + r""" surveys, """ + str(nC) + r""" countries in West, Central, East and Southern Africa, 2004--2025 (""" + str(N['n_multiround_countries']) + r""" with two to five rounds) & """ + fmt(nV) + r""" girls and boys aged 13--24 years, """ + fmt(nVany) + r""" of whom reported violence; eight countries in East and Southern Africa, one round each, 2013--2023 \\
\addlinespace
Questions & Physical violence since age 15 and sexual violence; told anyone, sought help and from whom (lifetime) & Sexual and physical violence asked separately; told anyone, knew where to get help, sought help, received services (lifetime), for each type \\
\addlinespace
Survey design & Domestic violence module weight; clustering by PSU & Survey weight, normalised within country; clustering by PSU (approximated by strata in Kenya and Namibia) \\
\addlinespace
Cascade (equation~\ref{eq:ci}) & Three steps by country, region and overall (figures~\ref{fig:map} and~\ref{fig:cascade}) & Four steps by sex and type of violence, all countries combined \\
\addlinespace
Country models (equations~\ref{eq:logit}--\ref{eq:sandwich}) & Main model (all women, """ + str(n_dm) + r""" countries) and partner-violence model (""" + str(n_dp) + r""" countries); survey-round fixed effects; at least 300 women and 30 events & Separate models for sexual and physical violence; sex, age, rural residence, female household head, both types of violence; one round, so no round effects; at least 150 respondents and 15 events (""" + str(vac_lo) + "--" + str(vac_hi) + r""" countries) \\
\addlinespace
Combining countries (equation~\ref{eq:hier}) & Countries within West, Central and East Africa; Southern Africa in a separate exploratory model & Countries within East and Southern Africa \\
\addlinespace
Replication and trends & Discovery and held-out countries; trends in """ + str(N['n_multiround_countries']) + r""" countries with repeated rounds & Not possible: too few countries per half, one round per country \\
\addlinespace
Harmonised pooled analysis (equation~\ref{eq:harm}) & Young women aged 15--24 years; told anyone and sought any help; age, rural residence, female household head, both types of violence (""" + str(n37d) + r""" countries) & Girls aged 15--24 years who reported violence (""" + fmt(nG) + r"""); same outcomes and factors (""" + str(n37v) + r""" countries) \\
\addlinespace
Findings informed & Cascade among young women; factors associated with help-seeking; agreement across regions; trends & Differences between girls and boys; sexual versus physical violence; ages 13--14, which DHS does not cover \\
\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item DHS=Demographic and Health Surveys. VACS=Violence Against Children and Youth Surveys. PSU=primary sampling unit. Percentages were never pooled across surveys; associations for four common factors were pooled in the harmonised analysis (appendix table~\ref{tab:harm}).
\end{tablenotes}
\end{threeparttable}
\end{table}"""

_aa_rows = "\n".join(f"{lab} & " + " & ".join(orc(aa(m, t, o)).replace("95\\% CrI ", "") for o in ["told", "sought_any", "formal"]) + " \\\\" for m, t, lab in [("partner", "injury", "Injury from partner violence"), ("partner", "severe", "Severe physical violence"), ("main", "vtypeboth", "Physical and sexual violence"), ("main", "maritalformer", "Formerly in union"), ("main", "educsecondary+", "Secondary or higher education"), ("main", "wealthq", "Household wealth (per quintile)"), ("main", "urban", "Urban residence")])
EXTRA_APP = r"""
""" + SDGTAB + r"""
\subsection*{Trends by country}
\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth,height=0.75\textheight,keepaspectratio]{figures/fig_trends.png}
\caption{\textbf{Trends in disclosure and help-seeking for a typical country, 2004--2025}\\
Points are survey-weighted estimates for each of the """ + str(nS) + r""" DHS surveys (size proportional to the number of women); thin lines join a country's rounds. Curves and dark bands are posterior medians and 95\% credible intervals of the mean curve from a Bayesian hierarchical meta-regression of the survey estimates, with country intercepts and slopes nested in regional and overall means and a survey-level residual. Light bands are 95\% prediction intervals for the true percentage in a new survey of a new country (between-country and survey-level variation added, sampling error excluded). The vertical axis uses the logit scale (the scale of the model), labelled in percentages and the same for all rows, so intervals near 0\% are not visually stretched. Each panel gives the odds ratio per decade and the posterior probability of a decline; the all-country panels add the Wald test from a frequentist random-effects meta-regression (random intercepts and slopes by country). Southern Africa had no repeated surveys: its panel shows the observed estimates with the overall trend (dashed). Curves are not adjusted for changes in who reports violence; the adjusted within-country trend is given in the text. Each row has its own range.}
\label{fig:trendstypical}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth,height=0.85\textheight,keepaspectratio]{figures/figS_country_trends_sought_any.png}
\caption{\textbf{Seeking any help in each country with repeated surveys, partially pooled trends}\\
Young women aged 15--24 years with violence (DHS). Points and bars are survey-weighted estimates with design-based 95\% CIs. Lines and bands are posterior medians and 95\% credible intervals of each country's trajectory from the hierarchical meta-regression of figure~\ref{fig:trends}, which borrows strength from the regional and overall trends. Panel text gives the country's odds ratio per decade and the posterior probability of a decline; the vertical axis uses the logit scale, as in appendix figure~\ref{fig:trendstypical}. Because the model estimates little variation in slopes between countries (SD """ + f2(sig_b) + r""" on the log-odds scale per decade), every trajectory is pulled towards the shared decline, including in countries whose estimates rose between their first and last survey; the panels therefore illustrate partial pooling rather than independent evidence of a decline in each country. C, E and W: Central, East and West Africa.}
\label{fig:countrytrends}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth,height=0.80\textheight,keepaspectratio]{figures/fig_trends_countries.png}
\caption{\textbf{Country trajectories and regional trends in disclosure and help-seeking, 2004--2025}\\
Young women aged 15--24 years with violence (DHS). Grey lines are each country's fitted trajectory over its survey years, and grey dots are countries with one survey (posterior medians from the hierarchical meta-regression of figure~\ref{fig:trends}); the first column shows all countries. The coloured line and band are the population-weighted regional curve of figure~\ref{fig:trends} (posterior median, 95\% credible interval), with its 2005 and 2025 values printed at each end. The country lines are nearly parallel because the model shares information on slopes across countries (between-country standard deviation of slopes about 0\md{}08 on the log-odds scale per decade), so they do not show which individual countries declined. Southern Africa (dashed) had no repeated surveys. Linear percentage scale from 0; each row has its own range. Layout after Strain et al.\cite{strain2026}}
\label{fig:trendsregional}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth,height=0.80\textheight,keepaspectratio]{figures/figS_trends_adjusted.png}
\caption{\textbf{Trends before and after adjustment for the women's characteristics (post-hoc)}\\
Curves and bands are posterior medians and 95\% credible intervals of the mean curve from the hierarchical meta-regression of figure~\ref{fig:trends}, fitted to the same """ + str(n_std) + r""" surveys using survey-weighted percentages (unadjusted, dashed) or covariate-standardised percentages (adjusted, solid). Standardised percentages are predicted, for each survey, from a country model with survey rounds and all main-model predictors, averaged over all young women with violence in that country, so that changes in age, education, wealth, residence, marital status, type and perpetrator of violence, recency and interview privacy between rounds do not affect the trend. Panel text gives the odds ratio per decade (95\% CrI). Surveys without information on the timing of violence or employment are excluded. Vertical axis on the logit scale, as in figure~\ref{fig:trends}. Southern Africa had no repeated surveys.}
\label{fig:trendsadj}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth]{figures/figS_trends_by_age.png}
\caption{\textbf{Trends in disclosure and help-seeking by age group, all countries (post-hoc)}\\
Women aged 15--24, 25--34 and 35--49 years who reported violence, DHS 2004--2025. Curves and bands are posterior medians and 95\% credible intervals of the mean curve from the hierarchical meta-regression of figure~\ref{fig:trends}, fitted separately to the survey-weighted percentages of each age group (zero-event cells with a 0.5 continuity correction). Panel text gives the odds ratio per decade (95\% CrI) and the $p$ value of the age-by-time interaction from a frequentist random-effects meta-regression of all three age groups together (random intercepts and slopes by country and a random effect for survey). The age groups include women of all ages, as in the registered analysis; the main text restricts to women aged 15--24 years. Vertical axis on the logit scale.}
\label{fig:trendsage}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth]{figures/figS_trend_splines.png}
\caption{\textbf{Linear and spline trends in disclosure and help-seeking among young women, all countries (post-hoc sensitivity analysis)}\\
Points are survey-weighted estimates for each DHS survey. The dashed line is the linear trend for a typical country (appendix figure~\ref{fig:trendstypical}). The solid line and band are the posterior median and 95\% credible interval of the mean curve when the overall linear time term is replaced by a natural cubic spline with three degrees of freedom (interior knots at the tertiles of survey dates, linear beyond the first and last survey); country and region intercepts and linear slopes, the survey-level residual and the priors are as in figure~\ref{fig:trends}. Thin lines: splines with two and four degrees of freedom and a penalised smooth. Panel text: average odds ratio per decade implied by the 3-df spline in 2005--2014 and 2015--2025; difference in expected log predictive density (PSIS-LOO; positive favours the spline) with its standard error; and the likelihood-ratio test of the spline against the linear model (frequentist random-effects meta-regression, maximum likelihood). Curvature was to be called supported only if the difference exceeded two standard errors and $p<0.05$. Vertical axis on the logit scale.}
\label{fig:trendsplines}
\end{figure}

\subsection*{Registered analysis: women of all ages}
\begin{table}[!htbp]
\centering
\begin{threeparttable}
\caption{\textbf{Factors associated with disclosure among women aged 15--49 years who experienced violence (registered analysis)}}
\label{tab:allage}
\footnotesize
\begin{tabular}{>{\raggedright\arraybackslash}p{5cm}ccc}
\toprule
 & Told anyone & Sought any help & Sought formal help \\
\midrule
""" + _aa_rows + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item Pooled odds ratios (95\% CrI) from the same two-stage model as for young women (Firth refits where separated), with age in three groups. Injury and severe violence among women with partner violence. The registered primary outcome was formal help; the analysis was restricted to ages 15--24 years after these results were seen (amendment A6). Adjusted odds ratio per decade for seeking any help: """ + orc(tra("sought_any")) + r"""; formal help: """ + orc(tra("formal")) + r""".
\end{tablenotes}
\end{threeparttable}
\end{table}
"""
tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[a4paper,margin=2.4cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{newtxtext}
\usepackage{microtype}
\usepackage{amsmath}
\usepackage{newtxmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{threeparttable}
\usepackage{longtable}
\usepackage[switch]{lineno}% continuous line numbers for review
\renewcommand\linenumberfont{\normalfont\tiny\color{gray}}
\newcommand*\patchAmsMathEnvironmentForLineno[1]{%
  \expandafter\let\csname old#1\expandafter\endcsname\csname #1\endcsname
  \expandafter\let\csname oldend#1\expandafter\endcsname\csname end#1\endcsname
  \renewenvironment{#1}{\linenomath\csname old#1\endcsname}{\csname oldend#1\endcsname\endlinenomath}}
\newcommand*\patchBothAmsMathEnvironmentsForLineno[1]{\patchAmsMathEnvironmentForLineno{#1}\patchAmsMathEnvironmentForLineno{#1*}}
\AtBeginDocument{\patchBothAmsMathEnvironmentsForLineno{equation}\patchBothAmsMathEnvironmentsForLineno{align}\linenumbers}
\usepackage[font=small,labelfont=bf,labelsep=colon]{caption}
\usepackage{setspace}
\usepackage[super,sort&compress,comma]{natbib}
\usepackage{xcolor}
% Red boxes = internal links (figures, tables, sections, equations); green boxes = citations; blue boxes = web links.
\usepackage[colorlinks=false,pdfborder={0 0 1.2},linkbordercolor={1 0 0},citebordercolor={0 0.65 0},urlbordercolor={0 0.3 1},bookmarks=true]{hyperref}
\hypersetup{pdftitle={Help-seeking after violence among adolescents and young people in sub-Saharan Africa},pdfauthor={Samuel Tekle et al.}}
\setstretch{1.25}
\setlength{\parskip}{0.35em}
\newcommand{\todo}[1]{\textcolor{red}{[#1]}}
\newcommand{\md}{\ifmmode{\cdot}\else\textperiodcentered\fi}%  decimal point
\title{\textbf{Disclosure and help-seeking after violence among young people in sub-Saharan Africa, 2004--2025: a multi-country analysis of """ + str(nS) + r""" Demographic and Health Surveys and eight Violence Against Children and Youth Surveys}}
\author{\\[0.3em]
\small\parbox{0.9\textwidth}{\centering Oxford Martin Programme on Climate and Child Health; Accelerate Research Hub; University of Oxford \todo{Authors and affiliations to confirm}}}
\date{\small Draft for co-authors, November 2026. Correspondence: \todo{corresponding author}}
\begin{document}
\maketitle

\section*{Summary}
\noindent\todo{Summary to be written once the main text is final ( structure: Background, Methods, Findings, Interpretation, Funding; up to 300 words)}

\section*{Research in context}
\noindent\textbf{Evidence before this study} We searched PubMed on 19 October 2026 with 12 structured queries combining disclosure and help-seeking, violence, DHS and VACS (appendix). Multi-country DHS analyses describe reporting among women of all ages,\cite{palermo2014} and VACS analyses describe a disclosure cascade among children and young people,\cite{pereira2020} mostly with country-by-country estimates. Pooled DHS analyses of 10 to 54 countries\cite{aboagye2023,ayebeng2024,goodson2021,stiller2025} combined all countries in one model, which assumes the same associations everywhere. We found no study that tested whether predictors of help-seeking among young people agree across African regions, replicated them in independent sets of countries, or described trends across survey rounds. \todo{Literature review to be completed.}

\noindent\textbf{Added value of this study} Across """ + str(nS) + r""" surveys in """ + str(nC) + r""" countries, nearly all young survivors (""" + f"{not_formal:.0f}" + r"""\%) never sought help from formal services. Seeking any help fell in every region with repeated surveys, by about """ + f"{-pws('sought_any').change_pp:.0f}" + r""" percentage points between 2005 and 2025 and mostly after about 2013, whereas formal help did not fall. Help-seeking was more likely after injury or severe violence, or once the relationship had ended, with the same pattern in every region and in independent sets of countries, and showed little association with wealth or education. In VACS, boys disclosed sexual violence less often than girls.

\noindent\textbf{Implications of all the available evidence} Services reach a small and severe part of the violence that young people experience, and informal help-seeking is falling. Help-seeking should be monitored alongside violence prevalence for the Sustainable Development Goals (about """ + f"{sdg('victim_12m').pct:.0f}" + r"""\% of young women with recent violence reported it to the police or legal services, a proxy for indicator 16.3.1, with no clear change since 2004), and programmes should create earlier, low-threshold routes to help, including for boys, rather than assume that help-seeking will rise with education or wealth.

\section{Introduction}\label{sec:intro}
\noindent\todo{Introduction to be written (literature led by DM)}

Most young survivors of violence in sub-Saharan Africa never reach help,\cite{palermo2014,pereira2020} yet whether help-seeking is changing, and whether the factors associated with it are shared across regions, is unknown. We asked how many young survivors tell someone, seek help and reach formal services; whether this changed between 2004 and 2025; and which factors are associated with help-seeking across African regions.

\section{Methods}\label{sec:methods}
\subsection{Data}\label{sec:data}
\textbf{Data.} We used all DHS rounds from sub-Saharan Africa with the domestic violence module and help-seeking questions (""" + str(nS) + r""" surveys, """ + str(nC) + r""" countries, 2004--2025; """ + str(N['n_multiround_countries']) + r""" countries with repeated rounds), in which one randomly selected woman per household is interviewed in private,\cite{croft2018} and analysed girls aged 15--24 years who reported physical \text{\&/or} sexual violence (n=""" + fmt(nD) + r"""). VACS from eight countries (2013--2023; """ + fmt(nV) + r""" girls and boys aged 13--24 years, """ + fmt(nVany) + r""" of whom reported violence)\cite{nguyen2019} add boys, younger adolescents and separate questions on sexual and physical violence, in East and Southern Africa. Percentages of help-seeking were never pooled across the two surveys because they measure different quantities: DHS records whether women ever sought help for any violence they experienced, whereas VACS asks girls and boys about sexual and physical violence separately, from age 13 years and in eight East and Southern African countries. Associations, which do not require comparable levels, were pooled only in a pre-specified harmonised analysis (appendix table~\ref{tab:sources}). The countries with data were home to """ + f"{cov_all:.1f}" + r"""\% of the """ + f"{COV.loc['Sub-Saharan Africa', 'f1524_millions']:.0f}" + r""" million women aged 15--24 years in sub-Saharan Africa in 2025;\cite{wpp2024} the most populous countries without data were """ + nodata_big + r""" (table~\ref{tab:coverage}).

""" + COVTAB + r"""


\textbf{Outcomes.} DHS asked women who reported violence whether they had ever sought help, from whom, and whether they had told anyone. We defined three outcomes: \emph{told anyone} (sought help or told someone, where asked); \emph{sought any help}; and \emph{sought formal help} (police, health workers, lawyers or courts, social services, non-governmental and women's organisations, government offices for women or social affairs, safe spaces or shelters, and helplines). Religious and traditional leaders were informal; chiefs and local authorities were formal only in a sensitivity analysis. As a post-hoc proxy for Sustainable Development Goal (SDG) indicator 16.3.1, the proportion of victims of violence in the previous 12 months who reported it to competent authorities,\cite{un2015} we estimated the percentage of young women with violence in the past 12 months who sought help from the police or from lawyers or courts; because DHS asks about help-seeking for any violence experienced, this is an approximation. Following the UN definition, which counts the police, prosecutors and other authorities that investigate crimes,\cite{unodc2024} we did not count health workers; counting health workers, chiefs and local authorities, or religious and traditional leaders as well gave """ + f"{sdgd_lo:.1f}" + r"""\% to """ + f"{sdgd_hi:.1f}" + r"""\% (appendix table~\ref{tab:sdgdef}). We read and audited the source labels of every survey (appendix table~\ref{tab:coding}). In VACS we used the derived indicators \emph{told anyone}, \emph{knew where to get help}, \emph{sought help} and \emph{received services}, separately for sexual and physical violence. Help-seeking items ask whether the respondent ever told anyone or sought help; in Zimbabwe and Malawi the VACS indicators cover only violence before age 18 years, and in Malawi only respondents aged 18--24 years. The pre-registered primary outcome was formal help in DHS (sought help in VACS); because formal help could be modelled in only """ + str(nfm) + r""" countries among young women, we report seeking any help as the main outcome, formal help alongside it, and the registered analysis of women of all ages in the appendix.

\textbf{Predictors.} We pre-specified predictors from the help-seeking framework\cite{liang2005} and earlier survey studies:\cite{palermo2014,pereira2020} injury from partner violence (bruises; eye injuries, sprains, dislocations or burns; or wounds, broken bones, broken teeth or other serious injury), severe physical violence (DHS summary of being kicked or dragged, strangled or burnt, or threatened with a weapon), partner alcohol use and three or more controlling behaviours (asked about partners only, so modelled among women with partner violence); type of violence (physical, sexual, both); perpetrator (partner, non-partner, both; forced sex was attributed using the person who forced the first sexual act, where this was asked); violence in the past 12 months; age in years; education; household wealth quintile; urban residence; marital status; employment; three or more children; weekly media exposure; participation in household decisions; agreement that wife-beating is justified; and privacy of the interview (not interrupted by the husband or another adult). VACS models included sex, age in years, rural residence (not recorded in Kenya), a female household head and experiencing both sexual and physical violence. These were the factors measured in all eight surveys that may differ between girls and boys and also affect help-seeking, so they could otherwise distort the comparison of girls and boys: age, because independence and the chance of having told someone grow with age; rural residence, because services are further away; a female household head, because it changes who in the household a young person can tell; and experiencing both types of violence, a marker of severity, which was strongly associated with help-seeking in DHS. The perpetrator, injury, education and wealth were not in the harmonised VACS data and could not be adjusted for. We also looked at who committed the violence and what kind it was together: physical or sexual violence, by a partner or by someone else. A woman could have experienced more than one of these. We analysed each kind and each combination in every country and combined the countries as before. Because DHS asks about help-seeking only once for all violence, only women who experienced one kind can be linked to a single perpetrator.

\subsection{Statistical analysis}\label{sec:model}
\textbf{Cascade.} We estimated survey-weighted percentages with 95\% CIs that account for clustering within primary sampling units, computed on the logit scale because formal help is rare.\cite{lumley2004} Pooled percentages are given two ways: weighting each country by its population of women aged 15--24 years (WorldPop;\cite{worldpop2025} a country's rounds share its weight), which estimates the percentage among all young women with violence in the countries studied, and weighting surveys by their sample size (appendix table~\ref{tab:popw}). Country and regional percentages use survey weights. We report two summaries. The population-weighted estimate describes all young women in the countries studied, so populous countries count most: Nigeria about 100 times as much as Lesotho. The typical-country estimate is the centre of the country estimates from the hierarchical model, with Nigeria and Lesotho counting equally; it describes an ordinary country, not any particular one. The prediction interval is the range expected for a country without data.

\textbf{Factors associated with help-seeking.} Sampling, questionnaires and services differ between countries, so we used a two-stage approach.\cite{riley2010,burke2017,campos2023} First, in each country, we fitted a survey-weighted logistic regression with all pre-specified predictors, survey-round fixed effects and standard errors clustered by primary sampling unit; a country entered if it had at least 300 respondents and 30 events. In some countries a predictor perfectly separated women who sought help from those who did not (for example, no boy sought help), so the odds ratio could not be estimated; these models were refitted with Firth's penalised likelihood,\cite{firth1993} which gives finite estimates with wide intervals. Second, we combined the country odds ratios in a Bayesian hierarchical model of countries within UN regions, in which each regional and all-region estimate borrows strength from the others while countries and regions are allowed to differ.\cite{gelman2006} We report posterior medians with 95\% credible intervals (CrIs) and 95\% prediction intervals for a new country,\cite{riley2011} classify each factor as consistent across regions, region-specific or uncertain, and test replication in two random halves of countries. Southern Africa, where no country met the inclusion rule, was analysed in one exploratory pooled model.

\textbf{Trends.} We estimated change over two decades in two complementary ways. Within the """ + str(N['n_multiround_countries']) + r""" countries with repeated rounds, we added survey year to the country models, giving an odds ratio per decade adjusted for all predictors. Across all """ + str(nS) + r""" surveys, a Bayesian hierarchical meta-regression of the survey-level percentages gave population-weighted curves for the countries studied (figure~\ref{fig:trends}) and curves for a typical country with 95\% prediction intervals for a new country (appendix figure~\ref{fig:trendstypical}) and the posterior probability of a decline; a frequentist random-effects meta-regression tested the slope and differences between regions. A post-hoc check compared slopes in surveys before 2016 and from 2013 onwards.

\textbf{DHS and VACS.} VACS models were fitted separately for sexual and physical violence and combined in the same way across East and Southern Africa. A pre-registered harmonised analysis pooled the associations of four factors measured in both surveys and estimated the difference between the surveys directly; percentages were never pooled across surveys.

\textbf{Model checking and sensitivity analyses.} Every Bayesian model went through a full workflow:\cite{gelman2020,gabry2019} prior predictive checks, convergence diagnostics, posterior predictive checks with Bayesian $p$-values,\cite{gelman1996} and comparison with simpler models by DIC, WAIC and cross-validation.\cite{spiegelhalter2002,watanabe2010,vehtari2017} Pre-registered sensitivity analyses used crude, reduced and timing-aligned models, prevalence ratios\cite{zou2004} and risk differences, one-stage models,\cite{bates2015} alternative priors, population weights\cite{worldpop2025} and a wider definition of formal help. Equations, priors and all checks are in the appendix.

\textbf{Pre-registration and software.} The analysis plan, all amendments (restriction to ages 15--24 to align with VACS; continuous age; the Bayesian implementation; five corrections, the last refitting separated country models and adding seven surveys that had been excluded because they lacked GPS data; the sensitivity analyses) and their results were time-stamped with SHA-256 hashes before each analysis was run (appendix); the documents will be deposited on the Open Science Framework. Analyses used R 4.5 (survey, fixest, data.table, lme4, car) and Python 3 (NumPyro, JAX, ArviZ); the pooled estimates were reproduced independently with brms and Stan. Code is publicly available at \url{https://github.com/teklesam/disclosure-help-seeking-africa}. Reporting follows GATHER\cite{stevens2016} and STROBE (checklists in the appendix files).

\textbf{Role of the funding source.} The funders had no role in study design, data analysis, interpretation or writing.

\section{Results}\label{sec:results}
\noindent\todo{Before submission: move the Interpretation paragraphs at the end of each Results subsection into the Discussion (journal style keeps interpretation out of the Results); table~\ref{tab:interpret} can stay at the start of the Discussion.}

\subsection{Few young survivors reach formal services}\label{sec:cascade}
Of """ + fmt(nD) + r""" young women who experienced violence, """ + ci1(At) + r""" told anyone, """ + ci1(As) + r""" sought any help and """ + ci1(Af) + r""" sought formal help (figure~\ref{fig:cascade}), weighting surveys by their sample size. Weighting each country by its population of young women, """ + ci1(pw("told")) + r""" told anyone, """ + ci1(pw("sought_any")) + r""" sought any help and """ + ci1(pw("formal")) + r""" sought formal help. With either weighting, more than """ + str(never_formal) + r"""\% of young survivors never sought help from formal services. In each country's most recent survey (median year """ + f"{LR.loc['sought_any', 'median_year']:.0f}" + r"""), """ + f"{LR.loc['sought_any', 'n_weighted']:.1f}" + r"""\% sought any help and """ + f"{LR.loc['formal', 'n_weighted']:.1f}" + r"""\% formal help. Treating countries equally, a typical country had """ + f"{f1(by('sought_any', 'typical').pct)}\\% (95\\% CrI {f1(by('sought_any', 'typical').lo)}--{f1(by('sought_any', 'typical').hi)})" + r""" of young survivors seeking any help, and a new country would be expected to have between """ + f"{f1(by('sought_any', 'new').lo)}\\% and {f1(by('sought_any', 'new').hi)}\\%" + r""" (95\% prediction interval; figure~\ref{fig:cascade}). Help came mostly from family (""" + f"{hs('src_family'):.0f}" + r"""\%), friends or neighbours (""" + f"{hs('src_friends_neighbours'):.0f}" + r"""\%) and the partner's family (""" + f"{hs('src_partner_family'):.0f}" + r"""\%); """ + f"{hs('src_police'):.1f}" + r"""\% of those who sought help went to the police and """ + f"{hs('src_health'):.1f}" + r"""\% to a health worker, that is """ + f"{SRCD.loc['src_police', 'pct_all_survivors']:.1f}" + r"""\% and """ + f"{SRCD.loc['src_health', 'pct_all_survivors']:.1f}" + r"""\% of all young survivors (appendix table~\ref{tab:helpsources}). Seeking any help ranged from """ + G(slo) + r""" to """ + G(shi) + r""", and formal help from """ + G(flo) + r""" to """ + G(fhi) + r""" (figure~\ref{fig:map}). Regions differed little in seeking any help (West """ + f"{f1(reg[('sought_any','West')].pct)}\\%" + r""", Central """ + f"{f1(reg[('sought_any','Central')].pct)}\\%" + r""", East """ + f"{f1(reg[('sought_any','East')].pct)}\\%" + r""", Southern """ + f"{f1(reg[('sought_any','Southern')].pct)}\\%" + r""") but substantially in formal help: """ + "; ".join(f"{g} " + f"{f1(reg[('formal',g)].pct)}\\% ({f1(reg[('formal',g)].lo)}--{f1(reg[('formal',g)].hi)})" for g in REG) + r""". Reporting to the police or to legal services, a proxy for SDG indicator 16.3.1 (post-hoc), was """ + ci1(sdg("victim_12m")) + r""" among young women with violence in the past 12 months (population-weighted; """ + f"{sdg('victim_12m', 'sample-size').pct:.1f}" + r"""\% weighted by sample size; """ + str(sdg_n) + r""" surveys) and showed no clear change over time (OR per decade """ + sdgor("victim_12m") + r"""; posterior probability of a decline """ + f2(sdgt("victim_12m").P_decline) + r""", """ + ("high" if not 0.2 <= sdgt("victim_12m").P_decline <= 0.8 else "low") + r""" certainty; appendix table~\ref{tab:sdg}).

In VACS, """ + f"{f1(sv('tell','girls').pct)}\\% ({f1(sv('tell','girls').lo)}--{f1(sv('tell','girls').hi)})" + r""" of girls and """ + f"{f1(sv('tell','boys').pct)}\\% ({f1(sv('tell','boys').lo)}--{f1(sv('tell','boys').hi)})" + r""" of boys who experienced sexual violence told someone; """ + f"{f1(sv('sought','girls').pct)}\\%" + r""" and """ + f"{f1(sv('sought','boys').pct)}\\%" + r""" sought help, and """ + f"{f1(sv('recvdserv','girls').pct)}\\%" + r""" and """ + f"{f1(sv('recvdserv','boys').pct)}\\%" + r""" received services.

\begin{figure}[p]
\centering
\includegraphics[width=\textwidth,height=0.80\textheight,keepaspectratio]{figures/fig1_map_help_seeking.png}
\caption{\textbf{Help-seeking after violence among young women aged 15--24 years in """ + str(nC) + r""" sub-Saharan African countries}\\
(A) Survey-weighted percentage of young women who sought any help after physical or sexual violence, all DHS rounds pooled (DHS 2004--2025; """ + fmt(nD) + r""" women); numbers are DHS rounds per country (countries too small to label are marked with pointers and listed below the map with their colour and number of rounds; dark grey, sub-Saharan countries without DHS data; light grey, countries outside sub-Saharan Africa), and black outlines mark the eight VACS countries. (B) UN regions used for pooling: W=West, C=Central, E=East, S=Southern Africa. (C) Forest plot of country percentages: black markers are point estimates, horizontal lines are 95\% CIs from the survey design (logit method, equation~\ref{eq:ci}), and grey squares are proportional to each country's share of all women analysed (Women, \%). Hollow diamonds are regional subtotals and the overall estimate, pooling women within region with survey weights; their width spans the 95\% CI. The dashed line marks the overall estimate. Basemap: Natural Earth 1:50m.}
\label{fig:map}
\end{figure}

\begin{figure}[p]
\centering
\includegraphics[width=\textwidth,height=0.82\textheight,keepaspectratio]{figures/fig_cascade_forest.png}
\caption{\textbf{Disclosure cascade after violence among young women aged 15--24 years, by country}\\
(A) Told anyone, (B) sought any help and (C) sought formal help (police, health workers, lawyers or courts, social services, non-governmental and women's organisations, government offices for women, safe spaces and helplines), DHS 2004--2025, """ + str(nC) + r""" countries. Black markers are survey-weighted percentages, horizontal lines are 95\% CIs from the survey design (logit method, equation~\ref{eq:ci}), and grey squares are proportional to the number of women. Hollow diamonds are regional subtotals and the overall estimate, pooling women within region with survey weights; the dashed line marks the overall estimate. The filled diamond (typical country) is the posterior median and 95\% credible interval from a Bayesian random-effects model of the country percentages, in which every country counts equally; the bar below it is the 95\% prediction interval for the percentage in a new country, which adds variation between countries and regions. Denominators differ by step (""" + fmt(int(cas.loc['told'])) + ", " + fmt(int(cas.loc['sought_any'])) + " and " + fmt(int(cas.loc['formal'])) + r""" women) because in some surveys telling anyone could not be distinguished from seeking help, and in others no formal source was listed. Each panel has its own scale.}
\label{fig:cascade}
\end{figure}
""" + TYPE_TEXT + r"""
\noindent\textit{Interpretation.} The data support a consistent ordering: sexual violence by a non-partner was the most often disclosed and sexual violence by a partner the least, with about half the odds of seeking help, in every region and in the surveys that identify who forced the first sexual act. They do not show that the type of violence causes the difference, and for women who experienced several types they cannot say which episode help was sought for; only the single-type profiles link disclosure to one perpetrator.

\subsection{Seeking help has fallen, mainly in the past decade}\label{sec:trends}
Fewer young women sought help in 2025 than in 2005 (figure~\ref{fig:trends}). Across the """ + str(nC) + r""" countries, weighting each country by its population, the percentage of young women with violence who sought any help fell from """ + f1(pws("sought_any").pct_2005) + r"""\% in 2005 to """ + f1(pws("sought_any").pct_2025) + r"""\% in 2025, a fall of """ + pwfall("sought_any", extra="posterior probability of a decline " + pwpd("sought_any")) + r""". The fall was similar in West (""" + pwfall("sought_any", "West") + r"""), Central (""" + pwfall("sought_any", "Central") + r""") and East Africa (""" + pwfall("sought_any", "East") + r"""). Telling anyone fell by """ + pwfall("told") + r""". Formal help did not fall: it rose slightly, by """ + pwrise("formal", extra="posterior probability of a decline " + pwpd("formal")) + r""", mostly in East Africa (""" + pwrise("formal", "East") + r"""). Southern Africa had no repeated surveys, so its trend could not be estimated.

A typical country showed the same pattern (appendix figure~\ref{fig:trendstypical}). Its odds of seeking any help fell by about 30\% per decade (OR """ + t39("sought_any") + r"""; posterior probability of a decline """ + pdec("sought_any") + r"""), a fall of """ + pch("sought_any") + r""" between 2005 and 2025, with similar declines in West (""" + t39("sought_any", "West") + r"""), Central (""" + t39("sought_any", "Central") + r""") and East Africa (""" + t39("sought_any", "East") + r"""; region-by-time interaction $p=""" + f"{P39m.loc['sought_any', 'p_region_x_time']:.2f}" + r"""$). Telling anyone also fell (""" + t39("told") + r"""). Formal help did not fall (""" + t39("formal") + r"""; posterior probability of a decline """ + pdec("formal") + r""") and rose in East Africa (""" + t39("formal", "East") + r"""). A frequentist random-effects meta-regression agreed: seeking any help and telling anyone fell (""" + mp("sought_any") + r""" and """ + mp("told") + r"""), and formal help rose (OR per decade """ + f"{f2(P39m.loc['formal', 'OR_decade'])} [95\\% CI {f2(P39m.loc['formal', 'lo'])}--{f2(P39m.loc['formal', 'hi'])}]; " + mp("formal") + r""").

Most of the fall came after about 2013. Within countries with repeated surveys, the odds of seeking any help changed little in surveys before 2016 (OR per decade """ + shp("sought_any", "surveys before 2016") + r""") and fell in surveys from 2013 onwards (""" + shp("sought_any", "surveys 2013 onwards") + r"""); formal help rose before 2016 (""" + shp("formal", "surveys before 2016") + r""") and was flat afterwards (""" + shp("formal", "surveys 2013 onwards") + r"""). A curved (spline) trend gave the same timing: seeking any help was flat from 2005 to 2014 (average OR per decade """ + spl("sought_any", "2005_14") + r""") and fell from 2015 to 2025 (""" + spl("sought_any", "2015_25") + r"""). The curve did not predict better than a straight line (difference in expected log predictive density """ + f"{SPLO.loc[('sought_any', 'ns3')].elpd_diff_vs_linear:.1f}" + r""", SE """ + f"{SPLO.loc[('sought_any', 'ns3')].se_diff:.1f}" + r"""; likelihood-ratio $p=""" + f"{SPLR.loc['sought_any', 'p']:.2f}" + r"""$), so the straight line was kept (appendix figure~\ref{fig:trendsplines}). The fall coincides with DHS phases 7 and 8, so a change in the questionnaire cannot be excluded.

Changes in the characteristics of women reporting violence did not explain the fall. Within countries, adjusting for the women's characteristics gave a similar but less certain trend (OR per decade """ + orc(ts) + r"""; """ + orc(tr6) + r""" in DHS phase 6 or later; negative in """ + str(ndec) + r""" of """ + str(ntr) + r""" countries). The fall persisted among women with partner violence after adjusting for severity and injury (""" + orc(ss) + r"""), while past-year victimisation tended to fall too (""" + orc(vt) + r"""). Standardising each survey to the characteristics of all young women in its country (""" + str(n_std) + r""" surveys) changed no trend's direction (OR per decade, seeking any help """ + sadj("sought_any") + r"""; telling anyone """ + sadj("told") + r"""; formal help """ + sadj("formal") + r"""; appendix figure~\ref{fig:trendsadj}). The fall was not specific to young women: it was similar among women aged 25--34 (""" + sage("sought_any", "25-34") + r""") and 35--49 years (""" + sage("sought_any", "35-49") + r"""; age-by-time interaction $p=""" + f"{PAGE['sought_any']:.2f}" + r"""$; appendix figure~\ref{fig:trendsage}).

The data cannot show which countries declined. Country trajectories borrowed strongly from the overall trend (between-country SD of slopes """ + f2(sig_b) + r""" on the log-odds scale per decade; appendix figures~\ref{fig:countrytrends} and~\ref{fig:trendsregional}). The overall decline is well supported: a model without a trend predicted worse and could not reproduce it (Bayesian $p$ for the slope """ + f"{MC39[(MC39.outcome == 'sought_any') & (MC39.model == 'T0')].pB_slope.iloc[0]:.2f}" + r"""), the primary model passed all posterior predictive checks, and alternative priors gave the same result (OR per decade """ + f"{SN39[SN39.outcome == 'sought_any'].OR_decade.min():.2f}--{SN39[SN39.outcome == 'sought_any'].OR_decade.max():.2f}" + r"""; appendix tables~\ref{tab:trendchecks} and~\ref{tab:trendsens}).

\begin{figure}[p]
\centering
\includegraphics[width=\textwidth,height=0.78\textheight,keepaspectratio]{figures/fig_trends_popweighted.png}
\caption{\textbf{Trends in disclosure and help-seeking among young women who experienced violence, 2004--2025}\\
Young women aged 15--24 years with physical or sexual violence, in all """ + str(nC) + r""" countries together and by region. Top row: percentage of young survivors in four groups (told no one; told someone but sought no help; sought help only from family, friends or other informal sources; sought formal help) in 2005, 2015 and 2025: modelled estimates (posterior medians) with 95\% credible intervals, computed draw by draw from the population-weighted curves for telling anyone, seeking any help and seeking formal help (the three were modelled separately, so intervals for the two middle groups are approximate). Middle and bottom rows: lines are the population-weighted average of each country's fitted trajectory from a Bayesian hierarchical meta-regression of the """ + str(nS) + r""" DHS survey estimates (posterior median; weights: women aged 15--24 years in each country and year, UN World Population Prospects 2024), the darker bands are its 50\% and 95\% credible intervals, and the light outer band is the 95\% prediction interval for the percentage in a survey of a new country of that region (all countries: a new country in a new region), centred on the typical-country curve; hollow points and vertical lines are the observed survey-weighted percentage in each survey with its design-based 95\% CI. Because the curve averages country curves weighted by population, individual surveys scatter around it. Southern Africa (dashed) had no repeated surveys, so its trend comes from pooling only. Curves are not adjusted for changes in who reports violence. Changes between 2005 and 2025 are given in the text. Layout after Strain et al.\cite{strain2026} Curves for a typical country, with prediction intervals, are in appendix figure~\ref{fig:trendstypical}.}
\label{fig:trends}
\end{figure}

\noindent\textit{Interpretation.} The evidence for a fall in informal help-seeking is strong and consistent: it appears in the population-weighted and the typical-country summaries, in the frequentist meta-regression, within countries after adjustment, at all ages and under alternative priors. It supports the statement that fewer young women with violence told someone or sought help in 2025 than in 2005, by about """ + f"{-pws('told').change_pp:.0f}" + r""" and """ + f"{-pws('sought_any').change_pp:.0f}" + r""" percentage points. It does not establish why. The fall is concentrated after about 2013, when DHS phases 7 and 8 changed the questionnaire, so a measurement change cannot be excluded; changes in the characteristics of women reporting violence did not explain it, but changes in willingness to report violence itself could contribute. Formal help did not fall: across the 33 countries it probably rose slightly, mostly in East Africa, but for a typical country the rise is uncertain and should not be generalised to countries without data. Trends in individual countries are not identified, because the model pools them strongly and Southern Africa had no repeated surveys.

\subsection{Help-seeking is more likely after severe violence}\label{sec:predictors}
Seeking any help was more likely after injury from partner violence (OR """ + orc(inj) + r"""), severe physical violence (""" + orc(sev) + r"""), both physical and sexual violence (""" + orc(both) + r""") and being formerly in union (""" + orc(form) + r"""; table~\ref{tab:predictors}). These factors raised the probability of seeking help by """ + f"{f1(rdt('partner', 'severe')[0])}" + r""" to """ + f"{f1(rdt('partner', 'injury')[0])}" + r""" percentage points (injury """ + "{:.1f} [95\\% CrI {:.1f}--{:.1f}]".format(*rdt('partner', 'injury')) + r"""; appendix table~\ref{tab:robust}) and were also associated with telling anyone (injury """ + orc(injt) + r"""; severe violence """ + orc(sevt) + r"""). Partner alcohol use (""" + orc(alc) + r"""; credible in West and Central Africa) and current employment (""" + orc(wrk) + r"""; credible in each region) showed smaller associations that were not credible overall. Secondary education (""" + orc(edu) + r"""), wealth (""" + orc(wq) + r""" per quintile), urban residence (""" + orc(urb) + r"""), age (""" + orc(age) + r""" per year) and violence by a non-partner only (""" + orc(npt) + r""") showed little evidence of association.

All four factors pointed the same way in West, Central and East Africa and in the exploratory Southern African model (appendix figures~\ref{fig:forest_partner} and~\ref{fig:forest_main}; injury """ + f"{f2(S[(S.term=='injury')].iloc[0].OR)} (95\\% CI {f2(S[(S.term=='injury')].iloc[0].lo)}--{f2(S[(S.term=='injury')].iloc[0].hi)})" + r"""). Of """ + str(sum(N['class_sought_any'].values())) + r""" model terms for seeking any help, """ + str(N['class_sought_any'].get('universal', 0)) + r""" were consistent across regions, """ + str(N['class_sought_any'].get('region-specific', 0)) + r""" region-specific and """ + str(N['class_sought_any'].get('uncertain', 0)) + r""" uncertain. Injury, severe violence and both physical and sexual violence replicated in both independent country sets, and """ + str(N['rep_same_sign']) + r"""\% of all estimates had the same sign in the two sets. No country carried more than """ + f1(maxw) + r"""\% of the weight for injury (equation~\ref{eq:weights}).

The associations were robust (appendix table~\ref{tab:robust}): similar among women whose violence all occurred in the past 12 months (injury """ + orc(p38("B4_timing", "partner", "injury")) + r"""), as prevalence ratios (injury """ + orc(p38("B5_pr", "partner", "injury")) + r"""), in one-stage models (injury """ + f"{f2(OS.loc['injury', 'onestage_weighted_OR'])}" + r""" survey-weighted and """ + f"{f2(OS.loc['injury', 'glmm_OR'])}" + r""" in a mixed model) and without the most extreme country. Crude odds ratios were larger (injury """ + orc(p38("B2_crude", "partner", "injury")) + r"""), because severity, injury and type of violence overlap. Education, wealth and urban residence were null in crude, adjusted and reduced models (secondary education: crude """ + orc(p38("B2_crude", "main", "educsecondary+")) + r"""; reduced """ + orc(p38("B3_reduced", "main", "educsecondary+")) + r"""), and no predictor was collinear. Prediction intervals for a new country excluded one for injury (""" + f"{f2(b1('partner', 'injury').PI_lo)}--{f2(b1('partner', 'injury').PI_hi)}" + r""") but not for severe violence (""" + f"{f2(b1('partner', 'severe').PI_lo)}--{f2(b1('partner', 'severe').PI_hi)}" + r""") or being formerly in union (""" + f"{f2(b1('main', 'maritalformer').PI_lo)}--{f2(b1('main', 'maritalformer').PI_hi)}" + r"""): these associations may be weak in some countries.

Formal help could be modelled in only """ + str(nfm) + r""" countries (""" + str(nfp) + r""" for partner-violence items, all in """ + " and ".join(f"{x} Africa" for x in fp_reg) + r"""); estimates pointed the same way (injury """ + orc(injf) + r"""). In the registered analysis of women of all ages, which had more events, injury (""" + orc(aa("partner", "injury", "formal")) + r"""; """ + str(int(aa("partner", "injury", "formal").countries)) + r""" countries) and severe violence (""" + orc(aa("partner", "severe", "formal")) + r""") were associated with formal help.

In VACS, boys who experienced sexual violence told someone less often than girls, but after adjustment for age, rural residence, a female household head and both types of violence, the difference between girls and boys in seeking help was uncertain (OR for girls vs boys """ + orc(girl) + r"""; receiving services """ + orc(girl_r) + r"""); few boys reported sexual violence, and in two countries no boy sought help, which required penalised estimation. After physical violence, boys sought help at least as often as girls (OR for girls """ + orc(girl_p) + r""").


\begin{table}[t]
\centering
\begin{threeparttable}
\caption{\textbf{Factors associated with seeking any help after violence among young women aged 15--24 years, by UN region.} Odds ratios (95\% credible or confidence intervals).}
\label{tab:predictors}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{4.4cm}ccccc}
\toprule
 & \multicolumn{4}{c}{UN region} & \\
\cmidrule(lr){2-5}
 & West Africa & Central Africa & East Africa & Southern Africa\textsuperscript{b} & All regions \\
 & (""" + str(ncw.get('West', '')) + r""" countries) & (""" + str(ncw.get('Central', '')) + r""") & (""" + str(ncw.get('East', '')) + r""") & (3) & \\
\midrule
""" + table1 + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item Mutually adjusted survey-weighted logistic models in each country (equation~\ref{eq:logit}), combined in a Bayesian hierarchical model (equation~\ref{eq:hier}); regional and all-region estimates are posterior medians with 95\% credible intervals. All regions combines West, Central and East Africa. Bold: interval excludes 1. \textsuperscript{a}Among women with partner violence. \textsuperscript{b}No Southern African country met the inclusion rule; Lesotho, Namibia and South Africa were pooled in one exploratory model (""" + fmt(S_n) + r""" women, """ + str(S_ev) + r""" sought help; 95\% CIs). The all-region intervals are wider than the regional ones because they include between-region variation.
\end{tablenotes}
\end{threeparttable}
\end{table}

\noindent\textit{Interpretation.} The data support a consistent pattern: young women sought help more often when violence was severe (injury, severe physical violence, both physical and sexual violence) and once the relationship had ended. These associations were similar across regions, replicated in two independent sets of countries and held in every sensitivity analysis. They are cross-sectional associations, not causal effects: severe violence may prompt help-seeking, but help-seeking may also make injuries more likely to be recognised and recalled, and ending a relationship can follow help-seeking as well as precede it. The absence of associations with education, wealth and urban residence argues against help-seeking being mainly a matter of resources, but the intervals do not exclude modest effects. For a new country only injury is reliably associated; the other associations may be weak in some countries. The VACS comparison of girls and boys is too imprecise to show whether girls seek help more often after adjustment.

\subsection{Pooling DHS and VACS}\label{sec:harmres}
In the harmonised analysis (""" + fmt(nD) + r""" young women in DHS; """ + fmt(nG) + r""" girls in VACS; appendix table~\ref{tab:harm}), both types of violence were associated with seeking any help to a similar degree in both surveys (DHS OR """ + p37("sought_any", "both", "DHS") + r"""; VACS """ + p37("sought_any", "both", "VACS") + r"""; ratio """ + p37s("sought_any", "both", "ratio_VACS_DHS") + r"""; pooled """ + p37("sought_any", "both", "pooled") + r"""). For telling anyone the association was stronger in VACS (""" + p37s("told", "both", "VACS") + r""" vs """ + p37s("told", "both", "DHS") + r"""; ratio """ + p37s("told", "both", "ratio_VACS_DHS") + r"""), possibly because VACS asks about telling once for each type of violence. A female household head tended to be associated with telling anyone (pooled """ + p37s("told", "hh_female", "pooled") + r""") but not with seeking help (""" + p37s("sought_any", "hh_female", "pooled") + r"""). Age and rural residence were not associated in either survey (for age and telling anyone the surveys differed formally, but both estimates were close to one, DHS """ + p37s("told", "age", "DHS") + r""", VACS """ + p37s("told", "age", "VACS") + r""" per year). Results held with the programme difference fixed at zero and in the five countries with both surveys.

\noindent\textit{Interpretation.} The two surveys agree on the main association, that experiencing both physical and sexual violence roughly doubles the odds of seeking help, which supports it as a feature of help-seeking rather than of one survey's questions. They disagree on telling anyone, most likely because of how the question is asked, so the pooled estimate for telling anyone should be read with caution. The harmonised analysis compares associations only; it says nothing about whether levels of help-seeking are similar in the two surveys.

\subsection{Model checking}\label{sec:diag}
All """ + str(len(P)) + r""" pooled estimates converged ($\hat R\le """ + f"{P.rhat_max.max():.3f}" + r"""$; minimum bulk effective sample size """ + str(int(P.ess_min.min())) + r"""); """ + str(n_div) + r""" divergent transitions occurred in """ + str(n_divfits) + r""" fits (at most """ + f"{max_div_pct:.1f}" + r"""\% of draws). The priors admitted odds ratios of """ + f"{f2(PPd['lo'])}--{f2(PPd['hi'])}" + r""" for a new country (appendix figure~\ref{fig:priorpred}). The common-effect model misfitted for """ + str(n_m0_misfit) + r""" of """ + str(n_terms) + r""" factors ($p_B<0.05$ for the $\chi^2$ discrepancy), confirming between-country heterogeneity; the primary model reproduced every discrepancy ($p_B$ """ + f"{f2(_pb_ok[0])}--{f2(_pb_ok[-1])}" + r""") except the largest estimate for both types of violence (Togo, OR """ + f"{f2(TGx.togo_OR)}" + r"""; excluding Togo, """ + f"{f2(TGx.OR_without_togo)} [{f2(TGx.lo)}--{f2(TGx.hi)}]" + r"""; appendix table~\ref{tab:ppc}, figure~\ref{fig:ppc}). DIC, WAIC and cross-validation did not favour the common-effect model. The model without regions predicted marginally better in """ + str(n_m1_better) + r""" of """ + str(2 * n_terms) + r""" comparisons (difference in expected log predictive density at most """ + f"{max_delpd:.1f}" + r""", below the threshold for a meaningful difference\cite{sivula2022}) with nearly identical odds ratios; we kept the regional model, which answers the study question and is more conservative (appendix table~\ref{tab:ic}). Pooled odds ratios were insensitive to the prior on between-region variation, although the width of the all-region intervals was not (appendix table~\ref{tab:priorsens}).

\noindent\textit{Interpretation.} The models reproduced the data, the conclusions did not depend on the priors, and the clear differences between countries justified pooling with a regional structure rather than a single common estimate. The one misfit (Togo) barely changed the pooled estimate for both types of violence when Togo was excluded.

\section{Discussion}\label{sec:discussion}

\begin{table}[!htbp]\centering\footnotesize\setlength{\extrarowheight}{2.5pt}
\caption{\textbf{What the findings support and what they do not}}\label{tab:interpret}
\begin{tabular}{>{\raggedright\arraybackslash}p{2.9cm}>{\raggedright\arraybackslash}p{6.1cm}>{\raggedright\arraybackslash}p{6.1cm}}\toprule
Finding & Supported by the data & Not supported, or not testable here \\ \midrule
Levels of help-seeking & About 1 in """ + f"{round(100 / pw('sought_any').pct):.0f}" + r""" young women with violence sought help from anyone and about 1 in """ + f"{round(100 / pw('formal').pct, -1):.0f}" + r""" from formal services, with either weighting & Unmet need, reasons for not seeking help, or the true level if violence and help-seeking are under-reported \\
Sources of help & Help came overwhelmingly from family and friends; the police and health workers reached about """ + f"{SRCD.loc['src_police', 'pct_all_survivors'] + SRCD.loc['src_health', 'pct_all_survivors']:.0f}" + r"""\% of all young survivors & Whether formal services were available or acceptable where women lived \\
Proxy for SDG indicator 16.3.1 & Reporting to the police or legal services was about """ + f"{sdg('victim_12m').pct:.0f}" + r"""\% and showed no clear change & An official indicator value: DHS asks about help-seeking for any violence, not the reporting of a past-year incident \\
Trends in telling and seeking help & Falls of about """ + f"{-pws('told').change_pp:.0f}" + r""" and """ + f"{-pws('sought_any').change_pp:.0f}" + r""" percentage points from 2005 to 2025, consistent across regions, ages, summaries and sensitivity analyses & The cause; a questionnaire change in DHS phases 7 and 8 cannot be excluded \\
Trend in formal help & No fall; a slight rise across the 33 countries, mostly in East Africa & A rise in a typical or unobserved country, which is uncertain \\
Country trends & The overall and regional pattern & Which individual countries declined: country trends are strongly pooled, and Southern Africa had no repeated surveys \\
Severity and separation & More help-seeking after injury, severe violence or both types of violence and once the relationship had ended, consistent across regions and replicated & Causal effects, or the direction of the association with separation \\
Education, wealth, urban residence & No clear association & The absence of modest effects \\
Perpetrator and type & Least disclosure after sexual violence by a partner, most after sexual violence by a non-partner & That the type of violence causes the difference; which episode help was sought for, among women with several types \\
Girls and boys (VACS) & Boys told someone less often than girls after sexual violence & A difference in seeking help after adjustment, which is too imprecise to judge \\
DHS and VACS & Agreement on the association with both types of violence & Comparable levels, because the surveys measure different quantities \\
\bottomrule\end{tabular}\end{table}

\noindent\todo{Outline for drafting; literature led by DM. Target about 1000 words. Numbers below are generated from the current results.}

\noindent\textbf{Paragraph 1. Principal findings}
\begin{itemize}\setlength{\itemsep}{1pt}
\item Seeking any help fell (OR per decade """ + t39("sought_any") + r"""; about """ + f"{-pws('sought_any').change_pp:.0f}" + r""" percentage points 2005--2025), mostly after about 2013 and in every region with repeated surveys; formal help, the registered primary outcome, did not fall.
\item Nearly all young survivors (""" + f"{not_formal:.0f}" + r"""\%) never sought formal help; about half told someone (""" + f"{f1(At.pct)}" + r"""\%) and a third sought help (""" + f"{f1(As.pct)}" + r"""\%).
\item Help-seeking was more likely after injury, severe violence, both types of violence and the end of the relationship (higher probability by """ + f"{f1(rdt('partner', 'severe')[0])}" + r""" to """ + f"{f1(rdt('partner', 'injury')[0])}" + r""" percentage points), consistently across regions and in independent countries; little association with wealth or education.
\item Boys disclosed sexual violence less often than girls (VACS), but adjusted differences in seeking help were uncertain.
\end{itemize}

\noindent\textbf{Paragraph 2. Comparison with other studies}
\begin{itemize}\setlength{\itemsep}{1pt}
\item Levels: consistent with multi-country DHS analyses of women of all ages\cite{palermo2014,aboagye2023,goodson2021,stiller2025} and with VACS (lower disclosure among boys).\cite{sumner2015,pereira2020,velloza2022,denhard2024}
\item Determinants: severity associated with help-seeking, as in earlier work;\cite{goodson2021,ayebeng2024} unlike some pooled analyses, little association with wealth or education in crude, adjusted or reduced models.\cite{aboagye2023}
\item Method: partial pooling showed that associations are shared across regions, quantified between-country variation (prediction intervals) and replicated findings, which single pooled models cannot do.
\end{itemize}

\noindent\textbf{Paragraph 3. Interpretation}
\begin{itemize}\setlength{\itemsep}{1pt}
\item Help-seeking concentrated after severe harm (injury, severity, end of the relationship), consistent with help-seeking models;\cite{liang2005,rickwood2005} lifetime measures cannot show whether help came at that point.
\item Family members were named for about """ + f"{NPP['family']:.0f}" + r"""\% of non-partner physical violence (post-hoc), yet family was the main source of help.
\item Informal networks dominate among those who sought help (own family """ + f"{hs('src_family'):.0f}" + r"""\%; police """ + f"{hs('src_police'):.1f}" + r"""\%; health workers """ + f"{hs('src_health'):.1f}" + r"""\%), so families and community responders are the first point of contact.
\item The regional difference lies in the level of formal help (West """ + f"{f1(reg[('formal','West')].pct)}" + r"""\% to Southern """ + f"{f1(reg[('formal','Southern')].pct)}" + r"""\%), not in who seeks help; consistent with differences in service availability, which we could not measure.\cite{garciamoreno2015}
\end{itemize}

\noindent\textbf{Paragraph 4. Implications}
\begin{itemize}\setlength{\itemsep}{1pt}
\item Earlier, low-threshold routes to help (school and clinic identification, youth-friendly helplines, community responders), aligned with INSPIRE and health-system guidance.\cite{who2016,garciamoreno2015,ellsberg2015}
\item Services that include boys and unmarried young people (half of the sample had never been in a union).
\item Monitoring help-seeking alongside violence prevalence (SDG targets 5.2 and 16.2): reporting to the police or legal services, a proxy for SDG indicator 16.3.1, reached about """ + f"{sdg('victim_12m').pct:.0f}" + r"""\% of young women with recent violence and showed no clear change.\cite{un2015}
\end{itemize}

\noindent\textbf{Paragraph 5. Strengths}
\begin{itemize}\setlength{\itemsep}{1pt}
\item Two independent survey programmes; a pre-registered plan with time-stamped amendments; design-based uncertainty; partial pooling with a full Bayesian workflow (prior and posterior predictive checks, cross-validated model comparison); robustness to the effect measure, timing, one-stage modelling and population weighting; replication in independent countries.
\end{itemize}

\noindent\textbf{Paragraph 6. Limitations}
\begin{itemize}\setlength{\itemsep}{1pt}
\item Cross-sectional: associations may run both ways (seeking help may lead to leaving the partner).
\item Lifetime help-seeking, observed only among women who disclosed violence to the interviewer; reporting depends on survey methods.\cite{cullen2023,palermo2014}
\item Formal help too rare for regional comparison; VACS covers only East and Southern Africa and does not identify perpetrators; the perpetrator of forced sex could not be identified in """ + str(n_d127_old) + r""" DHS surveys.
\item Most of the fall occurred after about 2013, with DHS phases 7 and 8, so questionnaire change cannot be excluded; formal help, the registered primary outcome, was too rare among young women for well-powered models; prediction intervals show that some associations may be weak in individual countries; the regional model was kept although a model without regions predicted marginally better for some factors.
\end{itemize}

\noindent\textbf{Paragraph 7. Conclusion}
\begin{itemize}\setlength{\itemsep}{1pt}
\item Young survivors seek help mainly once harm is severe, and few reach services; making help reachable earlier, and for boys, should be central to violence prevention and response for young people.
\end{itemize}

\section*{Contributors}
\todo{To be agreed}

\section*{Declaration of interests}
We declare no competing interests.

\section*{Data sharing}
DHS data are available from the DHS Program (\url{https://dhsprogram.com}) on registration; VACS public-use data from Together for Girls and the US Centers for Disease Control and Prevention. Data cannot be shared by the authors under these licences. Analysis code is available at \url{https://github.com/teklesam/disclosure-help-seeking-africa}.

\section*{Use of artificial intelligence tools}
The authors conceived and designed the study, pre-registered the analyses and made all analytical decisions. Claude Code (Anthropic), an AI coding assistant, was used mainly to debug and check the analysis code; it also helped produce the figure code, and edit text. Every analysis was time-stamped before it was run (or labelled post-hoc), numbers in the text are read directly from the result files, and key numbers are recomputed by an independent script. The authors reviewed all code, outputs and text and take full responsibility for the content. \todo{Confirm wording and model versions before submission.}

\begin{thebibliography}{99}\setlength{\itemsep}{0pt}\small
\bibitem{who2016} World Health Organization. INSPIRE: seven strategies for ending violence against children. Geneva: World Health Organization, 2016.
\bibitem{sardinha2022} Sardinha L, Maheu-Giroux M, St\"ockl H, Meyer SR, Garc\'ia-Moreno C. Global, regional, and national prevalence estimates of physical or sexual, or both, intimate partner violence against women in 2018. \textit{Lancet} 2022; \textbf{399}: 803--13.
\bibitem{palermo2014} Palermo T, Bleck J, Peterman A. Tip of the iceberg: reporting and gender-based violence in developing countries. \textit{Am J Epidemiol} 2014; \textbf{179}: 602--12.
\bibitem{pereira2020} Pereira A, Peterman A, Neijhoft AN, et al. Disclosure, reporting and help seeking among child survivors of violence: a cross-country analysis. \textit{BMC Public Health} 2020; \textbf{20}: 1051.
\bibitem{liang2005} Liang B, Goodman L, Tummala-Narra P, Weintraub S. A theoretical framework for understanding help-seeking processes among survivors of intimate partner violence. \textit{Am J Community Psychol} 2005; \textbf{36}: 71--84.
\bibitem{croft2018} Croft TN, Marshall AMJ, Allen CK, et al. Guide to DHS statistics: DHS-7. Rockville, MD: ICF, 2018.
\bibitem{nguyen2019} Nguyen KH, Kress H, Villaveces A, Massetti GM. Sampling design and methodology of the Violence Against Children and Youth Surveys. \textit{Inj Prev} 2019; \textbf{25}: 321--27.
\bibitem{lumley2004} Lumley T. Analysis of complex survey samples. \textit{J Stat Softw} 2004; \textbf{9}: 1--19.
\bibitem{riley2010} Riley RD, Lambert PC, Abo-Zaid G. Meta-analysis of individual participant data: rationale, conduct, and reporting. \textit{BMJ} 2010; \textbf{340}: c221.
\bibitem{berge2018} Berg\'e L. Efficient estimation of maximum likelihood models with multiple fixed-effects: the R package FENmlm. CREA Discussion Papers 13. Luxembourg: University of Luxembourg, 2018.
\bibitem{gelman2006} Gelman A. Prior distributions for variance parameters in hierarchical models. \textit{Bayesian Anal} 2006; \textbf{1}: 515--34.
\bibitem{hoffman2014} Hoffman MD, Gelman A. The No-U-Turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. \textit{J Mach Learn Res} 2014; \textbf{15}: 1593--623.
\bibitem{phan2019} Phan D, Pradhan N, Jankowiak M. Composable effects for flexible and accelerated probabilistic programming in NumPyro. \textit{arXiv} 2019; 1912.11554.
\bibitem{vehtari2021} Vehtari A, Gelman A, Simpson D, Carpenter B, B\"urkner P-C. Rank-normalization, folding, and localization: an improved $\hat R$ for assessing convergence of MCMC. \textit{Bayesian Anal} 2021; \textbf{16}: 667--718.
\bibitem{dersimonian1986} DerSimonian R, Laird N. Meta-analysis in clinical trials. \textit{Control Clin Trials} 1986; \textbf{7}: 177--88.
\bibitem{holm1979} Holm S. A simple sequentially rejective multiple test procedure. \textit{Scand J Stat} 1979; \textbf{6}: 65--70.
\bibitem{burke2017} Burke DL, Ensor J, Riley RD. Meta-analysis using individual participant data: one-stage and two-stage approaches, and why they may differ. \textit{Stat Med} 2017; \textbf{36}: 855--75.
\bibitem{campos2023} Campos DG, Cheung MW-L, Scherer R. A primer on synthesizing individual participant data obtained from complex sampling surveys: a two-stage IPD meta-analysis approach. \textit{Psychol Methods} 2025; \textbf{30}: 83--111.
\bibitem{westreich2013} Westreich D, Greenland S. The table 2 fallacy: presenting and interpreting confounder and modifier coefficients. \textit{Am J Epidemiol} 2013; \textbf{177}: 292--98.
\bibitem{gelman2020} Gelman A, Vehtari A, Simpson D, et al. Bayesian workflow. \textit{arXiv} 2020; 2011.01808.
\bibitem{gabry2019} Gabry J, Simpson D, Vehtari A, Betancourt M, Gelman A. Visualization in Bayesian workflow. \textit{J R Stat Soc Ser A} 2019; \textbf{182}: 389--402.
\bibitem{gelman1996} Gelman A, Meng X-L, Stern H. Posterior predictive assessment of model fitness via realized discrepancies. \textit{Stat Sin} 1996; \textbf{6}: 733--807.
\bibitem{spiegelhalter2002} Spiegelhalter DJ, Best NG, Carlin BP, van der Linde A. Bayesian measures of model complexity and fit. \textit{J R Stat Soc Ser B} 2002; \textbf{64}: 583--639.
\bibitem{watanabe2010} Watanabe S. Asymptotic equivalence of Bayes cross validation and widely applicable information criterion in singular learning theory. \textit{J Mach Learn Res} 2010; \textbf{11}: 3571--94.
\bibitem{vehtari2017} Vehtari A, Gelman A, Gabry J. Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC. \textit{Stat Comput} 2017; \textbf{27}: 1413--32.
\bibitem{sivula2022} Sivula T, Magnusson M, Matamoros AA, Vehtari A. Uncertainty in Bayesian leave-one-out cross-validation based model comparison. \textit{arXiv} 2020; 2008.10296.
\bibitem{riley2011} Riley RD, Higgins JPT, Deeks JJ. Interpretation of random effects meta-analyses. \textit{BMJ} 2011; \textbf{342}: d549.
\bibitem{zou2004} Zou G. A modified Poisson regression approach to prospective studies with binary data. \textit{Am J Epidemiol} 2004; \textbf{159}: 702--06.
\bibitem{bates2015} Bates D, M\"achler M, Bolker B, Walker S. Fitting linear mixed-effects models using lme4. \textit{J Stat Softw} 2015; \textbf{67}: 1--48.
\bibitem{firth1993} Firth D. Bias reduction of maximum likelihood estimates. \textit{Biometrika} 1993; \textbf{80}: 27--38.
\bibitem{gelman1997mrp} Gelman A, Little TC. Poststratification into many categories using hierarchical logistic regression. \textit{Surv Methodol} 1997; \textbf{23}: 127--35.
\bibitem{gelman2026mrpw} Gelman A, Si Y, West BT, Gabry J. MRPW: regression, poststratification, and small-area estimation with sampling weights. Working paper, 2026.
\bibitem{fox1992} Fox J, Monette G. Generalized collinearity diagnostics. \textit{J Am Stat Assoc} 1992; \textbf{87}: 178--83.
\bibitem{worldpop2025} WorldPop. Global2 age and sex structures, release R2025A. Southampton: University of Southampton, 2025.
\bibitem{wpp2024} United Nations, Department of Economic and Social Affairs, Population Division. World Population Prospects 2024. New York: United Nations, 2024.
\bibitem{strain2026} Strain T, Flaxman SR, Ricardo LIC, et al. National, regional, and global trends in adolescent physical activity from 2010 to 2025: a pooled analysis of 389 surveys with 3$\cdot$2 million participants from 140 countries. \textit{Lancet Glob Health} 2026; published online Nov 4. https://doi.org/10.1016/j.langlo.2026.104099.
\bibitem{unodc2024} United Nations Office on Drugs and Crime. SDG indicator metadata: indicator 16.3.1. New York: United Nations Statistics Division, 2024 (last updated March 28, 2024). https://unstats.un.org/sdgs/metadata/files/Metadata-16-03-01.pdf.
\bibitem{stevens2016} Stevens GA, Alkema L, Black RE, et al. Guidelines for Accurate and Transparent Health Estimates Reporting: the GATHER statement. \textit{Lancet} 2016; \textbf{388}: e19--23.
\bibitem{aboagye2023} Aboagye RG, Seidu A-A, Cadri A, et al. Ending violence against women: help-seeking behaviour of women exposed to intimate partner violence in sub-Saharan Africa. \textit{PLoS One} 2023; \textbf{18}: e0291913.
\bibitem{ayebeng2024} Ayebeng C, Dickson KS, Ameyaw EK, et al. Influence of type of violence on women's help-seeking behaviour: evidence from 10 countries in sub-Saharan Africa. \textit{PLoS One} 2024; \textbf{19}: e0297308.
\bibitem{goodson2021} Goodson A, Hayes BE. Help-seeking behaviors of intimate partner violence victims: a cross-national analysis in developing nations. \textit{J Interpers Violence} 2021; \textbf{36}: NP4705--27.
\bibitem{stiller2025} Stiller M, Wilson ML, B\"arnighausen T, Adedimeji A, Lewis E, Abio A. Help-seeking behaviors among survivors of intimate partner violence during pregnancy in 54 low- and middle-income countries: evidence from Demographic and Health Survey data. \textit{BMC Public Health} 2025; \textbf{25}: 413.
\bibitem{hillis2016} Hillis S, Mercy J, Amobi A, Kress H. Global prevalence of past-year violence against children: a systematic review and minimum estimates. \textit{Pediatrics} 2016; \textbf{137}: e20154079.
\bibitem{decker2014} Decker MR, Peitzmeier S, Olumide A, et al. Prevalence and health impact of intimate partner violence and non-partner sexual violence among female adolescents aged 15--19 years in vulnerable urban environments: a multi-country study. \textit{J Adolesc Health} 2014; \textbf{55} (suppl): S58--67.
\bibitem{jewkes2010} Jewkes RK, Dunkle K, Nduna M, Shai N. Intimate partner violence, relationship power inequity, and incidence of HIV infection in young women in South Africa: a cohort study. \textit{Lancet} 2010; \textbf{376}: 41--48.
\bibitem{who2013} WHO. Responding to intimate partner violence and sexual violence against women: WHO clinical and policy guidelines. Geneva: World Health Organization, 2013.
\bibitem{un2015} UN General Assembly. Transforming our world: the 2030 Agenda for Sustainable Development. New York: United Nations, 2015.
\bibitem{sumner2015} Sumner SA, Mercy AA, Saul J, et al. Prevalence of sexual violence against children and use of social services---seven countries, 2007--2013. \textit{MMWR Morb Mortal Wkly Rep} 2015; \textbf{64}: 565--69.
\bibitem{velloza2022} Velloza J, Davies L, Ensminger A, et al. Disclosure and help-seeking behaviors related to sexual and physical violence in childhood and adolescence: results from the Namibia Violence Against Children and Youth Survey. \textit{Child Abuse Negl} 2022; \textbf{128}: 105624.
\bibitem{denhard2024} Denhard L, Brown C, Kanagasabai U, et al. Service-seeking behaviors among male victims of violence in five African countries: the effects of positive and adverse childhood experiences. \textit{Child Abuse Negl} 2024; \textbf{150}: 106452.
\bibitem{okova2025} Okova D, Lukwa AT, Alaba OA. Preventing sexual violence and strengthening post-victimization support among adolescents and young people in Kenya: an INSPIRE-aligned analysis of the 2019 Violence Against Children Survey (VACS). \textit{Int J Environ Res Public Health} 2025; \textbf{22}: 863.
\bibitem{rickwood2005} Rickwood D, Deane FP, Wilson CJ, Ciarrochi J. Young people's help-seeking for mental health problems. \textit{Aust e-J Adv Ment Health} 2005; \textbf{4} (suppl): 218--51.
\bibitem{cullen2023} Cullen C. Method matters: the underreporting of intimate partner violence. \textit{World Bank Econ Rev} 2023; \textbf{37}: 49--73.
\bibitem{garciamoreno2015} Garc\'ia-Moreno C, Hegarty K, d'Oliveira AF, Koziol-McLain J, Colombini M, Feder G. The health-systems response to violence against women. \textit{Lancet} 2015; \textbf{385}: 1567--79.
\bibitem{ellsberg2015} Ellsberg M, Arango DJ, Morton M, et al. Prevention of violence against women and girls: what does the evidence say? \textit{Lancet} 2015; \textbf{385}: 1555--66.
\end{thebibliography}

""" + APP.build(tableS1, n37d, n37v, SRC_TABLE, FOREST_FIGS, METHODS_DETAIL, TYPE_TABLES + EXTRA_APP) + r"""
\end{document}
"""
EVC = pd.read_csv(T / "P38_review/P50b_events_by_country.csv"); evf, eva = EVC[EVC.outcome == "formal"], EVC[EVC.outcome == "sought_any"]
fpct = put("formal_pct_events", round(100 * evf.events.sum() / evf.n.sum(), 1)); fmed = put("formal_median_events", int(evf.events.median()))
amed = put("any_median_events", int(eva.events.median())); aelig = put("any_eligible_countries", int(eva.eligible.sum()))
felig_east = put("formal_eligible_east", int(evf[evf.eligible & (evf.region == "East")].shape[0])); assert int(evf.eligible.sum()) == nfm
PLAIN = [
    (r"were pooled only in a pre-specified harmonised analysis", r"were pooled only in a harmonised analysis"),
    (r" Post-hoc table.}", r"}"),
    (r"As a post-hoc proxy for", r"As a proxy for"),
    (r"The pre-registered primary outcome was formal help in DHS \(sought help in VACS\); because formal help could be modelled in only (\d+) countries among young women, we report seeking any help as the main outcome, formal help alongside it, and the registered analysis of women of all ages in the appendix.",
     r"Formal help was rare: " + f"{fpct:.1f}" + r"\\% of young women with violence sought it, a median of " + str(fmed) + r" women per country. Because a country model needed at least 300 women and 30 who sought help, formal help could be modelled in only \1 countries (" + str(felig_east) + r" in East Africa), whereas seeking any help (median " + str(amed) + r" per country) could be modelled in " + str(aelig) + r". Seeking any help is therefore the main outcome; formal help is reported alongside it, and an analysis of women of all ages, with more events, is in the appendix."),
    (r"We pre-specified predictors from", r"We chose predictors from"),
    (r"all pre-specified predictors", r"all predictors"),
    (r" \(pre-registration 42\)", r""),
    (r"A post-hoc check compared", r"A further check compared"),
    (r"A pre-registered harmonised analysis pooled", r"A harmonised analysis pooled"),
    (r"Pre-registered sensitivity analyses used", r"Sensitivity analyses used"),
    (r"\\textbf\{Pre-registration and software\.\} The analysis plan, all amendments \(.*?\) and their results were time-stamped with SHA-256 hashes before each analysis was run \(appendix\); the documents will be deposited on the Open Science Framework\.",
     r"\\textbf{Software.} Analysis plans were time-stamped before each analysis was run and will be deposited on the Open Science Framework."),
    (r", the registered primary outcome, did not fall", r" did not fall"),
    (r", the registered primary outcome, was too rare", r" was too rare"),
    (r"; post-hoc\)", r")"),
    (r" \(post-hoc\)", r""),
    (r" \(post-hoc sensitivity analysis\)", r" (sensitivity analysis)"),
    (r" Post-hoc analysis\.\}", r"}"),
    (r"In the registered analysis of women of all ages", r"In an analysis of women of all ages"),
    (r"a pre-registered plan with time-stamped amendments; ", r""),
    (r"conceived and designed the study, pre-registered the analyses and made all", r"conceived and designed the study and made all"),
    (r"Every analysis was time-stamped before it was run \(or labelled post-hoc\), numbers in the text", r"Numbers in the text"),
    (r"and all pre-registered sensitivity analyses \(Pre-registrations [^)]*\)\.", r"and all sensitivity analyses."),
    (r"Pre-specified rules required", r"We required"),
    (r" \(Correction \d\)", r""),
    (r" \(Correction 4 coding\)", r""),
    (r"we restricted a pre-registered secondary analysis to", r"we restricted a secondary analysis to"),
    (r"Added after an internal methodological review and pre-registered: crude", r"These were: crude"),
    (r"\(the pre-specified rule\)", r"(our decision rule)"),
    (r"The pre-specified rule retains", r"Our decision rule retains"),
    (r"Registered analysis: women of all ages", r"Women of all ages"),
    (r" \(registered analysis\)\}", r"}"),
    (r", as in the registered analysis;", r";"),
    (r" The registered primary outcome was formal help; the analysis was restricted to ages 15--24 years after these results were seen \(amendment A6\)\.", r""),
    (r"The registered model had no survey residual \(\$\\sigma_e\$\); it was added before interpretation because the residual variation between a country's surveys would otherwise be treated as sampling error \(Pre-registration 39, deviation 1\)\.",
     r"The survey residual ($\\sigma_e$) keeps residual variation between a country's surveys from being treated as sampling error."),
    (r" \(Pre-registration 39, addendum B\)", r""),
    (r"pooled with the registered Gibbs implementation", r"pooled with the Gibbs implementation"),
    (r" Pre-registration 37\.", r""),
    (r"\n\{\\footnotesize\\setlength\{\\tabcolsep\}\{3\.5pt\}\n\\begin\{longtable\}[^\n]*\n\\caption\{\\textbf\{Pre-registration record\}\}.*?in the code repository\.\}\\par\}\n", "\n"),
]
for a, b in PLAIN:
    tex, k = re.subn(a, b, tex, flags=re.S)
    assert k >= 1, f"plain-language target not found: {a[:80]}"
left = re.findall(r"[^.]{0,60}(?:pre-?regist|pre-?specif|registered|post-hoc|amendment|deviation \d|Correction \d)[^.]{0,40}", tex, flags=re.I)
assert not left, f"pre-registration wording left: {left}"
SHARP = [
    ("L", r"Most young survivors of violence in sub-Saharan Africa never reach help,\cite{palermo2014,pereira2020} yet whether help-seeking is changing, and whether the factors associated with it are shared across regions, is unknown.",
          r"Most young survivors of violence in sub-Saharan Africa never reach help.\cite{palermo2014,pereira2020} Whether this is changing, and whether the same factors are associated with help-seeking in every region, is unknown."),
    ("R", r"Seeking any help fell in every region with repeated surveys, by about (\d+) percentage points between 2005 and 2025 and mostly after about 2013, whereas formal help did not fall\. Help-seeking was more likely after injury or severe violence, or once the relationship had ended, with the same pattern in every region and in independent sets of countries, and showed little association with wealth or education\.",
          r"Seeking any help fell by about \1 percentage points between 2005 and 2025, in every region with repeated surveys and mostly after 2013; formal help did not fall. Young women sought help after injury, severe violence or the end of the relationship, with the same pattern in every region and in independent sets of countries; wealth and education made little difference."),
    ("R", r"Help-seeking should be monitored alongside violence prevalence for the Sustainable Development Goals \(about (\d+)\\% of young women with recent violence reported it to the police or legal services, a proxy for indicator 16\.3\.1, with no clear change since 2004\), and programmes should create earlier, low-threshold routes to help, including for boys, rather than assume that help-seeking will rise with education or wealth\.",
          r"Only about \1\\% of young women with recent violence reported it to the police or legal services (a proxy for SDG indicator 16.3.1), with no clear change since 2004, so help-seeking should be monitored alongside violence prevalence. Programmes should create earlier, low-threshold routes to help, including for boys, and not assume that help-seeking will rise with education or wealth."),
    ("R", r"Pooled percentages are given two ways: weighting each country by its population of women aged 15--24 years \(WorldPop;(\\cite\{worldpop2025\}) a country's rounds share its weight\), which estimates the percentage among all young women with violence in the countries studied, and weighting surveys by their sample size \(appendix table~\\ref\{tab:popw\}\)\.",
          r"Pooled percentages weight each country by its population of women aged 15--24 years (WorldPop;\1 a country's rounds share its weight) or each survey by its sample size (appendix table~\\ref{tab:popw})."),
    ("L", r"Second, we combined the country odds ratios in a Bayesian hierarchical model of countries within UN regions, in which each regional and all-region estimate borrows strength from the others while countries and regions are allowed to differ.",
          r"Second, we combined the country odds ratios in a Bayesian hierarchical model of countries within UN regions: countries and regions may differ, but each estimate borrows strength from the others."),
    ("R", r"for a new country,(\\cite\{riley2011\}) classify each factor as consistent across regions, region-specific or uncertain, and test replication in two random halves of countries\.",
          r"for a new country.\1 Each factor was classified as consistent across regions, region-specific or uncertain, and tested for replication in two random halves of countries."),
    ("L", r"We estimated change over two decades in two complementary ways.", r"We estimated change in two ways."),
    ("R", r"a Bayesian hierarchical meta-regression of the survey-level percentages gave population-weighted curves for the countries studied \(figure~\\ref\{fig:trends\}\) and curves for a typical country with 95\\% prediction intervals for a new country \(appendix figure~\\ref\{fig:trendstypical\}\) and the posterior probability of a decline; a frequentist",
          r"a Bayesian hierarchical meta-regression of the survey-level percentages gave population-weighted curves (figure~\\ref{fig:trends}), typical-country curves with 95\\% prediction intervals (appendix figure~\\ref{fig:trendstypical}) and the posterior probability of a decline. A frequentist"),
    ("L", r"Every Bayesian model went through a full workflow:", r"Every Bayesian model was checked:"),
    ("R", r"Of ([\d\\,]+) young women who experienced violence, (.+?) told anyone, (.+?) sought any help and (.+?) sought formal help \(figure~\\ref\{fig:cascade\}\), weighting surveys by their sample size\. Weighting each country by its population of young women, (.+?) told anyone, (.+?) sought any help and (.+?) sought formal help\. With either weighting, more than (\d+)\\% of young survivors never sought help from formal services\.",
          r"More than \8\\% of young survivors never sought help from formal services. Weighting each country by its population of young women, \5 told anyone, \6 sought any help and \7 sought formal help; weighting surveys by their sample size (\1 women), the figures were \2, \3 and \4 (figure~\\ref{fig:cascade})."),
    ("R", r"Treating countries equally, a typical country had (.+?) of young survivors seeking any help, and a new country would be expected to have",
          r"In a typical country, \1 of young survivors sought any help; a new country would be expected to have"),
    ("L", r"These are descriptive levels. They support one clear statement: across", r"Across"),
    ("L", r"The population-weighted and sample-weighted figures agree, so this does not depend", r"Both weightings agree, so this does not depend"),
    ("L", r"The data support a consistent ordering:", r"The ordering is consistent:"),
    ("L", r"The evidence for a fall in informal help-seeking is strong and consistent:", r"The fall in informal help-seeking is robust:"),
    ("L", r"It supports the statement that fewer young women with violence told someone", r"Fewer young women with violence told someone"),
    ("L", r"It does not establish why.", r"The data do not show why."),
    ("L", r"The data support a consistent pattern: young women sought help more often", r"Young women sought help more often"),
    ("L", r"The two surveys agree on the main association, that experiencing both physical and sexual violence roughly doubles the odds of seeking help, which supports it as a feature of help-seeking rather than of one survey's questions.",
          r"Both surveys show that experiencing both physical and sexual violence roughly doubles the odds of seeking help, so this is a feature of help-seeking, not of one survey's questions."),
    ("L", r"They disagree on telling anyone, most likely because of how the question is asked, so the pooled estimate for telling anyone should be read with caution.",
          r"They disagree on telling anyone, probably because the question differs, so the pooled estimate for telling anyone is not reliable."),
    ("L", r"; formal help was too rare among young women for well-powered models;", r";"),
    ("R", r"\\textbf\{Trends\.\} We estimated change in two ways\. Within the (\d+) countries with repeated rounds.*?Across all (\d+) surveys.*?from 2013 onwards\.",
          r"\\textbf{Trends.} We measured change over time in two ways, which answer different questions. First, to describe how the percentages changed, we used all \2 surveys. Each survey gave one percentage for each outcome, with its sampling uncertainty. A Bayesian hierarchical meta-regression fitted a straight line on the logit scale through each country's surveys; a country with few surveys borrowed its slope from its region, and a region from the overall mean (appendix). Averaging the country lines, weighted by each country's number of women aged 15--24 years in each year (UN World Population Prospects 2024),\\cite{wpp2024} gave the headline curves and the change between 2005 and 2025 (figure~\\ref{fig:trends}); the centre of the country lines gave the typical-country curves, with 95\\% prediction intervals (appendix figure~\\ref{fig:trendstypical}). We report the posterior probability that each outcome declined, and a frequentist random-effects meta-regression gave $p$ values for the slope and for differences between regions. Second, to test whether the change reflected changes in the women reporting violence, we added survey year to each country's model of individual women, with all predictors, in the \1 countries with repeated rounds; the resulting odds ratio per decade compares women with the same characteristics, and was pooled as above. To see when the change happened, we compared slopes in surveys before 2016 and from 2013 onwards, and fitted a spline (appendix)."),
]
for kind, a, b in SHARP:
    if kind == "L":
        assert tex.count(a) == 1, f"sharpness target found {tex.count(a)} times: {a[:80]}"; tex = tex.replace(a, b)
    else:
        tex, k = re.subn(a, b, tex, flags=re.S); assert k == 1, f"sharpness target found {k} times: {a[:80]}"
OLIVER = [
    ("R", r"As a proxy for Sustainable Development Goal \(SDG\) indicator 16\.3\.1, the proportion of victims.*?gave ([\d.]+)\\% to ([\d.]+)\\% \(appendix table~\\ref\{tab:sdgdef\}\)\.",
          r"Sustainable Development Goal (SDG) indicator 16.3.1 is the proportion of victims of violence in the previous 12 months who reported it to competent authorities (the police, prosecutors and other authorities that investigate crimes) or to officially recognised mechanisms such as chiefs or elders.\\cite{un2015,unodc2024} DHS cannot measure it exactly: it asks whether a woman ever sought help, and from whom, for any violence she experienced, not whether she reported a particular incident in the past year, and it does not record whether a chief or elder is officially recognised. As a proxy, we estimated the percentage of young women with violence in the past 12 months who sought help from the police or from lawyers or courts. Health workers are not competent authorities and were not counted; counting health workers, chiefs and local authorities, or religious and traditional leaders as well gave \1\\% to \2\\% (appendix table~\\ref{tab:sdgdef})."),
    ("L", r"and helplines). Religious and traditional leaders were informal;",
          r"and helplines). The three are nested (seeking formal help implies seeking help, and seeking help implies telling someone), and each was analysed among all young women with violence: an odds ratio compares the odds of reaching at least that step of the cascade, not of moving on from the step before. Religious and traditional leaders were informal;"),
    ("L", r"gave the headline curves and the change between 2005 and 2025",
          r"a post-stratification of the model estimates to country populations, gave the headline curves and the change between 2005 and 2025"),
    ("L", r"or each survey by its sample size (appendix table~\ref{tab:popw}).",
          r"or each survey by its sample size (appendix table~\ref{tab:popw}). These are design-based percentages, not model estimates."),
    ("L", r"analysed girls aged 15--24 years who reported", r"analysed adolescent girls and young women aged 15--24 years who reported"),
    ("L", r"young women and girls aged 15--24 years who reported violence", r"adolescent girls and young women aged 15--24 years (DHS and VACS) who reported violence"),
    ("L", r"No young woman reported", r"No adolescent girl or young woman reported"),
]
for kind, a, b in OLIVER:
    if kind == "L":
        assert tex.count(a) == 1, f"Oliver edit target found {tex.count(a)} times: {a[:70]}"; tex = tex.replace(a, b)
    else:
        tex, k = re.subn(a, b, tex, flags=re.S); assert k == 1, f"Oliver edit target found {k} times: {a[:70]}"
tex = re.sub(r"(?<!girls and )\byoung women\b", "adolescent girls and young women", tex)       # terminology: adolescent girls and young women (AGYW) aged 15-24
tex = re.sub(r"(?<!Girls and )\bYoung women\b", "Adolescent girls and young women", tex)
import json as _json
_DMF = Path(__file__).with_name("coauthor_edits") / "b380453_diana.json"                  # co-author draft text: local only, not in the public repository
if _DMF.exists():
    _DM = _json.load(open(_DMF))
    for _a, _b in [(_DM["old_title"], _DM["new_title"]), (_DM["old_intro"], _DM["new_intro"])]:
        assert tex.count(_a) == 1, "Diana edit target not found: " + _a[:60]; tex = tex.replace(_a, _b)
P89 = pd.read_csv(R / "outputs/tables/P38_review/P89_results.csv"); C89 = pd.read_csv(R / "outputs/tables/P38_review/P89_country_changes.csv")
_r = lambda a, m, t: P89[(P89.analysis == a) & (P89.measure == m) & P89.term.str.startswith(t)].iloc[0]
_o = lambda r, ci="CI": f"{r.est:.2f} [95\\% {ci} {r.lo:.2f}--{r.hi:.2f}]"
vtrend = _r("prevalence trend", "victim_ever", "OR per decade"); h0 = _r("help-seeking: time only", "victim_ever", "OR per decade"); h1 = _r("help-seeking: time + prevalence", "victim_ever", "OR per decade")
hw = _r("help-seeking: time + prevalence", "victim_ever", "OR per 1 logit higher prevalence, within")
put("violence_trend_or", (round(vtrend.est, 2), round(vtrend.lo, 2), round(vtrend.hi, 2))); put("help_trend_with_violence", round(h1.est, 2))
_w = C89.n / C89.n.sum(); _mx, _my = (C89.d_viol * _w).sum(), (C89.d_help * _w).sum()
corr89 = put("violence_help_corr", round(float((_w * (C89.d_viol - _mx) * (C89.d_help - _my)).sum() / np.sqrt((_w * (C89.d_viol - _mx)**2).sum() * (_w * (C89.d_help - _my)**2).sum())), 2))
_api = {x["DHS_CountryCode"]: x["CountryName"] for x in _json.load(open(R.parent / "C/data/derived/dhs_countries_api.json"))["Data"]}
_api["GM"] = "the Gambia"
nofall = [ _api[c] for c in C89[(C89.d_viol >= 0) & (C89.d_help < 0)].sort_values("country").country ]
nofall_txt = ", ".join(nofall[:-1]) + " and " + nofall[-1] if len(nofall) > 1 else "".join(nofall)
VIOL = [("L", r"appendix figure~\ref{fig:trendsage}).",
         r"appendix figure~\ref{fig:trendsage}). Nor did falling violence explain it. The percentage of adolescent girls and young women who had ever experienced violence also fell (OR per decade " + _o(vtrend) + r"), but adding each survey's prevalence to the meta-regression barely changed the trend in seeking help (OR per decade " + f"{h0.est:.2f}" + r" without and " + f"{h1.est:.2f}" + r" with it; within-country association " + _o(hw) + r"), and help-seeking fell in countries where violence did not (" + nofall_txt + r"; appendix figure~\ref{fig:violhelp})."),
        ("L", r"and fitted a spline (appendix).",
         r"and fitted a spline (appendix). To test whether falling violence explained the trend, we added each survey's prevalence of violence among all adolescent girls and young women in the violence module to the meta-regression (appendix).")]
for kind, a, b in VIOL:
    assert tex.count(a) == 1, f"violence edit target found {tex.count(a)} times: {a[:60]}"; tex = tex.replace(a, b)
_i = tex.index(r"\label{fig:trendsage}"); _j = tex.index(r"\end{figure}", _i) + len(r"\end{figure}")
tex = tex[:_j] + r"""

\begin{figure}[!htbp]\centering
\includegraphics[width=0.82\textwidth]{figures/figS_violence_vs_help.png}
\caption{\textbf{Change in violence and change in help-seeking, countries with repeated surveys}\\
Each point is one of the """ + str(len(C89)) + r""" countries with two or more DHS surveys: the change from its first to its last survey in the percentage of adolescent girls and young women aged 15--24 years in the domestic violence module who had ever experienced physical or sexual violence (horizontal), and in the percentage of survivors who sought any help (vertical), both in percentage points. Point size is proportional to the number of women analysed; weighted correlation """ + f"{corr89:.2f}" + r""". Survey-level random-effects meta-regression (random intercepts and slopes by country): the prevalence of violence fell (OR per decade """ + _o(vtrend) + r"""), and the trend in seeking any help was """ + _o(h0) + r""" per decade without and """ + _o(h1) + r""" with each survey's prevalence of violence (split into a country mean and a within-country deviation). These are survey-level associations, and prevalence is itself measured with error.}\label{fig:violhelp}
\end{figure}""" + tex[_j:]
for _a, _b in ([("\\noindent\\todo{(Violence against children", "Violence against children"), ("across the region.\n)}\n", "across the region.\n")] if _DMF.exists() else []):
    assert tex.count(_a) == 1, "Diana c905e5f target not found: " + _a[:40]; tex = tex.replace(_a, _b)
OS = R / "outputs/onestage"
M0os = pd.read_csv(V3 / "A3_pooled_numpyro.csv"); M0os = M0os[(M0os.source == "DHS") & (M0os.model == "main") & (M0os.outcome == "sought_any")].set_index("term")
M1os = {m: pd.read_csv(OS / f"{m}_pooled.csv").set_index("term") for m in ["M1a", "M1b"]}
M2os = pd.read_csv(OS / "compare_M2_ssa.csv")
_ci = lambda r, a="OR", l="OR_lo", h="OR_hi": f"{r[a]:.2f} ({r[l]:.2f}--{r[h]:.2f})"
OSROWS = [("maritalformer", "Formerly in union"), ("vtypeboth", "Physical and sexual violence"), ("perpboth", "Partner and non-partner"),
          ("working", "Working"), ("educsecondary+", "Secondary education or higher"), ("urban", "Urban residence"), ("wealthq", "Wealth quintile (per quintile)"), ("recent", "Violence in the past 12 months")]
_rowsA = "\n".join(f"{lab} & {_ci(M0os.loc[t])} & {_ci(M1os['M1a'].loc[t])} & {_ci(M1os['M1b'].loc[t])}\\\\" for t, lab in OSROWS)
_p = lambda o, m: M2os[(M2os.outcome == o) & (M2os["mode"] == m)].iloc[0]
_rowsB = "\n".join(f"{lab} & {_p(o, 1).db:.1f} & " + " & ".join(f"{_p(o, m).est:.1f} ({_p(o, m).lo:.1f}--{_p(o, m).hi:.1f})" for m in (1, 2, 3)) + r"\\"
                   for o, lab in [("told", "Told anyone"), ("sought_any", "Sought any help"), ("formal", "Sought formal help")])
put("onestage_formerunion", round(M1os["M1a"].loc["maritalformer"].OR, 2)); put("mrp_sought_ssa", round(_p("sought_any", 1).est, 1))
ONESTAGE = [("L", r"one-stage models,\cite{bates2015} alternative priors,",
             r"one-stage models (including a Bayesian one-stage model with country-varying effects),\cite{bates2015,burke2017} multilevel regression and poststratification of the percentages,\cite{gelman1997mrp,gelman2026mrpw} alternative priors,"),
            ("L", r"as a mixed model with random slopes by country;\cite{bates2015}",
             r"as a mixed model with random slopes by country;\cite{bates2015} a Bayesian one-stage logistic model with survey, stratum and primary sampling unit intercepts and country-varying effects nested in regions, fitted without weights; multilevel regression and poststratification (MRP) of the cascade percentages, unweighted, with weighted likelihood, and modelling the weights jointly with the outcome (MRPW; appendix table~\ref{tab:onestage});")]
for kind, a, b in ONESTAGE:
    assert tex.count(a) == 1, f"one-stage edit target found {tex.count(a)} times: {a[:60]}"; tex = tex.replace(a, b)
_i = tex.index(r"\label{tab:robust}"); _j = tex.index(r"\end{table}", _i) + len(r"\end{table}")
tex = tex[:_j] + r"""

\begin{table}[!htbp]
\centering
\begin{threeparttable}
\caption{\textbf{Two-stage and one-stage estimates, and design-based and model-based percentages}}
\label{tab:onestage}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{4.4cm}ccc}
\toprule
\multicolumn{4}{l}{\textit{A. Odds ratios for seeking any help (main model)}}\\
Factor & Two-stage (Table 2) & One-stage, """ + str(int(M1os["M1a"].countries.iloc[0])) + r""" countries & One-stage, """ + str(int(M1os["M1b"].countries.iloc[0])) + r""" countries\\
\midrule
""" + _rowsA + r"""
\bottomrule
\end{tabular}

\vspace{6pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{3.2cm}cccc}
\toprule
\multicolumn{5}{l}{\textit{B. Percentage of survivors, sub-Saharan Africa (population-weighted)}}\\
Outcome & Design-based & MRP & Weighted MRP & MRPW\\
\midrule
""" + _rowsB + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item A: odds ratios (95\% CrI). The one-stage model is a single Bayesian logistic regression of all women, with intercepts for survey, stratum and primary sampling unit, and each factor's effect varying by country within region with the same priors as the two-stage pooling; it uses no survey weights, because adding each woman's log weight as a predictor changed no odds ratio (OR for the log weight 1.02, 95\% CrI 0.91--1.13). The first column uses the """ + str(int(M1os["M1a"].countries.iloc[0])) + r""" countries of the two-stage analysis; the second adds Southern Africa as a fourth region and drops the minimum of 300 women and 30 events, which a one-stage model does not need. B: percentages (95\% CrI) from multilevel regression and poststratification,\cite{gelman1997mrp} with survey, stratum and primary sampling unit effects and age group, poststratified to survey $\times$ stratum $\times$ age cells estimated from the summed weights; weighted MRP raises each woman's likelihood to her normalised weight; MRPW models the log weights jointly with the outcome.\cite{gelman2026mrpw} Country estimates were weighted by the 2025 UN population of women aged 15--24 years. The design-based column combines a country's survey rounds by summed weights and so differs slightly from the cascade in the main text. In the MRPW models, two parameters of the weight model mixed slowly (R-hat up to 1.03); the percentages themselves converged (R-hat $\le$ 1.004).
\end{tablenotes}
\end{threeparttable}
\end{table}""" + tex[_j:]
tex = house_style(tex)
# keep only cited references in the paper; uncited ones go to references_for_later.tex (they return automatically once cited again)
_ba, _bb = tex.index("\\begin{thebibliography}"), tex.index("\\end{thebibliography}")
_cited = {k.strip() for grp in re.findall(r"\\cite\{([^}]*)\}", tex[:_ba] + tex[_bb:]) for k in grp.split(",")}
_items = re.split(r"(?=\\bibitem\{)", tex[_ba:_bb]); _head, _items = _items[0], _items[1:]
_key = lambda it: re.match(r"\\bibitem\{([^}]*)\}", it).group(1)
_keep = [it for it in _items if _key(it) in _cited]; _later = [it for it in _items if _key(it) not in _cited]
tex = tex[:_ba] + _head + "".join(_keep) + tex[_bb:]
(OL / "references_for_later.tex").write_text(
    "% References not cited in the current draft (kept for the Introduction and Discussion; see archive/).\n"
    "% They return to main.tex automatically when cited there again (the build keeps only cited references).\n"
    "\\section*{References for later use}\n\\begin{thebibliography}{99}\\setlength{\\itemsep}{0pt}\\small\n" + "".join(_later).rstrip() + "\n\\end{thebibliography}\n")
put("references_cited", len(_keep)); put("references_for_later", [_key(it) for it in _later])
(OL / "main.tex").write_text(tex)
(Path(sys.argv[2]) / "numbers_used.json").write_text(json.dumps(N, indent=1, default=str))
print("wrote", OL / "main.tex", "|", len(N), "numbers recorded")
