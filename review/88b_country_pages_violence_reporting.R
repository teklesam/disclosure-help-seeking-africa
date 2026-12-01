# 88_country_pages_violence_reporting.R  (2026-12-01; descriptive only, no models)
# One PDF, one country per page: x = survey year, y = violence rate (top panel) and reporting rates (bottom panel).
# Each point is a DHS survey; colour = before / after the DHS phase-7 questionnaire (phase <= 6 vs phase 7-9).
# Sample and outcome definitions are exactly those of the disclosure paper (71 surveys, 33 countries, women 15-24).
# Output: B/outputs/figures/country_pages_violence_reporting.pdf (+ the survey-level table as CSV)
suppressMessages({library(data.table); library(survey); library(ggplot2); library(patchwork)})
ROOT <- Sys.getenv("RR"); OUT <- file.path(ROOT, "outputs/figures"); dir.create(OUT, showWarnings = FALSE)
options(survey.lonely.psu = "adjust")

# ---- reporting rates: the paper's survey-level estimates (83_trend_survey_estimates.R) ----
E <- fread(file.path(ROOT, "outputs/tables/P38_review/P39_survey_estimates.csv"))
SURV <- unique(E$survey)

# ---- violence rates: all DV-module women aged 15-24 in the same surveys ----
W <- rbind(fread(file.path(ROOT, "data/derived/women_disclosure.csv.gz")), fread(file.path(ROOT, "data/derived/women_disclosure_heldout.csv.gz")), fill = TRUE)
W <- W[survey %in% SURV & v012 <= 24][, `:=`(w = d005 / 1e6, clus = paste(survey, v001))]
vr <- rbindlist(lapply(c("victim_ever", "victim_12m"), function(y) {
  d <- W[!is.na(get(y))]; des <- svydesign(ids = ~clus, weights = ~w, data = d, nest = TRUE)
  r <- as.data.table(svyby(as.formula(paste0("~", y)), ~survey, des, svyciprop, method = "logit", vartype = "ci", na.rm = TRUE))
  setnames(r, c("survey", "p", "lo", "hi"))
  merge(r, d[, .(n = .N, events = sum(get(y))), by = survey], by = "survey")[, outcome := y] }))
yr <- unique(E[, .(survey, country, region, year)])
vr <- merge(vr, yr, by = "survey")
A <- rbind(E[, .(survey, country, region, year, outcome, p, lo, hi, n, events)], vr[, .(survey, country, region, year, outcome, p, lo, hi, n, events)])
A[, phase := as.integer(substr(tstrsplit(survey, "_")[[3]], 1, 1))]
A[, period := factor(ifelse(phase >= 7, "After: DHS phase 7-9 (2014 on)", "Before: DHS phase 4-6"), levels = c("Before: DHS phase 4-6", "After: DHS phase 7-9 (2014 on)"))]
A[, panel := ifelse(outcome %like% "victim", "violence", "reporting")]
LAB <- c(victim_ever = "Ever experienced violence", victim_12m = "Violence in the past 12 months",
         told = "Told anyone", sought_any = "Sought any help", formal = "Sought formal help")
A[, measure := factor(LAB[outcome], levels = LAB)]
fwrite(A[order(country, year, outcome), .(country, region, survey, phase, period, year = round(year, 2), measure, pct = round(100 * p, 1),
                                         lo = round(100 * lo, 1), hi = round(100 * hi, 1), denominator_n = n, numerator_n = events)],
       file.path(OUT, "country_pages_violence_reporting_table.csv"))

CN <- c(AO = "Angola", BF = "Burkina Faso", BJ = "Benin", BU = "Burundi", CD = "DR Congo", CI = "Côte d'Ivoire", CM = "Cameroon", ET = "Ethiopia",
        GA = "Gabon", GH = "Ghana", GM = "Gambia", GN = "Guinea", KE = "Kenya", KM = "Comoros", LB = "Liberia", LS = "Lesotho", MD = "Madagascar",
        ML = "Mali", MR = "Mauritania", MW = "Malawi", MZ = "Mozambique", NG = "Nigeria", NM = "Namibia", RW = "Rwanda", SL = "Sierra Leone",
        SN = "Senegal", ST = "São Tomé and Príncipe", SZ = "Eswatini", TD = "Chad", TG = "Togo", TZ = "Tanzania", UG = "Uganda", ZA = "South Africa",
        ZM = "Zambia", ZW = "Zimbabwe")
COL <- c("Before: DHS phase 4-6" = "#0072B2", "After: DHS phase 7-9 (2014 on)" = "#C00000")
SHP <- c("Ever experienced violence" = 16, "Violence in the past 12 months" = 1, "Told anyone" = 15, "Sought any help" = 17, "Sought formal help" = 0)
XL <- c(2003, 2026.3)
th <- theme_minimal(base_size = 11) + theme(panel.grid.minor = element_blank(), legend.position = "bottom", legend.box = "vertical",
                                            legend.title = element_blank(), plot.title = element_text(face = "bold", size = 15), plot.title.position = "plot")

DUM <- CJ(period = factor(levels(A$period), levels = levels(A$period)), measure = factor(LAB, levels = LAB))[, `:=`(x = 1, y = 1)]
LEG <- cowplot::get_plot_component(ggplot(DUM, aes(x, y, colour = period, shape = measure)) + geom_point(size = 2.6, stroke = 0.9) +
  scale_colour_manual(values = COL) + scale_shape_manual(values = SHP) +
  guides(colour = guide_legend(order = 1, nrow = 1, override.aes = list(shape = 16)), shape = guide_legend(order = 2, nrow = 1)) + th, "guide-box-bottom")
one <- function(k) {
  d <- A[country == k]; dw <- position_dodge(width = 0.6)
  ylim_v <- c(0, max(80, ceiling(max(d[panel == "violence", hi]) * 10) * 10))
  base <- function(dd, ttl, ylim) ggplot(dd, aes(year, 100 * p, colour = period, shape = measure, group = measure)) +
    geom_line(colour = "grey80", linewidth = 0.4) +
    geom_linerange(aes(ymin = 100 * lo, ymax = 100 * hi), position = dw, linewidth = 0.5) +
    geom_point(position = dw, size = 2.6, stroke = 0.9) +
    scale_colour_manual(values = COL, drop = FALSE) + scale_shape_manual(values = SHP, drop = FALSE) +
    theme(legend.position = "none") +
    scale_x_continuous(limits = XL, breaks = seq(2005, 2025, 5)) + scale_y_continuous(limits = ylim, labels = function(x) paste0(x, "%")) +
    labs(x = NULL, y = NULL, subtitle = ttl) + th + theme(legend.position = "none")
  pv <- base(d[panel == "violence"], "A. Violence rate: % of all women aged 15-24 interviewed in the violence module", ylim_v)
  pr <- base(d[panel == "reporting"], "B. Reporting rates: % of women aged 15-24 with violence (ever)", c(0, 80)) +
    labs(x = "Survey year (mean interview date)")
  sv <- unique(d[, .(survey, year, phase, nall = n[outcome == "victim_ever"], nv = n[outcome == "sought_any"])], by = "survey")[order(year)]
  cap <- paste0("Surveys: ", paste(sprintf("%s (DHS-%d; %s women, %s with violence)", sub("^[A-Z]{2}_(\\d{4})_.*", "\\1", sv$survey), sv$phase,
                                           format(sv$nall, big.mark = ","), format(sv$nv, big.mark = ",")), collapse = "; "),
                ". Bars: 95% CI (survey design). Grey lines join a measure across a country's surveys.")
  (pv / pr / wrap_elements(LEG)) + plot_layout(heights = c(1, 1, 0.14)) + plot_annotation(title = sprintf("%s  (%s Africa)", CN[k], d$region[1]), caption = paste(strwrap(cap, 110), collapse = "\n"),
                              theme = theme(plot.title = element_text(face = "bold", size = 16), plot.caption = element_text(hjust = 0, size = 8.5, colour = "grey30")))
}

# ---- cover page: definitions ----
txt <- c(
  "Violence and reporting by country and survey, DHS sub-Saharan Africa",
  "",
  "WHAT IS PLOTTED",
  "One page per country (33 countries, 71 DHS surveys with the domestic violence module, 2003-2025). Each point is one survey, placed at the mean interview date. All estimates use the DHS domestic violence weights (d005) and 95% confidence intervals that account for clustering (PSU). Population: girls and women aged 15-24 interviewed in the violence module. Sample and definitions are those of the disclosure paper.",
  "",
  "PANEL A - VIOLENCE RATE (denominator: all women aged 15-24 interviewed in the module)",
  "  Ever experienced violence (filled circle): physical or sexual violence by a husband/partner (d105a-k, asked of ever-partnered women), physical violence by anyone else since age 15 (d115*/d117a), or forced sex by anyone else (d124/d125).",
  "  Violence in the past 12 months (open circle): the same acts in the last 12 months. Not recorded in DHS phase 4 surveys.",
  "",
  "PANEL B - REPORTING RATES (denominator: women aged 15-24 who ever experienced violence)",
  "  Sought any help (triangle): answered yes to 'have you ever tried to seek help?' (d119y = 0), from anyone.",
  "  Told anyone (filled square): sought help, OR told someone without seeking help (d128). Shown only where d128 was asked (missing in the phase 4 and some phase 5 surveys, where 'told' would equal 'sought').",
  "  Sought formal help (open square): help from police, health workers, lawyers/courts or social services (d119 sources).",
  "",
  "COLOUR - BEFORE / AFTER THE QUESTIONNAIRE CHANGE",
  "  Blue = DHS phase 4-6 questionnaires (fieldwork to about 2013). Red = DHS phase 7-9 questionnaires (fieldwork from about 2014; the only phase-9 survey is Rwanda 2025).",
  "  This is the split flagged in the team update: most of the fall in help-seeking happens after about 2013, the same time the phase 7 and 8 questionnaires came in, so a questionnaire effect cannot be ruled out. The exact item wording in each phase has not yet been checked against the published questionnaires; each survey's phase is listed on its page so the split can be redrawn.",
  "",
  "Source: DHS Program individual recode files. Survey-level table: country_pages_violence_reporting_table.csv. Script: B/analysis/88_country_pages_violence_reporting.R.",
  sprintf("Prepared %s. Descriptive only; no models.", format(Sys.Date(), "%d %B %Y")))
# re-wrap the cover text for a portrait page (keeps headings and indents)
wrap1 <- function(x) { if (!nzchar(x)) return(x); ind <- regmatches(x, regexpr("^ *", x)); w <- strwrap(trimws(x), 92)
  c(paste0(ind, w[1]), if (length(w) > 1) paste0(ind, w[-1])) }
txt <- c(txt[1], unlist(lapply(txt[-1], wrap1)))
cover <- ggplot() + xlim(0, 1) + ylim(0, length(txt) + 1) + theme_void() +
  annotate("text", x = 0, y = rev(seq_along(txt)), label = txt, hjust = 0, size = ifelse(seq_along(txt) == 1, 5.2, 3.3),
           fontface = ifelse(seq_along(txt) == 1 | txt %in% c("WHAT IS PLOTTED") | grepl("^(PANEL|COLOUR)", txt), "bold", "plain"))

# ---- map page: number of DHS rounds per country, and the survey years (blue = before, red = after) ----
suppressMessages(library(sf))
ISO3 <- c(AO = "AGO", BF = "BFA", BJ = "BEN", BU = "BDI", CD = "COD", CI = "CIV", CM = "CMR", ET = "ETH", GA = "GAB", GH = "GHA", GM = "GMB", GN = "GIN",
          KE = "KEN", KM = "COM", LB = "LBR", LS = "LSO", MD = "MDG", ML = "MLI", MR = "MRT", MW = "MWI", MZ = "MOZ", NG = "NGA", NM = "NAM", RW = "RWA",
          SL = "SLE", SN = "SEN", ST = "STP", SZ = "SWZ", TD = "TCD", TG = "TGO", TZ = "TZA", UG = "UGA", ZA = "ZAF", ZM = "ZMB", ZW = "ZWE")
SV <- unique(A[, .(country, region, survey, phase, period, year)])[order(country, year)]
RN <- SV[, .(rounds = .N, before = sum(phase <= 6), after = sum(phase >= 7)), by = country][, iso3 := ISO3[country]]
af <- rnaturalearth::ne_countries(scale = 50, continent = "Africa", returnclass = "sf"); af$iso3 <- ifelse(af$iso_a3 == "-99", af$adm0_a3, af$iso_a3)
SSA <- fread(file.path(ROOT, "outputs/tables/P38_review/P88_wpp2025_f1524_by_country.csv"))$iso3
mp <- merge(af, as.data.frame(RN), by = "iso3", all.x = TRUE)
mp$cls <- ifelse(!is.na(mp$rounds), "data", ifelse(mp$iso3 %in% SSA, "nodata", "na"))
mp$rf <- factor(mp$rounds, levels = 1:max(RN$rounds))
SMALL <- c("GMB", "TGO", "STP", "RWA", "BDI", "COM", "LSO", "SWZ", "MWI")
cen <- suppressWarnings(st_point_on_surface(mp[mp$cls == "data" & !mp$iso3 %in% SMALL, ]))
cen$lab <- paste0(cen$rounds, "\n(", cen$before, "+", cen$after, ")")
st_geometry(cen)[cen$iso3 == "ZAF"] <- st_sfc(st_point(c(22.8, -30.6)), crs = st_crs(cen))
sm <- RN[iso3 %in% SMALL][order(match(iso3, SMALL))]
FILLS <- setNames(c("#E3E3E3", "#BDBDBD", "#8C8C8C", "#5E5E5E", "#303030")[seq_len(max(RN$rounds))], 1:max(RN$rounds))
pm <- ggplot() +
  geom_sf(data = mp[mp$cls == "na", ], fill = "#F7F7F7", colour = "white", linewidth = 0.15) +
  geom_sf(data = mp[mp$cls == "nodata", ], fill = "white", colour = "grey60", linewidth = 0.2, linetype = "22") +
  geom_sf(data = mp[mp$cls == "data", ], aes(fill = rf), colour = "white", linewidth = 0.2) +
  geom_sf_text(data = cen, aes(label = lab, colour = rounds >= 3), size = 2.5, lineheight = 0.85, show.legend = FALSE) +
  scale_colour_manual(values = c(`FALSE` = "black", `TRUE` = "white")) +
  scale_fill_manual(values = FILLS, name = "DHS rounds\nin the sample", drop = FALSE) +
  coord_sf(xlim = c(-18, 52), ylim = c(-35, 25)) + theme_void(base_size = 10) +
  theme(legend.position = c(0.15, 0.3), plot.title = element_text(face = "bold", size = 15), plot.subtitle = element_text(size = 9.5)) +
  labs(title = "Surveys per country", subtitle = paste0("Number on each country: rounds (before + after the phase-7 questionnaire). ",
       "Dashed outline: sub-Saharan country without a usable DHS violence module. ",
       "Small countries: ", paste(sprintf("%s %d (%d+%d)", CN[sm$country], sm$rounds, sm$before, sm$after), collapse = "; "), ".") |> strwrap(105) |> paste(collapse = "\n"))
# survey years per country, coloured before/after
SV[, cname := CN[country]][, cy := factor(cname, levels = rev(sort(unique(cname))))]
SV[, idx := seq_len(.N), by = country]
pt <- ggplot(SV, aes(year, cy, colour = period)) + geom_line(aes(group = cy), colour = "grey80", linewidth = 0.4) +
  geom_point(size = 2.2) + geom_vline(xintercept = 2014, linetype = 3, colour = "grey50") +
  scale_colour_manual(values = COL, name = NULL) + scale_x_continuous(breaks = seq(2005, 2025, 5), limits = c(2003, 2026.3)) +
  labs(x = "Survey year (mean interview date)", y = NULL, subtitle = "Survey rounds by country (each dot is one survey)") +
  theme_minimal(base_size = 9) + theme(legend.position = "bottom", panel.grid.minor = element_blank(), panel.grid.major.y = element_line(colour = "grey94"))
mappage <- pm / pt + plot_layout(heights = c(1.15, 1))

REGORD <- c("West", "Central", "East", "Southern")
ks <- unique(A[order(match(region, REGORD), CN[country]), country])
f <- file.path(OUT, "country_pages_violence_reporting.pdf")
pdf(f, width = 8.3, height = 11.7, onefile = TRUE, encoding = "ISOLatin1")   # cairo is unavailable on this machine
print(cover)
print(mappage)
for (k in ks) print(one(k))
invisible(dev.off())
cat(sprintf("%s: %d pages (cover + map + %d countries), %d surveys\n", f, length(ks) + 2, length(ks), uniqueN(A$survey)))
print(A[, .(surveys = uniqueN(survey)), by = period])
