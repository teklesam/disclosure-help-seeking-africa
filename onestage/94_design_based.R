# 94_design_based.R (Plan 49): design-based country proportions (estimator a) and WPP 2025 weights
suppressPackageStartupMessages({library(data.table); library(survey)})
options(survey.lonely.psu = "adjust")
RR <- Sys.getenv("RR")
D <- readRDS(file.path(RR, "outputs/onestage/D.rds"))
POPS <- fread(file.path(RR, "outputs/tables/P38_review/P38_B9_population_by_survey.csv"))[, .(iso3 = iso3[1]), by = country]
WPP <- fread(path.expand("~/Documents/08 Data/other_datasets/WPP2024/WPP2024_PopulationByAge5GroupSex_Medium.csv.gz"),
             select = c("ISO3_code","Time","AgeGrp","PopFemale"))
W25 <- merge(POPS, WPP[Time == 2025 & AgeGrp %in% c("15-19","20-24"), .(f1524 = sum(PopFemale)), by = .(iso3 = ISO3_code)], by = "iso3")
out <- rbindlist(lapply(c("told","sought_any","formal"), function(y) {
  d <- D[!is.na(get(y))]
  des <- svydesign(ids = ~clus, weights = ~w, data = d, nest = TRUE)
  r <- as.data.table(svyby(as.formula(paste0("~", y)), ~country, des, svyciprop, method = "logit", vartype = "ci", na.rm = TRUE))
  setnames(r, c("country","p","lo","hi")); r[, outcome := y]
}))
out <- merge(out, W25[, .(country, f1524)], by = "country")
fwrite(out, file.path(RR, "outputs/onestage/design_based_country.csv"))
ssa <- out[, .(p = sum(p * f1524) / sum(f1524)), by = outcome]
print(ssa)   # the paper: told 44.1, sought any 29.9, formal 2.3
