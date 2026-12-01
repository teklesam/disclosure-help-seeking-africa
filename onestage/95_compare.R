# 95_compare.R (Plan 49): deviations of M1/M2/M3 from M0 against the pre-specified thresholds
suppressPackageStartupMessages({library(data.table); library(posterior)})
RR <- Sys.getenv("RR"); O <- file.path(RR, "outputs/onestage")
## M1 vs M0
M0 <- fread(file.path(RR, "outputs/tables/P33_youth_v3/A3_pooled_numpyro.csv"))[source == "DHS" & model == "main" & outcome == "sought_any",
        .(term, OR0 = OR, lo0 = OR_lo, hi0 = OR_hi, tau0 = tau)]
for (m in c("M1a","M1b","M1c")) {
  f <- file.path(O, sprintf("%s_pooled.csv", m)); if (!file.exists(f)) next
  x <- merge(fread(f), M0, by = "term")
  x[, `:=`(dlog = log(OR) - log(OR0), sig0 = lo0 > 1 | hi0 < 1, sig1 = OR_lo > 1 | OR_hi < 1)]
  x[, deviation := abs(dlog) > 0.10 | sig0 != sig1]
  fwrite(x, file.path(O, sprintf("compare_%s_vs_M0.csv", m)))
  cat("\n==", m, "vs M0 (rhat_max", x$rhat_max[1], "divergences", x$divergences[1], ")\n")
  print(x[, .(term, M0 = sprintf("%.2f (%.2f-%.2f)", OR0, lo0, hi0), M1 = sprintf("%.2f (%.2f-%.2f)", OR, OR_lo, OR_hi),
              dlog = round(dlog, 3), tau0 = round(tau0, 2), tau1 = round(tau, 2), deviation)])
}
## M2 vs design-based
DB <- fread(file.path(O, "design_based_country.csv"))
rows <- list(); ssa_rows <- list()
for (y in c("told","sought_any","formal")) for (mode in 1:3) {
  f <- file.path(O, sprintf("M2_%s_mode%d.rds", y, mode)); if (!file.exists(f)) next
  r <- readRDS(f); M <- r$country_draws; db <- DB[outcome == y][match(colnames(M), country)]
  wt <- db$f1524 / sum(db$f1524); ssa <- 100 * as.vector(M %*% wt)
  cty <- data.table(outcome = y, mode = mode, country = colnames(M), est = 100 * apply(M, 2, median),
                    lo = 100 * apply(M, 2, quantile, .025), hi = 100 * apply(M, 2, quantile, .975), db = 100 * db$p)
  cty[, diff := est - db]
  rows[[length(rows) + 1]] <- cty
  ssa_rows[[length(ssa_rows) + 1]] <- data.table(outcome = y, mode = mode, est = median(ssa), lo = quantile(ssa, .025), hi = quantile(ssa, .975), db = 100 * sum(db$p * wt))
  cat(sprintf("%-10s mode %d: SSA %.1f (%.1f-%.1f) vs design %.1f; diff %.2f pp; countries |diff|>5pp: %d; max |diff| %.1f (%s)\n",
      y, mode, median(ssa), quantile(ssa, .025), quantile(ssa, .975), 100 * sum(db$p * wt), median(ssa) - 100 * sum(db$p * wt),
      cty[abs(diff) > 5, .N], max(abs(cty$diff)), cty[which.max(abs(diff)), country]))
}
if (length(rows)) fwrite(rbindlist(rows), file.path(O, "compare_M2_country.csv"))
if (length(ssa_rows)) fwrite(rbindlist(ssa_rows), file.path(O, "compare_M2_ssa.csv"))     # sub-Saharan Africa, WPP 2025 weights
## M3
L <- list(); for (m in c("cum","sr","srcs","pcm","pcmcs")) { f <- file.path(O, sprintf("M3_%s_loo.rds", m)); if (file.exists(f)) L[[m]] <- readRDS(f) }
if (length(L) > 1) { print(loo::loo_compare(L)) }
