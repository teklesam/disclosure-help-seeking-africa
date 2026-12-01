# 99_export_readme_tables.R (Plan 49): writes the PSIS-LOO comparison of the M3 ordinal models to CSV for the README generator
suppressPackageStartupMessages({library(data.table); library(loo)})
O <- file.path(Sys.getenv("RR"), "outputs/onestage")
L <- list(); for (m in c("srcs", "pcmcs", "pcm", "sr", "cum")) { f <- file.path(O, sprintf("M3_%s_loo.rds", m)); if (file.exists(f)) L[[m]] <- readRDS(f) }
cmp <- function(L) {                                # explicit pairwise differences vs the best model (keeps model names)
  pw <- sapply(L, function(x) x$pointwise[, "elpd_loo"]); best <- which.max(colSums(pw))
  data.table(model = names(L), elpd = colSums(pw), elpd_diff = colSums(pw) - sum(pw[, best]),
             se_diff = apply(pw, 2, function(v) sqrt(nrow(pw) * var(v - pw[, best]))))[order(-elpd_diff)]
}
lc <- cmp(L); fwrite(lc, file.path(O, "M3_loo_compare.csv")); print(lc)
# Plan 49b: cumulative model with survey-specific thresholds vs partial credit with common effects (both adapt_delta 0.95)
P <- list(cumthres = readRDS(file.path(O, "M3_cumthres_ad95_loo.rds")), pcm = readRDS(file.path(O, "M3_pcm_ad95_loo.rds")))
pc <- cmp(P); fwrite(pc, file.path(O, "M3b_cumthres_vs_pcm.csv")); print(pc)
