# 98_ulam_mb.R (Plan 49a, MB): factors by cascade step, country-varying effects, survey x step and PSU intercepts (ulam)
# usage: Rscript 98_ulam_mb.R [test]   (test = 4 countries, 200 iterations)
suppressPackageStartupMessages({library(data.table); library(rethinking)})
RR <- Sys.getenv("RR"); test <- identical(commandArgs(TRUE)[1], "test")
Q <- readRDS(file.path(RR, "outputs/onestage/seq_data.rds")); S <- Q$S; TERMS <- Q$terms
if (test) S <- S[country %in% c("KE", "NG", "UG", "ZM")]
cnt <- sort(unique(S$country)); srv <- sort(unique(S$survey)); psu <- sort(unique(S$clus))
dat <- c(
  list(
    y = S$y,
    step = S$step,                                        # 1 told, 2 sought | told, 3 formal | sought
    cid = match(S$country, cnt),                          # country
    sid = match(S$survey, srv),                           # survey
    hid = match(S$clus, psu)                              # PSU
  ),
  as.list(S[, ..TERMS])                                   # the 18 covariate columns
)
# linear predictor: intercepts + one country-varying, step-specific slope per term
slope <- sprintf("(b_%1$s[step] + t_%1$s[step] * z_%1$s[step, cid]) * %1$s", TERMS)
lp <- paste(c("abar[step] + sc * xi[step, cid] + ss * zeta[step, sid] + sh * u[hid]", slope), collapse = " + ")
priors <- unlist(lapply(TERMS, function(j) c(
  sprintf("vector[3]:b_%s ~ normal(0, 1)", j),                     # pooled log OR at each step
  sprintf("vector[3]:t_%s ~ half_normal(0, 0.5)", j),                # between-country SD at each step
  sprintf("matrix[3, cid]:z_%s ~ normal(0, 1)", j)                  # standardised country deviations
)))
flist <- c(
  "y ~ bernoulli_logit(eta)",
  paste("eta <-", lp),
  "vector[3]:abar ~ normal(-0.85, 1.5)",                            # logit 0.3
  "sc ~ exponential(1)", "ss ~ exponential(1)", "sh ~ exponential(1)",
  "matrix[3, cid]:xi ~ normal(0, 1)",                               # country x step intercepts (non-centred)
  "matrix[3, sid]:zeta ~ normal(0, 1)",                             # survey x step intercepts (non-centred)
  "vector[hid]:u ~ normal(0, 1)",                                   # PSU intercepts (non-centred)
  priors
)
flist <- lapply(flist, str2lang)
if (identical(commandArgs(TRUE)[1], "code")) {                     # write the ulam-generated Stan code only (no sampling)
  m0 <- ulam(flist, data = dat, sample = FALSE)
  writeLines(m0$model, file.path(RR, "outputs/onestage/ulam_MB_generated.stan")); quit(save = "no")
}
it <- if (test) 200L else as.integer(Sys.getenv("IT", "2000"))
mB <- ulam(
  flist, data = dat, chains = 4, cores = 4, iter = it, warmup = it %/% 2,
  control = list(adapt_delta = 0.95), seed = 20261023, cmdstan = TRUE,
  threads = as.integer(Sys.getenv("THREADS", "2"))
)
tag <- if (test) "_test" else Sys.getenv("TAG", "")
saveRDS(list(fit = mB, terms = TERMS, countries = cnt, surveys = srv, stancode = stancode(mB)),
  file.path(RR, sprintf("outputs/onestage/ulam_MB%s.rds", tag)))
p <- precis(mB, depth = 2, pars = c("abar", "sc", "ss", "sh", paste0("b_", TERMS), paste0("t_", TERMS)))
print(p)
fwrite(cbind(par = rownames(p), as.data.table(p)), file.path(RR, sprintf("outputs/onestage/ulam_MB%s_precis.csv", tag)))
np <- attr(mB, "cstanfit")$diagnostic_summary(quiet = TRUE)
cat("rhat_max", max(p$rhat, na.rm = TRUE), "ess_bulk_min", min(p$ess_bulk, na.rm = TRUE), "divergences", sum(np$num_divergent), "\n")
