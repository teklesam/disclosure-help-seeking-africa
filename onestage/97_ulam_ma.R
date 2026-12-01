# 97_ulam_ma.R (Plan 49a, MA): country step probabilities with partial pooling and correlated steps (ulam)
suppressPackageStartupMessages({library(data.table); library(rethinking)})
RR <- Sys.getenv("RR")
S <- readRDS(file.path(RR, "outputs/onestage/seq_data.rds"))$S
A <- S[, .(y = sum(y), n = .N), by = .(country, step)][order(country, step)]
cnt <- sort(unique(A$country))
dat <- list(
  y = A$y,
  n = A$n,
  cid = match(A$country, cnt),                            # country index
  step = A$step                                           # 1 told, 2 sought | told, 3 formal | sought
)
mA <- ulam(
  alist(
    y ~ binomial(n, p),
    logit(p) <- abar[step] + v[cid, step],                # step mean + country deviation
    transpars> matrix[cid, 3]:v <- compose_noncentered(sigma, L_Rho, Z),
    matrix[3, cid]:Z ~ normal(0, 1),
    vector[3]:abar ~ normal(0, 1.5),
    vector[3]:sigma ~ exponential(1),
    cholesky_factor_corr[3]:L_Rho ~ lkj_corr_cholesky(2),
    gq> matrix[3, 3]:Rho <<- Chol_to_Corr(L_Rho)
  ),
  data = dat, chains = 4, cores = 4, iter = 4000, warmup = 2000,                         # longer: abar[1] R-hat 1.016 at 2000
  control = list(adapt_delta = 0.95), seed = 20261023, cmdstan = TRUE
)
pr <- precis(mA, depth = 3, pars = c("abar", "sigma", "Rho"))
print(pr)
# keep the draws and summaries: ulam's cmdstan CSVs live in a temporary folder
saveRDS(list(post = extract.samples(mA), precis = pr, agg = A, countries = cnt, code = mA@model),
  file.path(RR, "outputs/onestage/ulam_MA.rds"))
