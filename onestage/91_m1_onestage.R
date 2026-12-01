# 91_m1_onestage.R  (Plan 49, M1a / M1b / M1c)
# usage: Rscript 91_m1_onestage.R M1a|M1b|M1c|M1w   (M1w = Plan 49b-1, weighted pseudo-likelihood)
suppressPackageStartupMessages({library(data.table); library(cmdstanr); library(posterior)})
RR <- Sys.getenv("RR"); arg <- commandArgs(TRUE)[1]
D <- readRDS(file.path(RR, "outputs/onestage/D.rds"))
RHS_M <- "agegrp + educ + wealthq + urban + marital + working + kids3 + media + decisions2 + justify + vtype + perp + recent + private"
A2 <- fread(file.path(RR, "outputs/tables/P33_youth_v3/A2_country_estimates.csv"))[source=="DHS" & model=="main" & outcome=="sought_any"]
m0_countries <- sort(unique(A2[region != "Southern", country]))
d <- if (arg == "M1b") copy(D) else D[country %in% m0_countries]
f <- as.formula(paste("~", RHS_M))
mf <- model.frame(f, d, na.action = na.omit)         # complete cases, as fixest
d <- d[as.integer(rownames(mf))]
X <- model.matrix(f, mf)[, -1]
if (arg == "M1c") {                                  # log weight centred within survey
  d[, v := log(w) - mean(log(w)), by = survey]
  X <- cbind(X, logw = d$v)
}
Xc <- sweep(X, 2, colMeans(X))
regs <- if (arg == "M1b") c("West","Central","East","Southern") else c("West","Central","East")
cs <- sort(unique(d$country)); ss <- sort(unique(d$survey)); ts <- sort(unique(d$stratum)); hs <- sort(unique(d$clus))
scty <- match(d[, country[1], by = survey][match(ss, survey), V1], cs)
dat <- list(N = nrow(d), K = ncol(Xc), C = length(cs), R = length(regs), S = length(ss), T = length(ts), H = length(hs),
  y = d$sought_any, X = Xc, cty = match(d$country, cs), srv = match(d$survey, ss), str = match(d$stratum, ts),
  psu = match(d$clus, hs), reg = match(d[, region[1], by = country][match(cs, country), V1], regs),
  scty = scty, a0 = qlogis(0.3), grain = 500)
if (arg == "M1w") dat$wn <- d[, wn := w / mean(w), by = survey]$wn
cat(arg, ": women", dat$N, "countries", dat$C, "surveys", dat$S, "strata", dat$T, "PSUs", dat$H, "K", dat$K, "\n")
mod <- cmdstan_model(file.path(RR, "analysis/onestage", if (arg == "M1w") "m1_onestage_w.stan" else "m1_onestage.stan"), cpp_options = list(stan_threads = TRUE))
fit <- mod$sample(data = dat, chains = 4, parallel_chains = 4, threads_per_chain = as.integer(Sys.getenv("THREADS", "2")),
  iter_warmup = as.integer(Sys.getenv("WU","1000")), iter_sampling = as.integer(Sys.getenv("IS","1000")), adapt_delta = 0.95, seed = 20261023, refresh = 200)
fit$save_object(file.path(RR, sprintf("outputs/onestage/%s_fit.rds", arg)))
terms <- colnames(Xc)
sm <- fit$summary(c("mu", "tau", "omega", "sig_s", "sig_k", "sig_h"))
dr <- as_draws_matrix(fit$draws(c("mu", "new_country")))
q <- function(x) quantile(x, c(.5, .025, .975))
out <- rbindlist(lapply(seq_along(terms), function(k) {
  m <- dr[, sprintf("mu[%d]", k)]; nc <- dr[, sprintf("new_country[%d]", k)]
  data.table(model = arg, term = terms[k], logOR = median(m), OR = exp(q(m))[1], OR_lo = exp(q(m))[2], OR_hi = exp(q(m))[3],
    PI_lo = exp(q(nc))[2], PI_hi = exp(q(nc))[3], P_pos = mean(m > 0),
    tau = sm[sm$variable == sprintf("tau[%d]", k), ]$median, omega = sm[sm$variable == sprintf("omega[%d]", k), ]$median)
}))
diag <- fit$diagnostic_summary(quiet = TRUE)
out[, `:=`(rhat_max = max(sm$rhat, na.rm = TRUE), ess_bulk_min = min(sm$ess_bulk, na.rm = TRUE),
           divergences = sum(diag$num_divergent), n = dat$N, countries = dat$C)]
fwrite(out, file.path(RR, sprintf("outputs/onestage/%s_pooled.csv", arg)))
print(sm[sm$variable %in% c("sig_s","sig_k","sig_h"), ])
print(out[, .(term, OR = round(OR, 2), OR_lo = round(OR_lo, 2), OR_hi = round(OR_hi, 2), tau = round(tau, 2))])
cat("rhat_max", max(sm$rhat, na.rm = TRUE), "divergences", sum(diag$num_divergent), "\n")
