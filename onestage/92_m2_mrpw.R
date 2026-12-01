# 92_m2_mrpw.R (Plan 49, M2). usage: Rscript 92_m2_mrpw.R <outcome> <mode 1|2|3>
suppressPackageStartupMessages({library(data.table); library(cmdstanr); library(posterior)})
RR <- Sys.getenv("RR"); a <- commandArgs(TRUE); yv <- a[1]; mode <- as.integer(a[2])
TAG <- Sys.getenv("TAG", "")                          # output suffix for refits (e.g. _long); WU/IS set iterations
D <- readRDS(file.path(RR, "outputs/onestage/D.rds"))
d <- D[!is.na(get(yv))]
d[, `:=`(age1519 = as.integer(v012 <= 19), v = log(w) - mean(log(w))), by = survey]
d[, wn := w / mean(w), by = survey]
d[, cell := paste(stratum, age1519)]
ss <- sort(unique(d$survey)); ts <- sort(unique(d$stratum)); hs <- sort(unique(d$clus))
cells <- d[, .(Nj = sum(w), survey = survey[1], country = country[1], stratum = stratum[1], age = age1519[1], n = .N), by = cell]
dat <- list(N = nrow(d), S = length(ss), T = length(ts), H = length(hs), J = nrow(cells), mode = mode,
  y = d[[yv]], srv = match(d$survey, ss), str = match(d$stratum, ts), psu = match(d$clus, hs),
  age1519 = d$age1519, v = d$v, wn = d$wn, j_srv = match(cells$survey, ss), j_str = match(cells$stratum, ts),
  j_age = cells$age, L = 20L, a0 = qlogis(if (yv == "formal") 0.03 else 0.3))
mod <- cmdstan_model(file.path(RR, "analysis/onestage", Sys.getenv("STANFILE", "m2_mrpw.stan")))   # STANFILE=m2_mrpw_c.stan: centred survey log-SDs
fit <- mod$sample(data = dat, chains = 4, parallel_chains = 4, iter_warmup = as.integer(Sys.getenv("WU", "1000")), iter_sampling = as.integer(Sys.getenv("IS", "1000")),
  adapt_delta = 0.95, seed = 20261023, refresh = 500)
Y <- as_draws_matrix(fit$draws("Yj"))
# country estimates: N_j-weighted average of cells (rounds pooled as in the paper's design-based estimate)
cnt <- sort(unique(cells$country))
M <- sapply(cnt, function(k) { i <- which(cells$country == k); as.vector(Y[, i, drop = FALSE] %*% (cells$Nj[i] / sum(cells$Nj[i]))) })
saveRDS(list(country_draws = M, cells = cells), file.path(RR, sprintf("outputs/onestage/M2_%s_mode%d%s.rds", yv, mode, TAG)))
pars <- c("A","sig_s","sig_k","sig_h","b_age", if (mode == 3) c("lam","sig_lam","m_lsv","s_lsv"))
sm <- fit$summary(pars); print(sm)
if (mode == 3) { sv <- fit$summary("sig_v"); sv$survey <- ss; fwrite(as.data.table(sv), file.path(RR, sprintf("outputs/onestage/M2_%s_sigv%s.csv", yv, TAG)))
                 ls <- fit$summary("lam_s"); ls$survey <- ss; fwrite(as.data.table(ls), file.path(RR, sprintf("outputs/onestage/M2_%s_lams%s.csv", yv, TAG))) }
dg <- fit$diagnostic_summary(quiet = TRUE)
rh <- max(fit$summary(c(pars, "Yj"))$rhat, na.rm = TRUE)
fwrite(data.table(outcome = yv, mode = mode, rhat_max = rh, divergences = sum(dg$num_divergent), n = dat$N, cells = dat$J),
  file.path(RR, sprintf("outputs/onestage/M2_%s_mode%d%s_diag.csv", yv, mode, TAG)))
cat("rhat_max", rh, "divergences", sum(dg$num_divergent), "\n")
