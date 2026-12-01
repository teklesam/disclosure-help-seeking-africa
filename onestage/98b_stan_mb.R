# 98b_stan_mb.R (Plan 49a, MB): fit the ulam model of 98_ulam_mb.R with the vectorised Stan program m_seq_mb.stan
# usage: Rscript 98b_stan_mb.R [test]   (test = same 4 countries and 200 iterations as the ulam test)
suppressPackageStartupMessages({library(data.table); library(cmdstanr); library(posterior)})
RR <- Sys.getenv("RR"); test <- identical(commandArgs(TRUE)[1], "test")
Q <- readRDS(file.path(RR, "outputs/onestage/seq_data.rds")); S <- Q$S; TERMS <- Q$terms
if (test) S <- S[country %in% c("KE", "NG", "UG", "ZM")]
cnt <- sort(unique(S$country)); srv <- sort(unique(S$survey)); psu <- sort(unique(S$clus))
dat <- list(
  N = nrow(S), K = length(TERMS), C = length(cnt), S = length(srv), H = length(psu),
  y = S$y, step = S$step,
  cid = match(S$country, cnt), sid = match(S$survey, srv), hid = match(S$clus, psu),
  X = as.matrix(S[, ..TERMS]), grain = 500L
)
mod <- cmdstan_model(file.path(RR, "analysis/onestage/m_seq_mb.stan"), cpp_options = list(stan_threads = TRUE))
it <- if (test) 100L else as.integer(Sys.getenv("IT", "1000"))
fit <- mod$sample(
  data = dat, chains = 4, parallel_chains = 4, threads_per_chain = as.integer(Sys.getenv("THREADS", "2")),
  iter_warmup = it, iter_sampling = it, adapt_delta = 0.95, seed = 20261023, refresh = 100
)
tag <- if (test) "_test" else Sys.getenv("TAG", "")
fit$save_object(file.path(RR, sprintf("outputs/onestage/stan_MB%s_fit.rds", tag)))
dr <- fit$draws(c("abar", "sc", "ss", "sh", "b", "t"), format = "draws_df")
sm <- as.data.table(summarise_draws(dr, "mean", "sd", ~quantile2(.x, c(0.025, 0.975)), "rhat", "ess_bulk", "ess_tail"))
ij <- regmatches(sm$variable, regexpr("\\[.*\\]", sm$variable))
sm[grepl("^[bt]\\[", variable), `:=`(
  step = as.integer(sub("^[bt]\\[(\\d),.*", "\\1", variable)),
  term = TERMS[as.integer(sub(".*,(\\d+)\\]", "\\1", variable))]
)]
fwrite(sm, file.path(RR, sprintf("outputs/onestage/stan_MB%s_summary.csv", tag)))
saveRDS(list(terms = TERMS, countries = cnt, surveys = srv), file.path(RR, sprintf("outputs/onestage/stan_MB%s_meta.rds", tag)))
dg <- fit$diagnostic_summary(quiet = TRUE)
cat("rhat_max", max(sm$rhat, na.rm = TRUE), "ess_bulk_min", min(sm$ess_bulk, na.rm = TRUE), "divergences", sum(dg$num_divergent), "\n")
print(fit$time()$total)
