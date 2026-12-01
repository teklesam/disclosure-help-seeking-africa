# 93_m3_ordinal.R (Plan 49, M3). usage: Rscript 93_m3_ordinal.R cum|cumthres|sr|srcs|pcm|pcmcs   (cumthres = Plan 49b-2)
suppressPackageStartupMessages({library(data.table); library(brms)})
RR <- Sys.getenv("RR"); which <- commandArgs(TRUE)[1]
D <- readRDS(file.path(RR, "outputs/onestage/D.rds"))
d <- D[!is.na(told) & !is.na(formal)]
stopifnot(d[formal == 1 & sought_any == 0, .N] == 0, d[sought_any == 1 & told == 0, .N] == 0)
d[, Y := fcase(told == 0, 1L, sought_any == 0, 2L, formal == 0, 3L, default = 4L)]   # 1 none, 2 told only, 3 informal, 4 formal
vars <- c("agegrp","educ","wealthq","urban","marital","working","kids3","media","decisions2","justify","vtype","perp","recent","private")
d <- d[complete.cases(d[, ..vars])]
cat("women", nrow(d), "surveys", uniqueN(d$survey), "countries", uniqueN(d$country), "\n"); print(prop.table(table(d$Y)))
cs_rhs  <- paste(sprintf("cs(%s)", vars), collapse = " + ")
com_rhs <- paste(vars, collapse = " + ")
spec <- switch(which,
  cum   = list(f = paste("Y ~", com_rhs, "+ (1 | survey) + (1 | country)"), fam = cumulative("logit")),
  cumthres = list(f = paste("Y | thres(gr = survey) ~", com_rhs, "+ (1 | country)"), fam = cumulative("logit")),
  sr    = list(f = paste("Y ~", com_rhs, "+ (cs(1) | survey) + (1 | country)"), fam = sratio("logit")),
  srcs  = list(f = paste("Y ~", cs_rhs,  "+ (cs(1) | survey) + (1 | country)"), fam = sratio("logit")),
  pcm   = list(f = paste("Y ~", com_rhs, "+ (cs(1) | survey) + (1 | country)"), fam = acat("logit")),
  pcmcs = list(f = paste("Y ~", cs_rhs,  "+ (cs(1) | survey) + (1 | country)"), fam = acat("logit")))
pri <- c(prior(normal(0, 1), class = b), prior(normal(0, 2.5), class = Intercept), prior(normal(0, 1), class = sd))
fit <- brm(bf(as.formula(spec$f)), data = d, family = spec$fam, prior = pri, backend = "cmdstanr",
  chains = 4, cores = 4, threads = threading(as.integer(Sys.getenv("THREADS", "2"))), iter = 2000, warmup = 1000, seed = 20261023, refresh = 250,
  control = list(adapt_delta = as.numeric(Sys.getenv("ADAPT", "0.8"))),     # Plan 49a refits: ADAPT=0.95
  file = file.path(RR, sprintf("outputs/onestage/M3_%s%s", which, Sys.getenv("TAG", ""))))
print(summary(fit))
l <- loo(fit, cores = 2)
saveRDS(l, file.path(RR, sprintf("outputs/onestage/M3_%s%s_loo.rds", which, Sys.getenv("TAG", ""))))
print(l)
