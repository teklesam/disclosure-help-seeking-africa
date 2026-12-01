# 96_seq_data.R (Plan 49a): expand women to one row per cascade step at risk
suppressPackageStartupMessages(library(data.table))
RR <- Sys.getenv("RR")
D <- readRDS(file.path(RR, "outputs/onestage/D.rds"))
vars <- c("agegrp","educ","wealthq","urban","marital","working","kids3","media","decisions2","justify","vtype","perp","recent","private")
d <- D[!is.na(told) & !is.na(formal)]                     # surveys where telling is distinguishable (as M3)
d <- d[complete.cases(d[, ..vars])]                       # complete cases on the predictors
stopifnot(
  d[formal == 1 & sought_any == 0, .N] == 0,              # nested: formal => sought
  d[sought_any == 1 & told == 0, .N] == 0                 # nested: sought => told
)
X <- model.matrix(as.formula(paste("~", paste(vars, collapse = " + "))), d)[, -1]
colnames(X) <- gsub("\\+", "P", colnames(X))              # educsecondary+ -> educsecondaryP (valid Stan names)
d[, wid := .I]
# step 1: all women (told?); step 2: women who told (sought help?); step 3: women who sought help (formal?)
S <- rbind(
  d[, .(wid, step = 1L, y = told)],
  d[told == 1, .(wid, step = 2L, y = sought_any)],
  d[sought_any == 1, .(wid, step = 3L, y = formal)]
)
S <- cbind(S, d[S$wid, .(survey, country, region, clus)], X[S$wid, ])
cat(sprintf("women %d, surveys %d, countries %d; step rows %s\n",
  nrow(d), uniqueN(d$survey), uniqueN(d$country), paste(S[, .N, by = step]$N, collapse = " / ")))
saveRDS(list(S = S, terms = colnames(X), women = d), file.path(RR, "outputs/onestage/seq_data.rds"))
