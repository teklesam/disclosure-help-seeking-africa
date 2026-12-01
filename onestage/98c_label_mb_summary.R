# 98c_label_mb_summary.R: add step and term labels to stan_MB_summary.csv (the 98b regex left them blank; no refit)
suppressPackageStartupMessages(library(data.table)); O <- file.path(Sys.getenv("RR"), "outputs/onestage")
sm <- fread(file.path(O, "stan_MB_summary.csv")); meta <- readRDS(file.path(O, "stan_MB_meta.rds"))
sm[, c("step", "term") := NULL]; sm[, step := NA_integer_]; sm[, term := NA_character_]
sm[grepl("^[bt]\\[", variable), `:=`(step = as.integer(sub("^[bt]\\[(\\d),.*", "\\1", variable)),
  term = meta$terms[as.integer(sub(".*,(\\d+)\\]", "\\1", variable))])]
sm[grepl("^abar\\[", variable), step := as.integer(sub("abar\\[(\\d)\\]", "\\1", variable))]
sm[, step_label := c("told", "sought|told", "formal|sought")[step]]
stopifnot(sm[grepl("^[bt]\\[", variable), all(step %in% 1:3) && !anyNA(term)], sm[grepl("^b\\[", variable), .N] == 54)
fwrite(sm, file.path(O, "stan_MB_summary.csv"))
print(sm[variable %in% c("abar[3]", "b[1,14]", "b[3,15]"), .(variable, step, step_label, term, mean)])
