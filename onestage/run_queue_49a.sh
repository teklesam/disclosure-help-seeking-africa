#!/bin/zsh
# Plan 49a run queue. A: MB (ulam). B: M3 refits at adapt_delta 0.95, then MRPW told rerun and formal centred.
cd "$(dirname "$0")/../.."; . ../env.sh; export RR="$RR_BASE/B"; O=outputs/onestage
if [[ $1 == A ]]; then
  THREADS=1 Rscript analysis/onestage/98b_stan_mb.R > $O/log_MB.txt 2>&1; echo "DONE MB $?" >> $O/queue_49a.txt
else
  for m in pcm pcmcs sr cum; do
    ADAPT=0.95 TAG=_ad95 nice -n 5 Rscript analysis/onestage/93_m3_ordinal.R $m > $O/log_M3_${m}_ad95.txt 2>&1; echo "DONE M3 $m ad95 $?" >> $O/queue_49a.txt; done
  TAG=_rerun nice -n 5 Rscript analysis/onestage/92_m2_mrpw.R told 3 > $O/log_M2_told_3_rerun.txt 2>&1; echo "DONE M2 told 3 rerun $?" >> $O/queue_49a.txt
  STANFILE=m2_mrpw_c.stan TAG=_c nice -n 5 Rscript analysis/onestage/92_m2_mrpw.R formal 3 > $O/log_M2_formal_3_c.txt 2>&1; echo "DONE M2 formal 3 centred $?" >> $O/queue_49a.txt
fi
