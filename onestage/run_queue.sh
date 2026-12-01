#!/bin/zsh
# Plan 49 run queue. Queue A: M1c, M1b after M1a. Queue B: M2 (9 runs), then M3 (5 runs).
cd "$(dirname "$0")/../.."; . ../env.sh; export RR="$RR_BASE/B"; O=outputs/onestage
if [[ $1 == A ]]; then
  while pgrep -f "args M1a" >/dev/null; do sleep 60; done
  for m in M1c M1b; do Rscript analysis/onestage/91_m1_onestage.R $m > $O/log_$m.txt 2>&1; echo "DONE $m $?" >> $O/queue.txt; done
else
  for y in sought_any formal told; do for k in 1 3 2; do
    nice -n 5 Rscript analysis/onestage/92_m2_mrpw.R $y $k > $O/log_M2_${y}_$k.txt 2>&1; echo "DONE M2 $y $k $?" >> $O/queue.txt; done; done
  for m in pcm pcmcs sr srcs cum; do
    nice -n 5 Rscript analysis/onestage/93_m3_ordinal.R $m > $O/log_M3_$m.txt 2>&1; echo "DONE M3 $m $?" >> $O/queue.txt; done
fi
