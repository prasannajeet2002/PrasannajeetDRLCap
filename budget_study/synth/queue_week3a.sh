#!/bin/bash
# 15 Dec: after the warm-up alignment fix. (1) sched runs, 4 KB buffers, on the 9 programs with long warm-up or new kinds (~9 min)
# (2) live comparison on them, 3 repeats: none, guarded, kguarded v3a/4KB, kguarded v3b/4KB, oracle_guarded (~2 h)
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study
S=synth/out/sched_fix_$(date +%Y%m%d_%H%M%S); mkdir -p $S; echo $S > synth/out/LATEST_SCHED_FIX
for sc in steady_ai384_L250 alt_long_250 hidden_ai384_L1000 longmix_s4 churn_10ms_s5 alt_50ms steady_overlap hidden_overlap churn_100ms_s6; do python synth/control.py --scen $sc --policy sched --kbuf 4 --out $S --tag ${sc}_sched 2>&1 | grep -E 'TRIP|Error|Traceback'; done
echo "== sched done $(date)"
for r in 1 2 3; do
  OUT=synth/out/fixlive_r${r}_$(date +%Y%m%d_%H%M%S); mkdir -p $OUT; echo $OUT >> synth/out/LATEST_FIXLIVE
  for sc in steady_ai384_L250 alt_long_250 hidden_ai384_L1000 longmix_s4 churn_10ms_s5 alt_50ms steady_overlap hidden_overlap churn_100ms_s6; do
    for p in "none --interval 0.3|none" "guarded|guarded" "kguarded --kest v3a --kbuf 4|kg_v3a" "kguarded --kest v3b --kbuf 4|kg_v3b" "oracle_guarded|oracle_guarded"; do
      python synth/control.py --scen $sc --policy ${p%|*} --out $OUT --tag ${sc}_${p#*|} 2>&1 | grep -E 'TRIP|Error|Traceback'
    done
  done
  echo "== repeat $r done $(date)"
done
echo "== queue done $(date)"
