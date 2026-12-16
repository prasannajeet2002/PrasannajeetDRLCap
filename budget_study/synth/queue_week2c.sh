#!/bin/bash
# 15 Dec: characterisation with pinned phasebench (~8 min), then live comparison on the 4 long-kernel
# programs with per-unit ticks, 3 repeats (~65 min). kguarded with v2 + 32 KB (as before) and with v3a + 4 KB.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study/synth
echo "== char $(date)"; python pb.py characterize || exit 1
cd ..
for r in 1 2 3; do
  OUT=synth/out/longlive_r${r}_$(date +%Y%m%d_%H%M%S); mkdir -p $OUT; echo $OUT >> synth/out/LATEST_LONGLIVE
  for sc in steady_ai384_L250 alt_long_250 hidden_ai384_L1000 longmix_s4; do
    for p in "none --interval 0.3|none" "none --interval 0.3 --trace --kest v3a --kbuf 4|none_traced" "guarded|guarded" \
             "kguarded|kguarded_v2" "kguarded --kest v3a --kbuf 4|kguarded_v3a4" "oracle_guarded|oracle_guarded"; do
      args=${p%|*}; t=${p#*|}
      python synth/control.py --scen $sc --policy $args --out $OUT --tag ${sc}_${t} 2>&1 | grep -E '^\{|TRIP|Error|Traceback' | cut -c1-220
    done
  done
done
echo "== queue done $(date)"
