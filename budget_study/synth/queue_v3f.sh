#!/bin/bash
# 16 Dec: live check of v3f (v3c + tracer allowance + reference correction), 4 KB, power-gated idle.
# (1) 15 phasebench programs, 2 repeats (~30 min)  (2) 10 real programs, none + kguarded, 2 repeats (~1.8 h)
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study
for r in 1 2; do
  OUT=synth/out/v3flive_r${r}_$(date +%Y%m%d_%H%M%S); mkdir -p $OUT; echo $OUT >> synth/out/LATEST_V3FLIVE
  for sc in alt_1000ms alt_200ms hidden_ai384 late_trap markov_1000ms_s2 markov_300ms_s1 steady_ai384_L250 alt_long_250 hidden_ai384_L1000 longmix_s4 churn_10ms_s5 alt_50ms steady_overlap hidden_overlap churn_100ms_s6; do
    python synth/control.py --scen $sc --policy kguarded --kest v3f --kbuf 4 --out $OUT --tag ${sc}_kg_v3f 2>&1 | grep -E 'TRIP|Error|Traceback'
  done
done
echo "== phasebench done $(date)"
O=synth/out/realv3f_$(date +%Y%m%d_%H%M%S); mkdir -p $O; echo "KEST_VARIANT=v3f KSTREAM_BUF_KB=4, gated idle" > $O/SETTINGS.txt
KEST_VARIANT=v3f KSTREAM_BUF_KB=4 python synth/real_control.py --policies none kguarded --repeats 2 --out $O 2>&1 | grep -E 'TRIP|Traceback|"error": "'
echo "== queue done $(date)"
