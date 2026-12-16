#!/bin/bash
# 16 Dec night: (1) live v3c + power-gated idle on 15 programs, 2 repeats (~30 min)
# (2) QE tracer overhead with 8 KB buffers: none vs none_traced, 2 repeats (~50 min)
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study
for r in 1 2; do
  OUT=synth/out/v3cgate_r${r}_$(date +%Y%m%d_%H%M%S); mkdir -p $OUT; echo $OUT >> synth/out/LATEST_V3CGATE
  for sc in alt_1000ms alt_200ms hidden_ai384 late_trap markov_1000ms_s2 markov_300ms_s1 steady_ai384_L250 alt_long_250 hidden_ai384_L1000 longmix_s4 churn_10ms_s5 alt_50ms steady_overlap hidden_overlap churn_100ms_s6; do
    python synth/control.py --scen $sc --policy kguarded --kest v3c --kbuf 4 --out $OUT --tag ${sc}_kg_v3c 2>&1 | grep -E 'TRIP|Error|Traceback'
  done
done
echo "== live done $(date)"
KSTREAM_BUF_KB=8 python synth/real_control.py --workloads qe --policies none none_traced --repeats 2 --out synth/out/qebuf8_$(date +%Y%m%d_%H%M%S) 2>&1 | grep -E '^\{|TRIP|Traceback' | cut -c1-200
echo "== queue done $(date)"
