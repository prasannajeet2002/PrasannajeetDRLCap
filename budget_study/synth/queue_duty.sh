#!/bin/bash
# 16 Dec: duty-cycled tracing (cupti/libkernel_stream3.so). ~80 min
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study
export KSTREAM_LIB=libkernel_stream3.so
for duty in 1000,5000 1000,3000; do
  S=synth/out/sched_duty${duty/,/_}_$(date +%Y%m%d_%H%M%S); mkdir -p $S; echo $S >> synth/out/LATEST_SCHED_DUTY
  for sc in steady_ai384 hidden_ai384 markov_1000ms_s2 markov_300ms_s1 alt_long_250 churn_100ms_s6; do
    KSTREAM_DUTY=$duty python synth/control.py --scen $sc --policy sched --kbuf 4 --kest v3g --out $S --tag ${sc}_sched 2>&1 | grep -E 'TRIP|Error|Traceback'
  done
done
echo "== sched done $(date)"
KSTREAM_DUTY=1000,5000 KSTREAM_BUF_KB=4 python synth/real_control.py --workloads qe --policies none none_traced --repeats 2 --out synth/out/qeduty_ovh_$(date +%Y%m%d_%H%M%S) 2>&1 | grep -E '^\{|TRIP|Traceback' | cut -c1-160
echo "== qe overhead done $(date)"
KEST_VARIANT=v3g KSTREAM_DUTY=1000,5000 KSTREAM_BUF_KB=4 python synth/real_control.py --workloads qe --policies kguarded --repeats 2 --out synth/out/qeduty_kg_$(date +%Y%m%d_%H%M%S) 2>&1 | grep -E '^\{|TRIP|Traceback' | cut -c1-200
echo "== queue done $(date)"
