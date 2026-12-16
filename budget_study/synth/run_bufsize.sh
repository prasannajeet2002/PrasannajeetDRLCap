#!/bin/bash
# Tracer delivery test (14 Dec): smaller CUPTI buffers (KSTREAM_BUF_KB) on long-kernel and fast programs, policy sched. ~15 min
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study
for kb in 4 1; do
  S=synth/out/sched_buf${kb}_$(date +%Y%m%d_%H%M%S); mkdir -p $S; echo $S >> synth/out/LATEST_SCHED_BUF
  for sc in steady_ai384_L250 alt_long_250 hidden_ai384_L1000 longmix_s4 steady_ai384 churn_10ms_s5; do
    KSTREAM_BUF_KB=$kb python synth/control.py --scen $sc --policy sched --out $S --tag ${sc}_sched 2>&1 | grep -E '^\{|TRIP|Error' | cut -c1-200
  done
done
echo "== done $(date)"
