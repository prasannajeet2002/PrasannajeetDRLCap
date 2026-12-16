#!/bin/bash
# Week 2 GPU queue (GPU 1). Waits for queue_week1b.sh, then:
# 1. reference runs for the 8 new programs, into the existing record folder   (~30 min)
# 2. estimator test data: policy sched (preset cap cycle, tracer on) on all 26 programs   (~20 min)
# 3. live comparison on the 8 new programs: none, none+trace, guarded (NVML), kguarded, oracle_guarded, 3 repeats  (~90 min)
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study
while pgrep -f queue_week1b.sh >/dev/null; do sleep 30; done
REC=synth/out/record_20261210_090620
echo "== step 1 $(date)"; python synth/record.py --scen churn_10ms_s5,churn_100ms_s6,steady_ai384_L250,alt_long_250,hidden_ai384_L1000,longmix_s4,steady_overlap,hidden_overlap --out $REC || exit 1
echo "== step 2 $(date)"; S=synth/out/sched_$(date +%Y%m%d_%H%M%S); mkdir -p $S; echo $S > synth/out/LATEST_SCHED
for sc in $(ls synth/scenarios/*.phases | xargs -n1 basename | sed 's/.phases//'); do
  python synth/control.py --scen $sc --policy sched --out $S --tag ${sc}_sched 2>&1 | grep '^{' | cut -c1-160
  grep -q 'GUARD TRIP' $S/*.log 2>/dev/null && { echo "guard tripped"; exit 1; }
done
echo "== step 3 $(date)"
for r in 1 2 3; do
  OUT=synth/out/v3live_r${r}_$(date +%Y%m%d_%H%M%S); mkdir -p $OUT; echo $OUT >> synth/out/LATEST_V3LIVE
  for sc in $(echo churn_10ms_s5,churn_100ms_s6,steady_ai384_L250,alt_long_250,hidden_ai384_L1000,longmix_s4,steady_overlap,hidden_overlap | tr , ' '); do
    for p in "none --interval 0.3" "none --interval 0.3 --trace" "guarded" "kguarded" "oracle_guarded"; do
      set -- $p; pol=$1; t=""; [[ "$p" == *--trace* ]] && t="_traced"
      python synth/control.py --scen $sc --policy $p --out $OUT --tag ${sc}_${pol}${t} 2>&1 | grep -E '^\{|TRIP|Error' | cut -c1-200
    done
  done
done
echo "== queue done $(date)"
