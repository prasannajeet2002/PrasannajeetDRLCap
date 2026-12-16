#!/bin/bash
# After queue_week2.sh: per-unit ticks for the 4 long-kernel programs; their tick-5 references
# are moved (not deleted) to record_20261210_090620/tick5_old/; re-record; rerun sched runs.  (~45 min)
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study/synth
while pgrep -f queue_week2.sh >/dev/null; do sleep 30; done
python patch_tick.py || exit 1
REC=out/record_20261210_090620; mkdir -p $REC/tick5_old
for s in steady_ai384_L250 alt_long_250 hidden_ai384_L1000 longmix_s4; do mv $REC/*_${s}_* $REC/tick5_old/ 2>/dev/null; done
grep -v -E "steady_ai384_L250|alt_long_250|hidden_ai384_L1000|longmix_s4" $REC/runs.csv > $REC/runs.csv.new; cp $REC/runs.csv $REC/tick5_old/runs.csv; mv $REC/runs.csv.new $REC/runs.csv
cd ..
echo "== record $(date)"; python synth/record.py --scen steady_ai384_L250,alt_long_250,hidden_ai384_L1000,longmix_s4 --out synth/$REC || exit 1
S=synth/out/sched_long_$(date +%Y%m%d_%H%M%S); mkdir -p $S; echo $S > synth/out/LATEST_SCHED_LONG
echo "== sched $(date)"
for sc in steady_ai384_L250 alt_long_250 hidden_ai384_L1000 longmix_s4; do python synth/control.py --scen $sc --policy sched --out $S --tag ${sc}_sched 2>&1 | grep -E '^\{|TRIP|Error' | cut -c1-160; done
echo "== queue done $(date)"
