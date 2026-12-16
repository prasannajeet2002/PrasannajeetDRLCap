#!/bin/bash
# 16 Dec: GROMACS variability test, v3f + 4 KB. 4 repeats with default PME tuning, 4 with -notunepme (~25 min)
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study
export KEST_VARIANT=v3f KSTREAM_BUF_KB=4
python synth/real_control.py --workloads gromacs --policies none kguarded --repeats 4 --out synth/out/gmx_tune_$(date +%Y%m%d_%H%M%S) 2>&1 | grep -E '^\{|TRIP|Traceback' | cut -c1-160
GMX_NOTUNEPME=1 python synth/real_control.py --workloads gromacs --policies none kguarded --repeats 4 --out synth/out/gmx_notune_$(date +%Y%m%d_%H%M%S) 2>&1 | grep -E '^\{|TRIP|Traceback' | cut -c1-160
echo "== queue done $(date)"
