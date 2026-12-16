#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study/synth
while pgrep -f "real_control.py --policies none none_traced" >/dev/null; do sleep 30; done
python launch_test.py; echo "== done $(date)"
