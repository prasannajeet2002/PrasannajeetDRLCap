#!/bin/bash
# Week 1 queue, part 2 (after the characterize fix): characterise all kinds, then tracer overhead on real programs.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study/synth
echo "== step 3 $(date)"; python pb.py characterize || exit 1
echo "== step 4 $(date)"; python real_control.py --policies none none_traced --repeats 3 --out out/realoverhead_$(date +%Y%m%d_%H%M%S) || exit 1
echo "== queue done $(date)"
