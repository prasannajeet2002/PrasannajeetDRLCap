#!/bin/bash
# Week 1: two more repeats of the final phasebench comparison (run_kernel.sh), one output folder each.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study
for r in 2 3; do
  OUT=synth/out/kernel2r${r}_$(date +%Y%m%d_%H%M%S); mkdir -p $OUT
  echo "== repeat $r -> $OUT $(date)"
  bash synth/run_kernel.sh $OUT || { echo "stopped at repeat $r"; exit 1; }
  echo $OUT > synth/out/LATEST_KERNEL2_R${r}
done
echo "== done $(date)"
