#!/bin/bash
# Week 1 GPU queue (GPU 1 only). Starts after run_repeats.sh (PID $1) ends.
# 1. check the v3 binary times old kinds like v2, then switch to it
# 2. calibrate the v3 kinds (long, overlap)        ~3 min
# 3. regenerate test programs, characterise all kinds at 4 clocks   ~10 min
# 4. real programs: tracing overhead, no capping (none vs none_traced, 3 repeats)   ~2.5-3 h
source ~/miniconda3/etc/profile.d/conda.sh; conda activate prasannajeet_env
cd /home/drl/project/drlcap/budget_study/synth
while kill -0 $1 2>/dev/null; do sleep 30; done
grep -q "== done" out/repeats_*.log || { echo "repeats did not finish cleanly; stopping"; exit 1; }
echo "== step 1 $(date)"
export CUDA_VISIBLE_DEVICES=GPU-16e1da48-3185-15f7-c3fe-f48c4502a770
for b in ./phasebench ./phasebench_v3; do for k in "fma 300 20000 0" "ai 300 384 11854344" "ai 300 0 12582912"; do echo "$b $k: $($b calibrate $k)"; done; done
cp -n phasebench phasebench_v2 && cp phasebench_v3 phasebench
echo "== step 2 $(date)"; python pb.py calibrate_v3 || exit 1
echo "== step 3 $(date)"; python scenarios.py | tail -12; python pb.py characterize || exit 1
echo "== step 4 $(date)"; python real_control.py --policies none none_traced --repeats 3 --out out/realoverhead_$(date +%Y%m%d_%H%M%S) || exit 1
echo "== queue done $(date)"
