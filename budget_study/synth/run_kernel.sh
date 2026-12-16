#!/bin/bash
# Kernel-timing estimate (kest.py) vs NVML estimate vs oracle, guarded rule, same session.
OUT=$1
for sc in alt_200ms alt_1000ms late_trap hidden_ai384 markov_300ms_s1 markov_1000ms_s2; do
  for p in "none --interval 0.3" "none --interval 0.3 --trace" "guarded" "kguarded" "kprobe" "oracle_guarded"; do
    set -- $p; pol=$1; t=""; [[ "$p" == *--trace* ]] && t="_traced"
    python synth/control.py --scen $sc --policy $p --out $OUT --tag ${sc}_${pol}${t} 2>&1 | grep '^{' | cut -c1-200
    if grep -q 'GUARD TRIP' $OUT/*.log 2>/dev/null; then echo "guard tripped"; exit 1; fi
  done
done
exit 0
