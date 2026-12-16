#!/bin/bash
# Follow-up to the sweep: guarded (rate-bound) shield vs the others, same session.
OUT=$1
for sc in alt_200ms alt_1000ms late_trap hidden_ai384 markov_300ms_s1 markov_1000ms_s2; do
  for p in "none --interval 0.3" "guarded" "oracle_guarded" "adaptive" "fixed --interval 0.3 --margin 1" "oracle --interval 0.3"; do
    set -- $p; pol=$1
    python synth/control.py --scen $sc --policy $p --out $OUT --tag ${sc}_${pol} 2>&1 | grep '^{' | cut -c1-260
    grep -q '"guard": "' $OUT/results.csv 2>/dev/null && { echo "guard tripped"; exit 1; }
  done
done
