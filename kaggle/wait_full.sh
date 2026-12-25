#!/bin/bash
# Poll both shard kernels; download each one's output when it reaches a terminal state.
cd /d/VGRID/rf_distill/kaggle
K="powershell -NoProfile -ExecutionPolicy Bypass -File kg.ps1"
left="${1:-s1 s2}"
while [ -n "$left" ]; do
  sleep 300
  for s in $left; do
    st=$($K kernels status kresnapandu/rf-distill-teacher-$s 2>&1)
    if echo "$st" | grep -qE "COMPLETE|ERROR|CANCEL"; then
      echo "$s: $st"
      for i in 1 2 3; do $K kernels output kresnapandu/rf-distill-teacher-$s -p full_result_$s >/dev/null 2>&1 && break; sleep 30; done
      tail -4 full_result_$s/log_$s.txt 2>/dev/null
      exit 0
    fi
  done
done
echo ALL_DONE
