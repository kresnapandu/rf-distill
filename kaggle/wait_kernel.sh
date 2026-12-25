#!/bin/bash
# Usage: wait_kernel.sh <kernel-slug> <out-dir>. Polls until terminal, then downloads output.
cd /d/VGRID/rf_distill/kaggle
K="powershell -NoProfile -ExecutionPolicy Bypass -File kg.ps1"
while true; do
  sleep ${3:-120}
  st=$($K kernels status kresnapandu/$1 2>&1)
  if echo "$st" | grep -qE "COMPLETE|ERROR|CANCEL"; then
    echo "$st"
    for i in 1 2 3; do $K kernels output kresnapandu/$1 -p $2 >/dev/null 2>&1 && break; sleep 30; done
    exit 0
  fi
done
