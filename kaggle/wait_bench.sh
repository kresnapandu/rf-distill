#!/bin/bash
# Poll the inference-bench kernel; when terminal, download logs/json/jsonl only (not the model weights).
cd /d/VGRID/rf_distill/kaggle
K="powershell -NoProfile -ExecutionPolicy Bypass -File kg.ps1"
while true; do
  sleep ${1:-180}
  st=$($K kernels status kresnapandu/rf-distill-inference-bench 2>&1)
  if echo "$st" | grep -qE "COMPLETE|ERROR|CANCEL"; then
    echo "$st"
    for i in 1 2 3; do $K kernels output kresnapandu/rf-distill-inference-bench -p inference_bench_result \
      --file-pattern '\.(json|jsonl|txt|log)$' >/dev/null 2>&1 && break; sleep 30; done
    ls inference_bench_result
    exit 0
  fi
done
