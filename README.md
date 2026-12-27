# RF-Distill

Logit-level knowledge distillation of RF engineering diagnosis into a small open model.
Teacher: Qwen3.8-27B (AWQ INT4, `cyankiwi/Qwen3.8-27B-AWQ-INT4`), prompted with a long RF troubleshooting playbook. Student: Qwen3.5-2B (same tokenizer), trained without the playbook to match the teacher's token distributions (KL) plus cross-entropy, so the playbook is distilled into the weights.

- Adapter (KD, α=0.5): [crashna/rf-distill-qwen3.5-2b-kd](https://huggingface.co/crashna/rf-distill-qwen3.5-2b-kd)
- Data (scenarios, teacher answers, top-20 logprobs): [crashna/rf-distill-kd-data](https://huggingface.co/datasets/crashna/rf-distill-kd-data)

## Summary

An end-to-end model-engineering project: distill a 27B LLM that needs a long expert prompt into a 2B model that needs none, then quantize, serve and operate it.

**Task.** Input: a JSON KPI snapshot of one LTE sector (busy-hour radio KPIs, peer medians, optional co-sited 5G NR). Output: a JSON diagnosis with data-quality issues, evidence, reasoning, one of 12 root causes, confidence and recommendations.

**What was built**

- **Data.** A synthetic scenario generator: 5,000 KPI snapshots, 12 root-cause classes, and ~18% of records with injected OSS data-quality faults (sentinel values, summed ratios, placeholder zeros, unit mismatches). Labels come from a rule engine; validation finds 0 label mismatches.
- **Teacher.** Qwen3.8-27B (AWQ INT4) on vLLM with tensor parallelism over 2× T4, fp16, JSON-schema-constrained decoding, prompted with a long RF troubleshooting playbook. For every answer token it records the top-20 logprobs: 2.58M tokens over 4,498 answers.
- **Rejection sampling.** An answer is kept only if its root cause and every data-quality flag match the label; failures are resampled (n=4, up to 2 rounds). 4,498 of 4,500 training scenarios accepted. Test answers are first-pass only, so the teacher score is honest: 96.0%.
- **Distillation.** Qwen3.5-2B student, trained without the playbook (context distillation). Loss: 0.5 · KL(teacher top-20, renormalized ‖ student) + 0.5 · CE. LoRA r64 on all language-model linear layers (67.3M trainable), fp16 base with autocast, gradient checkpointing, gradient accumulation 16. An SFT baseline (α = 0) was trained in parallel on the second GPU with identical data, steps and LoRA, so α is the only difference.
- **Evaluation.** 500 held-out scenarios, schema-constrained decoding, greedy and teacher-matched sampling, against the untrained 2B with and without the playbook.
- **Inference.** Merged the adapter, quantized with llm-compressor (W8A8 SmoothQuant + GPTQ, W4A16 GPTQ g128), and benchmarked each variant behind `vllm serve` (TTFT, time per token, throughput at 1/8/32 concurrent requests).
- **Application and LLMOps.** An MCP server exposing the model as agent tools with a rule-engine cross-check; numeric-grounding and self-talk guardrails; OpenTelemetry tracing (GenAI semantic conventions); a label-free monitoring report with drift detection; and a CI release gate on accuracy, per-class recall and guardrail rates.

**Key results (500 held-out test scenarios)**

| | fully correct (root cause + all flags) |
|---|---|
| Qwen3.5-2B, untrained, with playbook | 20.4% |
| Teacher Qwen3.8-27B, with playbook | 96.0% |
| Student, SFT only | 94.6% |
| **Student, KD (logits)** | **99.0%** |

- Logit distillation beats SFT on the same data. The gain is in data-quality detection: summed-ratio CQI (`ratio_summed:cqi_avg`) is caught in 23/23 test cases by KD and 0/23 by SFT. Val KL to the teacher: 0.074 (KD) vs 0.187 (SFT).
- The student exceeds the teacher because it learned only from label-verified teacher answers on a rule-generated task. This shows the playbook moved into the weights with no accuracy loss; it does not show the 2B model is a better RF engineer than the 27B.
- W4A16 keeps 99.0% at 2.41 GB (vs 4.45 GB fp16) and answers one request in 6.4 s vs 16.0 s (2.5×) on a single T4.
- The grounding guardrail found an arithmetic slip that accuracy cannot see (a wrong 2.5 × ISD value with the right root cause). Model `confidence` was "high" on all 500 answers, including the wrong ones, so review is triggered by the cross-check and guardrails instead.

**Stack.** PyTorch, Hugging Face Transformers, PEFT/LoRA, vLLM, llm-compressor, MCP, OpenTelemetry, GitHub Actions. All GPU work on free Kaggle T4s.

| Step | What | Where | Status |
|---|---|---|---|
| 1 | Synthetic KPI scenarios + rule-based labels | `generator/` | done |
| 2 | Teacher generates answers (vLLM, JSON-constrained) | Kaggle T4 | done |
| 3 | Rejection sampling vs labels + teacher top-k logprobs on kept answers | Kaggle T4 | done |
| 4 | Student training: LoRA r64 (fp16 base), loss = α·KL(teacher top-k ‖ student) + (1−α)·CE | Kaggle T4 | done |
| 5 | Eval: student base vs SFT-only vs KD vs teacher; publish | Kaggle / HF | done |
| 6 | Inference: merge KD adapter, quantize (W8A8, W4A16), benchmark accuracy and latency with `vllm serve` | Kaggle T4 | done |
| 7 | Application: MCP server exposing the model as tools, with rule cross-check | `serving/` | done |
| 8 | LLMOps: eval harness + release gate, output guardrails, OpenTelemetry tracing, monitoring report, CI | `ops/`, `.github/` | done |

`claude_reference/` (Claude API) is **inactive**: kept only as a frontier reference (12-scenario pilot scored 12/12). It is not part of the pipeline and refuses to run without `--approved`, which is passed only after the owner approves that specific paid run. `teacher/prompt.py` (playbook + JSON schema) is shared with the open-source teacher.

## Step 1: scenario generator

```powershell
cd generator
python generate.py --n 5000 --seed 42
python validate.py
```

Output: `data/scenarios_train.jsonl` (4,500) and `data/scenarios_test.jsonl` (500). Stdlib only.

### Record

```json
{"id": "rf00017", "split": "test",
 "snapshot": {
   "context": {"area", "band", "txrx", "n_carrier", "bandwidth_mhz_total", "antenna_height_m",
               "isd_m", "planned_rsrp_dbm", "has_5g"},
   "hours_observed": 24,
   "kpi": {"rrc_user", "prb_dl_util_pct", "dl_thr_user_mbps", "cqi_avg", "rsrp_avg_dbm",
           "bad_rsrp_pct", "sinr_avg_db", "poor_quality_pct", "ta_avg_m", "ta_p90_m",
           "cssr_pct", "drop_rate_pct", "availability_pct", "ul_interference_dbm",
           "daily_users", "payload_gb_day", "dou_gb_user"},
   "peer_median": {"rrc_user", "prb_dl_util_pct", "dl_thr_user_mbps", "rsrp_avg_dbm", "payload_gb_day"},
   "nr": null | {"band", "ue_5g_capable_on_4g", "rrc_user", "prb_dl_util_pct", "bad_cov_share", "dl_thr_user_mbps"}},
 "label": {"root_cause": "...", "data_quality_flags": ["sentinel_value:cqi_avg"], "reference_actions": ["..."]}}
```

KPIs are busy-hour values of one 4G sector (daily totals for users/payload). `peer_median` is the median of comparable sectors in the same cluster.

### Classes (rule order in `rules.label`)

| # | root_cause | Rule (simplified) |
|---|---|---|
| 1 | `insufficient_data` | hours_observed < 20 |
| 2 | `dead_or_sleeping_cell` | availability < 80%, or PRB ≥ 99% with zero payload, or zero users and payload |
| 3 | `sector_mapping_error` | 5G conversion k = NR RRC / 5G-capable UEs on 4G > 1 |
| 4 | `config_mismatch` | \|RSRP − planned RSRP\| ≥ 10 dB |
| 5 | `congestion` | PRB ≥ 90% and user throughput < 3 Mbps |
| 6 | `high_load_ok` | PRB ≥ 80% and throughput ≥ 3 Mbps |
| 7 | `overshooting` | TA p90 > 2.5 × ISD and SINR < 3 dB and RSRP ≥ −100 dBm |
| 8 | `coverage_weak` | RSRP < −100 dBm or share of MR < −105 dBm ≥ 20% |
| 9 | `interference_quality` | RSRP ≥ −95 dBm and SINR < 3 dB |
| 10 | `weak_5g_footprint` | 5G bad-coverage share ≥ 0.4 and k < 0.4 |
| 11 | `low_demand` | users ≤ 50% of peer while throughput ≥ 85%, PRB ≤ peer + 10 pt, RSRP ≥ peer − 2 dB |
| 12 | `normal` | none of the above |

### Data-quality noise (~18% of records)

Injected only into KPIs that do not decide the record's class, so the label stays derivable:

| Flag | Example |
|---|---|
| `sentinel_value` | `cqi_avg = -62749.18`, `drop_rate_pct = -1` |
| `ratio_summed` | `cqi_avg > 15`, `cssr_pct > 100` (rate summed instead of ΣNUM/ΣDENUM) |
| `placeholder_zero` | `rsrp_avg_dbm = 0` (not measured) |
| `unit_mismatch` | `prb_dl_util_pct` written as a 0–1 ratio |

`validate.py` checks that `detect_quality_issues()` finds exactly the injected flags and that the cleaned snapshot re-labels to the stored class (current run: 0 mismatches of 5,000).

### Not in v1

Before/after interpretation of interventions (capacity vs coverage upgrades, 5G on-air effects) is planned for v2.

## Results (500 held-out test scenarios)

`both` = root_cause and every data-quality flag (type and field) match the rule label. All runs use the same JSON-schema-constrained decoding (vLLM). "sampled" = T 0.7, top_p 0.8, top_k 20, the teacher's own setting; the teacher score is its first sample (no rejection).

| Model | Prompt | Decode | valid JSON | root_cause | flags | both | tok/s (1×T4) |
|---|---|---|---|---|---|---|---|
| Teacher Qwen3.8-27B AWQ | playbook | sampled | 500 | 97.0% | — | 96.0% | ~76 (2×T4, TP=2) |
| Qwen3.5-2B base | short | greedy | 0 | 0% | 0% | 0% | 935 |
| Qwen3.5-2B base | short | sampled | 63 | 1.6% | 0.2% | 0% | 855 |
| Qwen3.5-2B base | playbook | greedy | 494 | 24.4% | 81.8% | 20.4% | 540 |
| Qwen3.5-2B base | playbook | sampled | 491 | 29.2% | 79.6% | 24.0% | 537 |
| SFT (α=0) | short | greedy | 500 | 99.2% | 95.4% | 94.6% | 908 |
| SFT (α=0) | short | sampled | 500 | 98.2% | 95.4% | 93.6% | 866 |
| **KD (α=0.5)** | short | greedy | 500 | 99.0% | **100%** | **99.0%** | 908 |
| **KD (α=0.5)** | short | sampled | 500 | 98.4% | **100%** | **98.4%** | 862 |

Training (same data, steps, LoRA; only α differs), held-out val at step 500: SFT CE 0.221 / KL-to-teacher 0.187; KD CE 0.214 / KL 0.074.

Observations:

- The base 2B model cannot do the task: with the short prompt it never closes the JSON (hits the 2,000-token cap); with the full playbook it reaches 20–24%.
- Both trained students beat the playbook-prompted teacher on this test. Training used only rejection-sampled teacher answers that agree with the rule label, so the students learned a filtered (cleaner) distribution, and the task is generated by deterministic rules. This shows distillation moved the long playbook from the prompt into the weights at no accuracy loss; it does not show the 2B model is a better RF engineer than the 27B model.
- KD vs SFT differs mainly on data-quality flags. SFT missed all 23 test cases of `ratio_summed:cqi_avg` (CQI above 15, a summed ratio; 132 of 4,498 training answers), KD got 23/23. Root-cause accuracy is the same within noise (≤ 4 cases of 500).
- Remaining root-cause errors (KD greedy, 5): `low_demand → normal` ×4, `config_mismatch → normal` ×1, all boundary cases of a threshold rule.
- The student needs no playbook in its prompt, and a single T4 serves ~900 output tok/s vs ~76 for the teacher on two T4s.

Raw predictions: `kaggle/student_eval_result/pred_{variant}_{greedy|sampled}.jsonl`; summaries: `summary_{variant}.json`.

## Step 6: inference (quantization and serving benchmark)

Kernel `kaggle/inference_bench_template.py` (built by `build_inference_bench.py`): merge the KD adapter into fp16 weights, then quantize with llm-compressor (GPTQ; vision tower and `lm_head` kept fp16). Calibration = 256 **train** prompts answered by the merged model itself (test scenarios never used). Every variant is served with `vllm serve` (OpenAI API, JSON-schema structured output, greedy) on one T4, one variant at a time; the client streams, so TTFT and per-token time are measured at the API.

Stack: vLLM 0.36.0, llm-compressor 0.15.0, compressed-tensors 0.20.1, transformers 5.20.2, torch 2.14.0.

| Variant | Disk | both (500 test) | c=1 e2e p50 | c=1 TPOT | c=1 tok/s | c=8 tok/s | c=32 tok/s | c=32 e2e p95 |
|---|---|---|---|---|---|---|---|---|
| fp16 (merged) | 4.45 GB | 99.0% | 16.0 s | 28.7 ms | 34 | 320 | 657 | 33.8 s |
| W8A8 INT8 (SmoothQuant + GPTQ) | 3.08 GB | 99.6% | 9.5 s | 15.9 ms | 62 | 374 | 799 | 27.7 s |
| **W4A16 (GPTQ, g128)** | **2.41 GB** | 99.0% | **6.4 s** | **10.5 ms** | **93** | **497** | **836** | 28.1 s |

c = concurrent requests (c=1: 32 requests, c=8 and 32: 96 requests). Mean answer ≈ 580 tokens. TTFT p50 is 0.13–0.26 s for every variant (prompt ≈ 500 tokens). Disk includes the vision tower (kept fp16), which the text task never uses.

Observations:

- Quantization costs no accuracy here. Errors: fp16 5, W8A8 2, W4A16 5 of 500; root cause is identical to fp16 on 495 (W8A8) and 492 (W4A16) cases. The differences are boundary cases of a threshold rule and are within noise; W8A8 is not "better" than fp16.
- At low concurrency decoding is memory-bound, so fewer bytes per weight means faster tokens: W4A16 answers one request in 6.4 s vs 16.0 s for fp16 (2.5×).
- The gap narrows under load (836 vs 657 tok/s at c=32, 1.3×) as the GPU becomes compute-bound; at c=32 TTFT p95 rises to 3–4 s because requests queue for prefill.
- GPU memory reads ~12 GB for every variant because vLLM pre-allocates 85% of the T4 for KV cache; the weight savings go to KV cache (more concurrent sequences), not to a smaller footprint.
- Choice for serving: W4A16 (smallest, fastest at every concurrency tested, same accuracy). Single-user latency of ~6 s per diagnosis is dominated by the ~580-token explanation; a shorter output format would cut it proportionally.

Raw: `kaggle/inference_bench_result/bench_{variant}.json`, `pred_{variant}.jsonl`, `server_{variant}.log`.

## Step 7: MCP server (`serving/`)

The KD student is exposed to agents through an [MCP](https://modelcontextprotocol.io) server. The model runs behind any OpenAI-compatible endpoint; the MCP server adds input validation, JSON-schema validation with one retry, and a cross-check against the rule engine.

| Tool | What it does | Calls the model |
|---|---|---|
| `check_snapshot` | Missing or mistyped fields (blocking) and data-quality issues (non-blocking) | no |
| `diagnose_sector` | Full JSON diagnosis + latency + cross-check (`agree` or `REVIEW`) | yes |
| `diagnose_sectors` | Up to 200 sectors concurrently; counts per root cause, ids needing review | yes |
| `explain_root_cause` | Playbook rule (check order, thresholds) and standard actions for a class | no |
| `backend_status` | Is the model endpoint reachable, which models it serves | no |

Resources: `rf://playbook`, `rf://schema`, `rf://example-snapshot`. Prompt: `triage_sectors`.

The cross-check is a guardrail, not a second opinion of equal weight: on this synthetic task the rules define the label, so any disagreement is a model error. On real OSS data the rules cover only the 12 textbook patterns, so `REVIEW` means "a human should look", not "the model is wrong".

### 1. Serve the model

GPU with vLLM, LoRA adapter applied on the fly (no merged weights needed):

```bash
pip install vllm
vllm serve Qwen/Qwen3.5-2B --served-model-name rf-distill --enable-lora \
  --lora-modules rf-distill=crashna/rf-distill-qwen3.5-2b-kd --max-lora-rank 64 \
  --max-model-len 4096 --limit-mm-per-prompt '{"image": 0, "video": 0}' --port 8000
```

With `--lora-modules`, requests must name the adapter, so keep `RF_DISTILL_MODEL=rf-distill` (the default).

No GPU: `python serving/mock_backend.py --port 8000` answers with the rule engine in the model's format. It is not the model; it exists to test the MCP plumbing.

### 2. Run the MCP server

```bash
pip install -r serving/requirements.txt
python serving/server.py                      # stdio
python serving/server.py --http --port 8765   # streamable HTTP at /mcp
```

Environment: `RF_DISTILL_BASE_URL` (default `http://127.0.0.1:8000/v1`), `RF_DISTILL_MODEL` (default `rf-distill`), `RF_DISTILL_API_KEY`, `RF_DISTILL_TIMEOUT_S` (default 120).

Add it to Claude Code:

```bash
claude mcp add rf-distill --env RF_DISTILL_BASE_URL=http://127.0.0.1:8000/v1 -- python serving/server.py
```

### 3. Tests

```bash
python -m pytest -q
```

19 tests (`serving/tests/`), no GPU needed. MCP server (11), against the mock backend: tool/resource listing, agreement with labels, rule engine = labels on all 500 test scenarios, `REVIEW` on wrong answers, blocking vs non-blocking input errors, invalid-JSON retry, unreachable backend, and an end-to-end run with real processes (HTTP mock backend + MCP server over stdio). LLMOps (8): see Step 8.

## Step 8: LLMOps (`ops/`)

| Piece | File | What it does |
|---|---|---|
| Eval harness | `ops/eval.py` | Scores a prediction file, or runs the 500 test scenarios through a live endpoint with the MCP server's own client. Per-class precision/recall, confusions, guardrail rates, confidence distribution, latency |
| Release gate | `ops/eval_gate.json`, `ops/baseline.json` | Floors (valid JSON 100%, both ≥ 98%, root_cause ≥ 98%, every class recall ≥ 85%, ungrounded answers ≤ 2%, self-talk ≤ 10%) plus regression vs the served W4A16 baseline (both may drop ≤ 1 pt). Exit 1 on failure |
| Guardrails | `serving/guards.py` | Run on every answer in the MCP server (`guards.status` pass/warn) and in eval. **Numeric grounding**: every number in `evidence` must be a snapshot value, a playbook threshold, or a quantity the playbook derives (k, TA/ISD, 2.5×ISD, RSRP − planned, ratios to peer). **Self-talk**: scratch-pad text ("Wait, let me re-read…") leaking into evidence |
| Tracing | `serving/telemetry.py` | OpenTelemetry spans: `rf.diagnose` (root cause, cross-check, guard status) with a child `chat <model>` span using GenAI semantic conventions (model, token usage, temperature, attempt, `invalid_json` event). Export to any OTLP backend (`OTEL_EXPORTER_OTLP_ENDPOINT`: Langfuse, Phoenix, Jaeger, Tempo) or to a JSONL file (`RF_DISTILL_TRACE_FILE`) |
| Monitoring | `ops/trace_report.py` | From the span log, without labels: error rate by stage, REVIEW rate, guard-warning rate, retry rate, latency p50/p95, output tokens, and drift of the predicted root-cause mix vs the training label mix (total variation distance). Exit 1 when an alert fires |
| CI | `.github/workflows/ci.yml` | On every push/PR: all tests, then the eval gate on the served model's committed predictions, summary written to the job page |

CI has no GPU, so it gates the committed predictions of the model that is actually served (W4A16, from the Step 6 kernel); a new model version must ship its `pred_*.jsonl` from Kaggle and pass the same gate. `ops/eval.py --endpoint` runs the identical check against a live server.

```bash
python ops/eval.py --pred kaggle/inference_bench_result/pred_w4a16.jsonl          # gate, exit 0/1
python ops/eval.py --endpoint http://127.0.0.1:8000/v1 --out runs/pred.jsonl      # live endpoint
RF_DISTILL_TRACE_FILE=traces/spans.jsonl python serving/server.py                 # trace to file
python ops/trace_report.py traces/spans.jsonl --since-hours 24                    # monitoring report
```

Gate results on the committed predictions:

| Model | both | ungrounded answers | self-talk | Gate |
|---|---|---|---|---|
| W4A16 (served, baseline) | 99.0% | 0.0% | 6.6% | PASS |
| W8A8 | 99.6% | 0.4% | 5.2% | PASS |
| fp16 | 99.0% | 0.2% | 6.4% | PASS |
| SFT (α=0, Step 5) | 94.6% | — | — | **FAIL** (both, regression) |

Observations:

- The grounding guard found a real arithmetic slip the accuracy metric cannot see: fp16 on `rf01058` wrote "2.5 × 1619 m (3547.5 m)" (correct: 4047.5 m) and still reached the right root cause. W4A16 has no such case on the test set. On synthetic perturbations (a quoted KPI inflated by 10–40%) the guard catches about 70%; misses land near another legitimate value.
- About 6% of answers leak self-correction text into `evidence`, inherited from the teacher. Not an accuracy problem, but visible to an engineer reading the report; the gate caps it so it cannot grow unnoticed.
- `confidence` is "high" on all 500 answers, including the 5 wrong ones, so it carries no signal. Use the cross-check and guardrails as the review trigger, not the model's confidence.
