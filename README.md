# RF-Distill

Logit-level knowledge distillation of RF engineering diagnosis into a small open model.
Teacher: Qwen3.8-27B (AWQ INT4, `cyankiwi/Qwen3.8-27B-AWQ-INT4`), prompted with a long RF troubleshooting playbook. Student: Qwen3.5-2B (same tokenizer), trained without the playbook to match the teacher's token distributions (KL) plus cross-entropy, so the playbook is distilled into the weights.

- Adapter (KD, α=0.5): [crashna/rf-distill-qwen3.5-2b-kd](https://huggingface.co/crashna/rf-distill-qwen3.5-2b-kd)
- Data (scenarios, teacher answers, top-20 logprobs): [crashna/rf-distill-kd-data](https://huggingface.co/datasets/crashna/rf-distill-kd-data)

| Step | What | Where | Status |
|---|---|---|---|
| 1 | Synthetic KPI scenarios + rule-based labels | `generator/` | done |
| 2 | Teacher generates answers (vLLM, JSON-constrained) | Kaggle T4 | done |
| 3 | Rejection sampling vs labels + teacher top-k logprobs on kept answers | Kaggle T4 | done |
| 4 | Student training: LoRA r64 (fp16 base), loss = α·KL(teacher top-k ‖ student) + (1−α)·CE | Kaggle T4 | done |
| 5 | Eval: student base vs SFT-only vs KD vs teacher; publish | Kaggle / HF | done |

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
