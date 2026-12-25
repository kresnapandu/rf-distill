---
license: apache-2.0
language:
- en
tags:
- knowledge-distillation
- telecom
- rf-optimization
- synthetic
size_categories:
- 1K<n<10K
---

# RF-Distill KD data

Data for logit-level knowledge distillation of RF (LTE/5G) KPI root-cause diagnosis. All scenarios are synthetic (rule-based generator); no operator data.

Code: https://github.com/kresnapandu/rf-distill · Student adapter: [{HF_USER}/rf-distill-qwen3.5-2b-kd](https://huggingface.co/{HF_USER}/rf-distill-qwen3.5-2b-kd)

## Files

- `scenarios/scenarios_{train,test}.jsonl`: 4,500 / 500 KPI snapshots with rule labels (`root_cause`, `data_quality_flags`, `reference_actions`).
- `teacher/answers_s{1,2}.jsonl`: Qwen3.8-27B (AWQ INT4) answers, JSON-schema-constrained, T 0.7 / top_p 0.8 / top_k 20. Fields: `id, split, pass, sample, label, answer, text, rc_ok, flags_ok, accepted, finish, n_tok`. `accepted` = root cause and flags match the label (used for training). Test rows are first-pass only.
- `teacher/topk_s*_NNN.npz`: teacher top-20 logprobs for every token of each accepted train answer. Keys: `ids`, `offsets` (per-answer start into the token arrays), `token_ids` [T] int32, `topk_ids` [T,20] int32, `topk_logprobs` [T,20] float16.

Teacher pass-1 accuracy on test: root cause 97.0%, root cause + flags 96.0%.
