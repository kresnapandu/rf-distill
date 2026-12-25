---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
library_name: peft
language:
- en
tags:
- knowledge-distillation
- lora
- telecom
- rf-optimization
- lte
- 5g
pipeline_tag: text-generation
datasets:
- {HF_USER}/rf-distill-kd-data
---

# RF-Distill: Qwen3.5-2B KD adapter for RF KPI root-cause diagnosis

LoRA adapter for [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). Input: a JSON KPI snapshot of one LTE sector (busy-hour radio KPIs, peer medians, optional co-sited 5G NR). Output: a JSON diagnosis with data-quality issues, evidence, reasoning, one of 12 root causes, confidence and recommendations.

Trained by **logit-level knowledge distillation** from [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (AWQ INT4) prompted with a long RF troubleshooting playbook. The student is trained *without* the playbook, so the playbook is distilled into the weights.

Code, data generator and full eval: https://github.com/kresnapandu/rf-distill

## Results (500 held-out synthetic scenarios)

`both` = root cause and every data-quality flag match the rule label. JSON-schema-constrained decoding (vLLM).

| Model | Prompt | both (greedy) | both (sampled) |
|---|---|---|---|
| Teacher Qwen3.8-27B AWQ | playbook | — | 96.0% |
| Qwen3.5-2B base | short | 0% | 0% |
| Qwen3.5-2B base | playbook | 20.4% | 24.0% |
| SFT adapter (α=0) | short | 94.6% | 93.6% |
| **This adapter, KD (α=0.5)** | short | **99.0%** | **98.4%** |

Students beat the teacher because training used only teacher answers that agree with the rule label, and labels come from deterministic rules. This shows the playbook moved into the weights at no accuracy loss; it does not show the 2B model is a better RF engineer than the 27B model. KD vs SFT differs mainly on data-quality flags (`ratio_summed:cqi_avg`: SFT 0/23, KD 23/23).

## Training

- Data: 4,498 rejection-sampled teacher answers (root cause and flags must match the label), with the teacher's top-20 logprobs at every answer token.
- Loss: 0.5 · KL(teacher top-20, renormalized ‖ student) + 0.5 · CE.
- LoRA r=64, alpha=128, dropout 0.05 on all language-model linear layers (67.3M trainable). fp16 base, 2 epochs, LR 2e-4 cosine, effective batch 16, 1× Kaggle T4.

## Use

Use the system prompt from `student/prompt_student.py` in the GitHub repo and `enable_thinking=False`. Best with JSON-schema-constrained decoding (schema in `teacher/prompt.py`).

```python
import json, torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
from peft import PeftModel

base = "Qwen/Qwen3.5-2B"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, "{HF_USER}/rf-distill-qwen3.5-2b-kd").merge_and_unload()

SYSTEM = "..."  # student/prompt_student.py
snapshot = {...}  # one record's "snapshot" from data/scenarios_test.jsonl
msgs = [{"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Diagnose this sector.\n\n" + json.dumps(snapshot)}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=1600, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

## Limitations

- Trained and tested on synthetic scenarios from a rule-based generator; real OSS data has more ambiguity than 12 rule classes.
- v1 does not cover before/after interpretation of network changes.
- Not a substitute for an engineer's review.
