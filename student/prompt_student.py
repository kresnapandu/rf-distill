"""Student prompt: short instruction, no playbook.

The student never sees the RF playbook, thresholds or check order the teacher was given.
It must learn them from the teacher's answers and logits (context distillation).
The same prompt is used for training and evaluation, for every student variant.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "teacher"))
import prompt as teacher_prompt  # noqa: E402

SCHEMA = teacher_prompt.SCHEMA

SYSTEM = (
    "You are an RF optimization engineer for a 4G/5G mobile network. "
    "Diagnose one LTE sector from its KPI snapshot. Return JSON only with the fields "
    "data_quality, evidence, reasoning, root_cause, confidence, recommendations, in that order. "
    "root_cause is one of: " + ", ".join(SCHEMA["properties"]["root_cause"]["enum"]) + "."
)


def user_message(snapshot):
    return teacher_prompt.user_message(snapshot)


def messages(snapshot):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(snapshot)}]


if __name__ == "__main__":
    print(SYSTEM)
    print(json.dumps(SCHEMA)[:200])
