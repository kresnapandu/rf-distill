"""Build the Kaggle kernel folder for the open-source teacher pilot.

Embeds the playbook (teacher/prompt.py), the JSON schema and a stratified sample of
training scenarios into one self-contained script, so the kernel needs no dataset.

  python build_teacher_pilot.py --per_class 2
  powershell -File kg.ps1 kernels push -p teacher_pilot --accelerator NvidiaTeslaT4
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "teacher"))
import prompt  # noqa: E402

TEMPLATE = os.path.join(HERE, "teacher_pilot_template.py")
OUT_DIR = os.path.join(HERE, "teacher_pilot")
KERNEL_SLUG = "rf-distill-teacher-pilot"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--user", default="kresnapandu")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(HERE, "..", "data", "scenarios_train.jsonl"), encoding="utf-8")]
    rng = random.Random(a.seed)
    by = {}
    for r in rows:
        by.setdefault(r["label"]["root_cause"], []).append(r)
    picks = []
    for c in sorted(by):
        pool = by[c][:]
        rng.shuffle(pool)
        noisy = [r for r in pool if r["label"]["data_quality_flags"]]
        clean = [r for r in pool if not r["label"]["data_quality_flags"]]
        sel = (noisy[:1] + clean)[: a.per_class] if noisy else clean[: a.per_class]
        picks += sel
    scen = [{"id": r["id"], "snapshot": r["snapshot"], "label": r["label"]} for r in picks]

    src = open(TEMPLATE, encoding="utf-8").read()
    src = (src.replace("__SYSTEM__", repr(prompt.SYSTEM))
              .replace("__SCHEMA__", "json.loads(" + repr(json.dumps(prompt.SCHEMA)) + ")")
              .replace("__SCENARIOS__", "json.loads(" + repr(json.dumps(scen, ensure_ascii=False)) + ")"))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "teacher_pilot.py"), "w", encoding="utf-8") as f:
        f.write(src)
    meta = {
        "id": f"{a.user}/{KERNEL_SLUG}",
        "title": KERNEL_SLUG,
        "code_file": "teacher_pilot.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"{len(scen)} scenarios ({sum(1 for s in scen if s['label']['data_quality_flags'])} noisy) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
