"""Build the Kaggle scenario dataset and one kernel folder per shard for the full teacher run.

  python build_teacher_full.py
  powershell -File kg.ps1 datasets create -p scenarios_ds          (first time; later: datasets version -m msg)
  powershell -File kg.ps1 kernels push -p teacher_full_s1 --accelerator NvidiaTeslaT4
  powershell -File kg.ps1 kernels push -p teacher_full_s2 --accelerator NvidiaTeslaT4

Shard 1: train[0:2250]. Shard 2: train[2250:4500] + test[0:500] (test is pass 1 only, for the teacher score).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "teacher"))
import prompt  # noqa: E402

TEMPLATE = os.path.join(HERE, "teacher_full_template.py")
DATA = os.path.join(HERE, "..", "data")
DS_SLUG = "rf-distill-scenarios"
SHARDS = {
    "s1": [["train", 0, 2250]],
    "s2": [["train", 2250, 4500], ["test", 0, 500]],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="kresnapandu")
    a = ap.parse_args()

    ds = os.path.join(HERE, "scenarios_ds")
    os.makedirs(ds, exist_ok=True)
    for split in ("train", "test"):
        shutil.copy(os.path.join(DATA, f"scenarios_{split}.jsonl"), ds)
    with open(os.path.join(ds, "dataset-metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"title": DS_SLUG, "id": f"{a.user}/{DS_SLUG}", "licenses": [{"name": "CC0-1.0"}]}, f, indent=2)

    sha = hashlib.sha256((prompt.SYSTEM + json.dumps(prompt.SCHEMA)).encode()).hexdigest()[:12]
    src0 = open(TEMPLATE, encoding="utf-8").read()
    for shard, jobs in SHARDS.items():
        src = (src0.replace("__SHARD__", repr(shard))
                   .replace("__JOBS__", repr(jobs))
                   .replace("__PROMPT_SHA__", repr(sha))
                   .replace("__SYSTEM__", repr(prompt.SYSTEM))
                   .replace("__SCHEMA__", "json.loads(" + repr(json.dumps(prompt.SCHEMA)) + ")"))
        out = os.path.join(HERE, f"teacher_full_{shard}")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "teacher_full.py"), "w", encoding="utf-8") as f:
            f.write(src)
        slug = f"rf-distill-teacher-{shard}"
        meta = {"id": f"{a.user}/{slug}", "title": slug, "code_file": "teacher_full.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                "dataset_sources": [f"{a.user}/{DS_SLUG}"], "competition_sources": [], "kernel_sources": [],
                "model_sources": []}
        with open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"{shard}: {jobs} -> {out}")
    print(f"prompt sha {sha}; dataset -> {ds}")


if __name__ == "__main__":
    main()
