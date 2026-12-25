"""Build Kaggle kernel folders for student training.

  python build_student_train.py            -> student_smoke/ (kd with and without flash-linear-attention, 3 steps)
  python build_student_train.py --fla 1    -> also student_train/ (sft on GPU0, kd on GPU1, full run)
  powershell -File kg.ps1 kernels push -p student_smoke --accelerator NvidiaTeslaT4
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "student"))
import prompt_student  # noqa: E402

TEMPLATE = os.path.join(HERE, "student_train_template.py")


def build(run, workers, user):
    src = (open(TEMPLATE, encoding="utf-8").read()
           .replace("__RUN__", repr(run)).replace("__WORKERS__", repr(workers))
           .replace("__SYSTEM__", repr(prompt_student.SYSTEM)))
    out = os.path.join(HERE, f"student_{run}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "student_train.py"), "w", encoding="utf-8") as f:
        f.write(src)
    slug = f"rf-distill-student-{run}"
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "student_train.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/rf-distill-scenarios", f"{user}/rf-distill-kd-data"],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    with open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(run, workers, "->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="kresnapandu")
    ap.add_argument("--fla", type=int, default=None, help="1/0: build the full training kernel with this kernel choice")
    a = ap.parse_args()
    build("smoke", [["kd", 0, True], ["kd", 1, False]], a.user)
    if a.fla is not None:
        build("train", [["sft", 0, bool(a.fla)], ["kd", 1, bool(a.fla)]], a.user)


if __name__ == "__main__":
    main()
