"""Build the Kaggle kernel folder for step 5 evaluation.

  python build_student_eval.py
  powershell -File kg.ps1 kernels push -p student_eval --accelerator NvidiaTeslaT4
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "student"))
sys.path.insert(0, os.path.join(HERE, "..", "teacher"))
import prompt  # noqa: E402
import prompt_student  # noqa: E402

USER = "kresnapandu"


def main():
    src = (open(os.path.join(HERE, "student_eval_template.py"), encoding="utf-8").read()
           .replace("__STUDENT_SYSTEM__", repr(prompt_student.SYSTEM))
           .replace("__TEACHER_SYSTEM__", repr(prompt.SYSTEM))
           .replace("__SCHEMA__", "json.loads(" + repr(json.dumps(prompt.SCHEMA)) + ")"))
    out = os.path.join(HERE, "student_eval")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "student_eval.py"), "w", encoding="utf-8") as f:
        f.write(src)
    meta = {"id": f"{USER}/rf-distill-student-eval", "title": "rf-distill-student-eval",
            "code_file": "student_eval.py", "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True, "dataset_sources": [f"{USER}/rf-distill-scenarios"],
            "competition_sources": [], "kernel_sources": [f"{USER}/rf-distill-student-train"], "model_sources": []}
    with open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("->", out)


if __name__ == "__main__":
    main()
