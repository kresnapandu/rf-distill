"""Upload the KD adapter and the KD dataset to Hugging Face.

Token: HF_TOKEN from the environment; on Windows falls back to the user-level
HF_TOKEN variable (registry). The token is never printed.

    python hf/publish_hf.py            # dry run: show what would be uploaded
    python hf/publish_hf.py --upload   # create public repos and upload
"""
import argparse, glob, json, os, shutil, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KG = ROOT / "kaggle"
MODEL_NAME = "rf-distill-qwen3.5-2b-kd"
DATA_NAME = "rf-distill-kd-data"


def token():
    t = os.environ.get("HF_TOKEN")
    if not t and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                t = winreg.QueryValueEx(k, "HF_TOKEN")[0]
        except OSError:
            pass
    if not t:
        sys.exit("HF_TOKEN not found (environment or user-level variable).")
    return t


def stage_model(d, user):
    src = KG / "student_train_result" / "kd_adapter"
    shutil.copy(src / "adapter_model.safetensors", d)
    cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-2B"
    (d / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    card = (ROOT / "hf" / "model_card.md").read_text(encoding="utf-8").replace("{HF_USER}", user)
    (d / "README.md").write_text(card, encoding="utf-8")
    shutil.copy(KG / "student_train_result" / "train_kd.log", d)


def stage_data(d, user):
    (d / "scenarios").mkdir()
    (d / "teacher").mkdir()
    for f in ("scenarios_train.jsonl", "scenarios_test.jsonl"):
        shutil.copy(ROOT / "data" / f, d / "scenarios")
    for s in ("s1", "s2"):
        shutil.copy(KG / f"full_result_{s}" / f"answers_{s}.jsonl", d / "teacher")
    for f in sorted(glob.glob(str(KG / "kd_ds" / "topk_*.npz"))):
        shutil.copy(f, d / "teacher")
    card = (ROOT / "hf" / "dataset_card.md").read_text(encoding="utf-8").replace("{HF_USER}", user)
    (d / "README.md").write_text(card, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi(token=token())
    user = api.whoami()["name"]
    with tempfile.TemporaryDirectory() as tmp:
        md, dd = Path(tmp, "model"), Path(tmp, "data")
        md.mkdir(); dd.mkdir()
        stage_model(md, user)
        stage_data(dd, user)
        for name, d in ((f"{user}/{MODEL_NAME}", md), (f"{user}/{DATA_NAME}", dd)):
            files = sorted(p for p in d.rglob("*") if p.is_file())
            mb = sum(p.stat().st_size for p in files) / 1e6
            print(f"{name}: {len(files)} files, {mb:.0f} MB")
        if not a.upload:
            print("dry run; pass --upload to publish")
            return
        api.create_repo(f"{user}/{MODEL_NAME}", repo_type="model", private=False, exist_ok=True)
        api.upload_folder(folder_path=md, repo_id=f"{user}/{MODEL_NAME}", repo_type="model",
                          commit_message="KD adapter (alpha=0.5) for Qwen3.5-2B")
        api.create_repo(f"{user}/{DATA_NAME}", repo_type="dataset", private=False, exist_ok=True)
        api.upload_folder(folder_path=dd, repo_id=f"{user}/{DATA_NAME}", repo_type="dataset",
                          commit_message="Scenarios, teacher answers and top-20 logprobs")
        print(f"https://huggingface.co/{user}/{MODEL_NAME}")
        print(f"https://huggingface.co/datasets/{user}/{DATA_NAME}")


if __name__ == "__main__":
    main()
