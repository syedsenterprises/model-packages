#!/usr/bin/env python3
"""Merge the LoRA adapter into Qwen2.5-1.5B-Instruct and upload to Hugging Face.

Target repo: syedsenterprises/customer-support-qwen2.5-1.5b

Token rule (strict): the Hugging Face token is read ONLY from the Kaggle
secret named HF_TOKEN (Kaggle notebook -> Add-ons -> Secrets). It is never
hardcoded, never read from the environment, never printed, and never saved
to disk. If the Kaggle secret is unavailable this script refuses to upload.

Usage on Kaggle (after train.py):
    python merge_and_upload.py            # merge + upload
    python merge_and_upload.py --check    # verify adapter exists; no token, no upload
"""
import argparse
import shutil
import sys
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
HF_REPO = "syedsenterprises/customer-support-qwen2.5-1.5b"
HERE = Path(__file__).resolve().parent
ADAPTER_DIR = Path("/kaggle/working/customer-support-lora") if Path("/kaggle/working").exists() \
    else HERE / "customer-support-lora"
MERGED_DIR = Path("/kaggle/working/customer-support-merged") if Path("/kaggle/working").exists() \
    else HERE / "customer-support-merged"


def get_hf_token_from_kaggle_secret() -> str:
    """Read HF_TOKEN from Kaggle Secrets only. No env fallback, by design."""
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        sys.exit("ERROR: kaggle_secrets not available. Run this on Kaggle with "
                 "the HF_TOKEN secret attached. Refusing to look for a token elsewhere.")
    try:
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # secret missing / not attached to this notebook
        sys.exit(f"ERROR: could not read Kaggle secret HF_TOKEN ({type(e).__name__}). "
                 "Attach it via Kaggle Add-ons -> Secrets, then re-run.")
    if not token:
        sys.exit("ERROR: Kaggle secret HF_TOKEN is empty.")
    return token


def merge() -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not (ADAPTER_DIR / "adapter_config.json").exists():
        sys.exit(f"ERROR: no LoRA adapter at {ADAPTER_DIR}. Run train.py first.")
    print(f"Merging adapter {ADAPTER_DIR} into {BASE_MODEL} ...")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16, device_map="auto",
    )
    merged = PeftModel.from_pretrained(base, str(ADAPTER_DIR)).merge_and_unload()
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(MERGED_DIR, safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(MERGED_DIR)
    # Ship the model card + data provenance alongside the weights.
    for extra in ("README.md", "dataset.jsonl", "eval.jsonl"):
        src = HERE / extra
        if src.exists():
            shutil.copy(src, MERGED_DIR / extra)
    print(f"Merged model saved to {MERGED_DIR}")
    return MERGED_DIR


def upload(folder: Path) -> None:
    from huggingface_hub import HfApi

    token = get_hf_token_from_kaggle_secret()  # Kaggle secret HF_TOKEN only
    api = HfApi(token=token)
    api.create_repo(repo_id=HF_REPO, repo_type="model", exist_ok=True)
    api.upload_folder(repo_id=HF_REPO, repo_type="model", folder_path=str(folder),
                      commit_message="Upload merged customer-support Qwen2.5-1.5B LoRA model")
    print(f"Uploaded to https://huggingface.co/{HF_REPO}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="only verify the adapter exists; no merge, token, or upload")
    ap.add_argument("--merge-only", action="store_true",
                    help="merge locally but do not upload")
    args = ap.parse_args()

    if args.check:
        ok = (ADAPTER_DIR / "adapter_config.json").exists()
        print(f"adapter dir : {ADAPTER_DIR}")
        print(f"adapter ok  : {ok}")
        print(f"target repo : {HF_REPO}")
        print("token source: Kaggle secret HF_TOKEN only (not read in --check mode)")
        sys.exit(0 if ok else 1)

    folder = merge()
    if args.merge_only:
        print("--merge-only set: skipping upload.")
        return
    upload(folder)


if __name__ == "__main__":
    main()
