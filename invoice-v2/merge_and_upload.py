#!/usr/bin/env python3
"""Merge the invoice-v2 LoRA adapter into the base model and upload to HF.

Run on Kaggle AFTER train.py. The HF token is read ONLY from the Kaggle
secret named HF_TOKEN (Add-ons -> Secrets). It is never hardcoded, never
read from the environment, and never printed.
"""
import os
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REPO_ID = "syedsenterprises/invoice-extraction-v2-qwen2.5-0.5b"
ADAPTER_CANDIDATES = ["/kaggle/working/invoice-v2-lora", "invoice-v2-lora",
                      str(Path(__file__).resolve().parent / "invoice-v2-lora")]
MERGED_DIR = "/kaggle/working/invoice-v2-merged" if os.path.isdir("/kaggle/working") \
    else "invoice-v2-merged"


def kaggle_hf_token() -> str:
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError as exc:
        raise RuntimeError(
            "kaggle_secrets not available: run this on Kaggle with the "
            "HF_TOKEN secret attached (Add-ons -> Secrets).") from exc
    token = UserSecretsClient().get_secret("HF_TOKEN")
    if not token:
        raise RuntimeError("Kaggle secret HF_TOKEN is empty.")
    return token


def find_adapter() -> str:
    for cand in ADAPTER_CANDIDATES:
        if (Path(cand) / "adapter_config.json").exists():
            return cand
    raise FileNotFoundError(f"No adapter_config.json in {ADAPTER_CANDIDATES}; run train.py first.")


def main():
    token = kaggle_hf_token()
    adapter = find_adapter()
    print(f"merging adapter {adapter} into {BASE_MODEL}")

    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, adapter)
    model = model.merge_and_unload()
    model.save_pretrained(MERGED_DIR, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.save_pretrained(MERGED_DIR)

    readme = Path(__file__).resolve().parent / "README.md"
    if readme.exists():
        (Path(MERGED_DIR) / "README.md").write_text(
            readme.read_text(encoding="utf-8"), encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(REPO_ID, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=MERGED_DIR, repo_id=REPO_ID, repo_type="model",
                      commit_message="Invoice extraction v2: Qwen2.5-0.5B LoRA merged (synthetic data)")
    print(f"uploaded to https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
