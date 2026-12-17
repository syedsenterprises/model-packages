#!/usr/bin/env python3
"""Merge the LoRA adapter into Qwen2.5-0.5B-Instruct and upload to
Hugging Face: syedsenterprises/fraud-sms-qwen2.5-0.5b

Token rule: read ONLY from Kaggle Secrets (secret name: HF_TOKEN).
Never hardcode a token, never pass it on the command line, never print it.
Run on Kaggle after train.py, with the HF_TOKEN secret attached:
    !python merge_and_upload.py
"""
import argparse
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REPO_ID = "syedsenterprises/fraud-sms-qwen2.5-0.5b"


def kaggle_secret_token():
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        raise SystemExit("kaggle_secrets not available: run this on Kaggle with "
                         "an HF_TOKEN secret attached. Token is never read from "
                         "code, CLI args, or environment.")
    token = UserSecretsClient().get_secret("HF_TOKEN")
    if not token:
        raise SystemExit("Kaggle secret HF_TOKEN is empty; add it in Kaggle "
                         "notebook Settings > Secrets.")
    return token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="/kaggle/working/fraud-sms-lora"
                    if Path("/kaggle/working").exists() else "fraud-sms-lora")
    ap.add_argument("--repo", default=REPO_ID)
    args = ap.parse_args()

    token = kaggle_secret_token()
    print(f"merging {args.adapter} into {BASE_MODEL} ...")
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)

    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="model", exist_ok=True)
    model.push_to_hub(args.repo, token=token)
    tokenizer.push_to_hub(args.repo, token=token)
    readme = Path(__file__).resolve().parent / "README.md"
    if readme.exists():
        api.upload_file(path_or_fileobj=str(readme), path_in_repo="README.md",
                        repo_id=args.repo, repo_type="model")
    print(f"uploaded: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
