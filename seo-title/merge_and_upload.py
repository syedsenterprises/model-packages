#!/usr/bin/env python3
"""Merge the seo-title LoRA adapter into Qwen2.5-0.5B-Instruct and
upload the merged model to Hugging Face:
    syedsenterprises/seo-title-qwen2.5-0.5b

Token: Kaggle secret ONLY. Add a Kaggle secret named HF_TOKEN
(Add-ons -> Secrets) and enable it for the notebook. The token is
never hardcoded, read from the environment, or printed.

Usage (Kaggle, after train.py): python merge_and_upload.py [--adapter ./output]
"""
import argparse
import os
import shutil

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REPO = "syedsenterprises/seo-title-qwen2.5-0.5b"


def get_token():
    """HF token from the Kaggle secret HF_TOKEN, and nowhere else."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="./output")
    p.add_argument("--repo", default=DEFAULT_REPO)
    p.add_argument("--out", default="./merged_model")
    args = p.parse_args()
    token = get_token()
    if not token:
        raise SystemExit(
            "HF_TOKEN Kaggle secret not available: add a Kaggle secret "
            "named HF_TOKEN (Add-ons -> Secrets), enable it for this "
            "notebook, and rerun. No other token source is used.")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16,
        attn_implementation="sdpa", device_map="auto")
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    if os.path.exists("README.md"):  # model card, score filled in by hand
        shutil.copy("README.md", os.path.join(args.out, "README.md"))
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo, exist_ok=True)
    api.upload_folder(folder_path=args.out, repo_id=args.repo)
    print("Live at: https://huggingface.co/" + args.repo)


if __name__ == "__main__":
    main()
