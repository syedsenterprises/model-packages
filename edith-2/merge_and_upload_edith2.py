#!/usr/bin/env python3
"""Merge EDITH-2 LoRA adapter into Qwen2.5-1.5B and upload to HF.

Token: HF_TOKEN env var, else Kaggle secret named HF_TOKEN.
Never hardcode or print the token.
Usage (Kaggle): python merge_and_upload.py [--adapter ./output]
"""
import argparse, os
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

def get_token():
    tok = os.environ.get("HF_TOKEN")
    if tok: return tok
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="./output")
    p.add_argument("--repo", default="syedsenterprises/edith-2-qwen2.5-1.5b")
    p.add_argument("--out", default="./merged_model")
    args = p.parse_args()
    token = get_token()
    if not token:
        raise SystemExit("HF_TOKEN not set: add Kaggle secret HF_TOKEN or export it.")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16,
        attn_implementation="sdpa", device_map="auto")
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(args.out); tok.save_pretrained(args.out)
    # model card
    if os.path.exists("README.md"):
        import shutil; shutil.copy("README.md", os.path.join(args.out, "README.md"))
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo, exist_ok=True)
    api.upload_folder(folder_path=args.out, repo_id=args.repo)
    print("Live at: https://huggingface.co/" + args.repo)

if __name__ == "__main__":
    main()
