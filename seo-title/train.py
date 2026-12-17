#!/usr/bin/env python3
"""LoRA fine-tune Qwen2.5-0.5B-Instruct as an SEO title/meta generator.

Task: topic + keyword + intent -> JSON {title (<=60 chars),
meta_description (<=150 chars), slug}. No clickbait, no false claims,
no invented statistics.

Kaggle-ready single script (GPU T4). In a Kaggle notebook:
    !pip install -q "transformers>=4.46" "peft>=0.13" "trl>=0.12" datasets accelerate
    # upload dataset.jsonl + eval.jsonl (+ generate_dataset.py) beside this file
    !python train.py
    !python merge_and_upload.py   # HF_TOKEN from Kaggle secret only

0.5B + LoRA fp16 fits a free T4 easily; examples are short (max_length 512).
Adapter only is saved to ./output; eval runs on the held-out eval.jsonl.
"""
import argparse
import json
import os
import re
import subprocess
import sys

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = (
    "You are an SEO title and meta description generator. Given a topic, "
    "keyword, and intent, reply with JSON only: "
    '{"title": ..., "meta_description": ..., "slug": ...}. '
    "Title at most 60 characters, meta description at most 150 characters. "
    "No clickbait, no false claims, no invented statistics."
)
CLICKBAIT = re.compile(
    r"\b(best|top|ultimate|perfect|guaranteed|secret|shocking|amazing|"
    r"incredible|unbelievable|proven|free|cheap|fastest|easiest|"
    r"number one|you won'?t believe)\b|#\d|!!", re.I)
SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def ensure_data(data):
    if os.path.exists(data):
        return
    if os.path.exists("generate_dataset.py"):
        print("dataset.jsonl missing; running generate_dataset.py")
        subprocess.run([sys.executable, "generate_dataset.py"], check=True)
    if not os.path.exists(data):
        raise SystemExit(
            "Upload dataset.jsonl (+ eval.jsonl, generate_dataset.py) "
            "to the Kaggle working directory first.")


def user_text(ex):
    text = ex["instruction"].strip()
    if ex.get("input"):
        text += "\n\n" + ex["input"].strip()
    return text


def load_sft(path, tokenizer):
    rows = {"prompt": [], "completion": []}
    with open(path, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": user_text(ex)}],
                tokenize=False, add_generation_prompt=True)
            rows["prompt"].append(prompt)
            rows["completion"].append(ex["output"].strip() + tokenizer.eos_token)
    return Dataset.from_dict(rows)


def load_model(adapter=None):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16,  # T4: fp16, no bf16
        attn_implementation="sdpa", device_map="auto")
    model.config.use_cache = False
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model, tok


def score_generation(gen, keyword):
    """Return dict of pass/fail checks for one generated string."""
    checks = {"valid_json": False, "keys": False, "title_len": False,
              "meta_len": False, "slug": False, "keyword_in_meta": False,
              "no_stats": False, "no_clickbait": False}
    try:
        out = json.loads(gen.strip())
    except (json.JSONDecodeError, TypeError):
        return checks
    checks["valid_json"] = True
    if set(out) != {"title", "meta_description", "slug"}:
        return checks
    checks["keys"] = True
    title, meta, slug = out["title"], out["meta_description"], out["slug"]
    if not all(isinstance(v, str) for v in (title, meta, slug)):
        return checks
    checks["title_len"] = 0 < len(title) <= 60
    checks["meta_len"] = 0 < len(meta) <= 150
    checks["slug"] = bool(SLUG_RE.match(slug)) and len(slug) <= 60
    checks["keyword_in_meta"] = keyword.lower() in meta.lower()
    blob = f"{title} {meta} {slug}"
    checks["no_stats"] = not re.search(r"\d|%|[$₹€£]", blob)
    checks["no_clickbait"] = not CLICKBAIT.search(blob)
    return checks


def evaluate(model, tok, eval_path):
    if not os.path.exists(eval_path):
        print("No eval file; skipping.")
        return {}
    model.eval()
    tok.padding_side = "left"
    device = next(model.parameters()).device
    examples = [json.loads(l) for l in open(eval_path, encoding="utf-8")]
    totals, passed, failures = {}, 0, []
    for ex in examples:
        keyword = ""
        for line in ex.get("input", "").splitlines():
            if line.lower().startswith("keyword:"):
                keyword = line.split(":", 1)[1].strip()
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": user_text(ex)}],
            tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=160,
                                 do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inputs["input_ids"].shape[1]:],
                         skip_special_tokens=True)
        checks = score_generation(gen, keyword)
        for k, v in checks.items():
            totals[k] = totals.get(k, 0) + int(v)
        if all(checks.values()):
            passed += 1
        elif len(failures) < 3:
            failures.append((ex["input"], gen[:300], checks))
    n = len(examples)
    print(f"\nEVAL full pass (valid JSON, lengths, slug, keyword, "
          f"no stats/clickbait): {passed}/{n} ({100 * passed / n:.1f}%)")
    for k in sorted(totals):
        print(f"  {k}: {totals[k]}/{n} ({100 * totals[k] / n:.1f}%)")
    for inp, gen, checks in failures:
        print("MISS:", inp.replace("\n", " | "), "->", gen, checks)
    return {"pass": passed, "total": n,
            "pass_pct": 100 * passed / n if n else 0,
            "checks": totals}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset.jsonl")
    p.add_argument("--eval", default="eval.jsonl")
    p.add_argument("--output-dir", default="./output")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--eval-base", action="store_true",
                   help="score the untuned base model on eval.jsonl")
    p.add_argument("--eval-adapter", default=None,
                   help="score base + this adapter on eval.jsonl")
    p.add_argument("--no-eval", action="store_true")
    args = p.parse_args()
    ensure_data(args.data)
    if args.eval_base or args.eval_adapter:
        model, tok = load_model(args.eval_adapter)
        print(evaluate(model, tok, args.eval))
        return
    model, tok = load_model()
    ds = load_sft(args.data, tok)
    print(f"Training examples: {len(ds)}")
    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    sft = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=8, gradient_accumulation_steps=2,
        num_train_epochs=args.epochs, learning_rate=2e-4,
        lr_scheduler_type="cosine", logging_steps=10,
        save_strategy="epoch", max_length=512, packing=False,
        completion_only_loss=True, fp16=True, report_to=[], seed=42)
    trainer = SFTTrainer(model=model, args=sft, train_dataset=ds,
                         processing_class=tok)
    trainer.train()
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print(f"Adapter saved to {args.output_dir}")
    if not args.no_eval:
        res = evaluate(model, tok, args.eval)
        with open(os.path.join(args.output_dir, "eval_results.json"),
                  "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
