#!/usr/bin/env python3
"""LoRA fine-tune Qwen2.5-1.5B-Instruct for generic customer-support replies.

Target environment: Kaggle notebook, T4 GPU (16 GB), fp16 (T4 has no bf16).
No tokens are needed or read here: the base model is public.

Kaggle setup:
  1. Upload this package (or at least dataset.jsonl + eval.jsonl) as a
     Kaggle dataset / notebook input, or clone it into the notebook.
  2. Enable GPU T4 x1 and Internet (to download the base model).
  3. pip install -r requirements.txt   (see README)
  4. python train.py
Adapter is saved to /kaggle/working/customer-support-lora on Kaggle,
otherwise ./customer-support-lora.
"""
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LEN = 512
HERE = Path(__file__).resolve().parent
OUTPUT_DIR = Path("/kaggle/working/customer-support-lora") if Path("/kaggle/working").exists() \
    else HERE / "customer-support-lora"


def find_file(name: str) -> Path:
    """Locate dataset/eval next to this script or under Kaggle inputs."""
    candidates = [HERE / name, Path.cwd() / name]
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        candidates += sorted(kaggle_input.rglob(name))
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"{name} not found next to train.py or under /kaggle/input")


def load_rows(name: str) -> list[dict]:
    with find_file(name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_dataset(tokenizer, rows: list[dict]) -> Dataset:
    """Chat-format each row; mask everything except the assistant reply."""
    examples = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": row["instruction"]},
             {"role": "user", "content": row["input"]}],
            tokenize=False, add_generation_prompt=True,
        )
        full = prompt + row["output"] + tokenizer.eos_token
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full, add_special_tokens=False)["input_ids"][:MAX_LEN]
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
        examples["input_ids"].append(full_ids)
        examples["attention_mask"].append([1] * len(full_ids))
        examples["labels"].append(labels[:MAX_LEN])
    return Dataset.from_dict(examples)


def main() -> None:
    if not torch.cuda.is_available():
        print("WARNING: no GPU detected — this script is tuned for a Kaggle T4.")
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_rows("dataset.jsonl")
    eval_rows = load_rows("eval.jsonl")
    print(f"train rows: {len(train_rows)}  eval rows: {len(eval_rows)}")
    train_ds = build_dataset(tokenizer, train_rows)
    eval_ds = build_dataset(tokenizer, eval_rows)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16,  # T4: fp16, not bf16
        device_map="auto",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,          # effective batch 16
        num_train_epochs=3,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        fp16=True,
        bf16=False,
        optim="adamw_torch",
        report_to=[],                            # no external logging / tokens
        seed=20261217,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"LoRA adapter saved to {OUTPUT_DIR}")
    print("Next: run merge_and_upload.py (Kaggle secret HF_TOKEN) to merge + publish.")


if __name__ == "__main__":
    main()
