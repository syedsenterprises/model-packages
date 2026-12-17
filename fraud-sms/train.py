#!/usr/bin/env python3
"""LoRA fine-tune Qwen2.5-0.5B-Instruct for fraud/safe SMS classification.

Designed for a Kaggle T4 (16 GB): fp16, LoRA r=16, batch 8 x grad-accum 2.
On Kaggle, attach dataset.jsonl + eval.jsonl (upload as a Kaggle dataset or
add this folder) and run:
    !pip install -q peft accelerate
    !python train.py
Adapter is saved to /kaggle/working/fraud-sms-lora (or ./fraud-sms-lora).
No tokens needed for training.
"""
import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LEN = 512


def find_file(name):
    for cand in [Path(name), Path("/kaggle/working") / name,
                 *Path("/kaggle/input").rglob(name)] if Path("/kaggle/input").exists() else [Path(name)]:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{name} not found; pass --train/--eval paths")


class ChatDataset(Dataset):
    """Instruction/input -> output JSON, prompt tokens masked (-100)."""

    def __init__(self, path, tokenizer):
        self.examples = []
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": f"{row['instruction']}\n\n{row['input']}"}],
                tokenize=False, add_generation_prompt=True)
            full = prompt + row["output"] + tokenizer.eos_token
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            input_ids = tokenizer(full, add_special_tokens=False)["input_ids"][:MAX_LEN]
            labels = [-100] * min(len(prompt_ids), len(input_ids)) + input_ids[len(prompt_ids):]
            self.examples.append({"input_ids": input_ids, "labels": labels[:MAX_LEN]})

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate(batch, pad_id):
    width = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        pad = width - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * len(b["input_ids"]) + [0] * pad)
    return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attn)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=None)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--out", default="/kaggle/working/fraud-sms-lora"
                    if Path("/kaggle/working").exists() else "fraud-sms-lora")
    ap.add_argument("--epochs", type=float, default=3.0)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds = ChatDataset(args.train or find_file("dataset.jsonl"), tokenizer)
    eval_ds = ChatDataset(args.eval or find_file("eval.jsonl"), tokenizer)
    print(f"train={len(train_ds)} eval={len(eval_ds)}")

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16)  # T4: fp16, not bf16
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out + "-ckpt",
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=2,
            num_train_epochs=args.epochs,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            logging_steps=20,
            eval_strategy="epoch",
            save_strategy="no",
            fp16=True,
            report_to=[],
            seed=42,
        ),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=lambda b: collate(b, tokenizer.pad_token_id),
    )
    trainer.train()
    print("eval:", trainer.evaluate())
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"adapter saved to {args.out}")


if __name__ == "__main__":
    main()
