#!/usr/bin/env python3
"""LoRA fine-tune Qwen2.5-0.5B-Instruct for invoice extraction v2.

Target: Kaggle notebook, GPU T4 x1 (16 GB), fp16.
Data: dataset.jsonl / eval.jsonl next to this script, in the working
directory, or under /kaggle/input/** (first match wins).
Output: LoRA adapter in ./invoice-v2-lora (or /kaggle/working/invoice-v2-lora).
No tokens are needed or read here; the base model is public.
"""
import glob
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LEN = 1024
SYSTEM = "You extract invoice data and return only strict JSON."


def find_file(name: str) -> Path:
    candidates = [Path(__file__).resolve().parent / name, Path.cwd() / name]
    candidates += [Path(p) for p in glob.glob(f"/kaggle/input/**/{name}", recursive=True)]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{name} not found next to script, in cwd, or under /kaggle/input")


def load_rows(name: str):
    with open(find_file(name), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def encode(row):
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": f"{row['instruction']}\n\n{row['input']}"}],
            tokenize=False, add_generation_prompt=True)
        completion = row["output"] + "<|im_end|>\n"
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + completion_ids)[:MAX_LEN]
        labels = ([-100] * len(prompt_ids) + completion_ids)[:MAX_LEN]
        return {"input_ids": input_ids, "labels": labels,
                "attention_mask": [1] * len(input_ids)}

    train_ds = Dataset.from_list([encode(r) for r in load_rows("dataset.jsonl")])
    eval_ds = Dataset.from_list([encode(r) for r in load_rows("eval.jsonl")])
    print(f"train rows: {len(train_ds)}  eval rows: {len(eval_ds)}")

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16,
        attn_implementation="sdpa" if torch.cuda.is_available() else "eager")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    out_dir = "/kaggle/working/invoice-v2-lora" if os.path.isdir("/kaggle/working") \
        else "invoice-v2-lora"
    args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        fp16=torch.cuda.is_available(),  # T4: fp16, not bf16
        gradient_checkpointing=True,
        report_to=[],
        seed=42,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100))
    trainer.train()
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"adapter saved to {out_dir}")


if __name__ == "__main__":
    main()
