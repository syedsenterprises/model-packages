#!/usr/bin/env python3
"""Regenerate one ready-to-run Kaggle notebook per package.

Each notebook embeds the package's current verify.py / train script /
merge script (%%writefile), locates the .jsonl + README from Kaggle
Input (or working dir), verifies, trains on T4, and leaves merge+upload
gated behind CONFIRM_UPLOAD=False. HF token: Kaggle secret HF_TOKEN
only, never in code. No scores are claimed; fill the model card only
from a real run. Re-run after expanding datasets or editing scripts.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKGS = {
    "edith-2": dict(nb="edith2_kaggle_train.ipynb", train="train_edith2.py",
                    merge="merge_and_upload_edith2.py",
                    data=["dataset_v2.jsonl", "eval_hard.jsonl"],
                    base="Qwen2.5-1.5B-Instruct", counts="3,850 train / 340 eval",
                    deps='"transformers>=4.46" "peft>=0.13" "trl>=0.12" "torchao>=0.16" datasets accelerate'),
    "invoice-v2": dict(nb="invoice_v2_kaggle_train.ipynb", train="train.py",
                       merge="merge_and_upload.py",
                       data=["dataset.jsonl", "eval.jsonl"],
                       base="Qwen2.5-0.5B-Instruct", counts="2,800 train / 310 eval",
                       deps='"transformers>=4.44" "peft>=0.12" datasets accelerate huggingface_hub'),
    "customer-support": dict(nb="customer_support_kaggle_train.ipynb", train="train.py",
                             merge="merge_and_upload.py",
                             data=["dataset.jsonl", "eval.jsonl"],
                             base="Qwen2.5-1.5B-Instruct", counts="2,800 train / 310 eval",
                             deps='"transformers>=4.44" "peft>=0.12" datasets accelerate huggingface_hub'),
    "seo-title": dict(nb="seo_title_kaggle_train.ipynb", train="train.py",
                      merge="merge_and_upload.py",
                      data=["dataset.jsonl", "eval.jsonl"],
                      base="Qwen2.5-0.5B-Instruct", counts="2,755 train / 307 eval",
                      deps='"transformers>=4.46" "peft>=0.13" "trl>=0.12" datasets accelerate'),
    "fraud-sms": dict(nb="fraud_sms_kaggle_train.ipynb", train="train.py",
                      merge="merge_and_upload.py",
                      data=["dataset.jsonl", "eval.jsonl"],
                      base="Qwen2.5-0.5B-Instruct", counts="3,280 train / 340 eval",
                      deps='"transformers>=4.44" "peft>=0.12" accelerate huggingface_hub'),
}

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}

def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(True)}

def writefile_cell(pkg, fname):
    body = (ROOT / pkg / fname).read_text(encoding="utf-8")
    assert "59.1" not in body, f"{pkg}/{fname} still quotes an old score"
    return code(f"%%writefile {fname}\n{body}")

for pkg, cfg in PKGS.items():
    data_list = cfg["data"] + ["README.md"]
    cells = [
        md(f"# {pkg} — Kaggle training notebook (ready to run, NOT yet run)\n\n"
           f"LoRA fine-tune of `{cfg['base']}` on synthetic data "
           f"({cfg['counts']}, zero personal data). **No score is claimed** — "
           f"fill the model card only from a real run on the held-out eval.\n\n"
           f"Setup: GPU **T4 x1**, Internet **on**. Add Input: "
           f"`{'`, `'.join(data_list)}` from the `{pkg}/` package. "
           f"Add secret `HF_TOKEN` only when you reach the gated upload cell; "
           f"the token is read from the Kaggle secret, never pasted here.\n"),
        code("# 0. GPU check — stop here if this does not say T4\n"
             "import subprocess\n"
             "print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total',\n"
             "                      '--format=csv'], capture_output=True, text=True).stdout)\n"),
        code(f"# 1. Install (Kaggle preinstalls torch)\n!pip install -q {cfg['deps']}\n"),
        code("# 2. Locate data files from /kaggle/input (or working dir), copy here\n"
             "import glob, os, shutil\n"
             f"for name in {data_list!r}:\n"
             "    if os.path.exists(name):\n"
             "        print(name, 'already in working dir'); continue\n"
             "    hits = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True))\n"
             "    assert hits, f'{name} not found: Add Input from the package folder'\n"
             "    shutil.copy(hits[0], name); print(name, '<-', hits[0])\n"),
        writefile_cell(pkg, "verify.py"),
        code("!python verify.py  # counts/schema/disjoint/zero-personal; must exit 0\n"),
        writefile_cell(pkg, cfg["train"]),
        md("## 3. Train\nAdapter and any eval output land in the working directory "
           "(see the train script header). Read the result honestly and put the "
           "**real measured** number in `README.md` before any upload.\n"),
        code(f"!python {cfg['train']}\n"),
        writefile_cell(pkg, cfg["merge"]),
        md("## 4. Merge + upload — GATED\nOnly on the owner's explicit go, after the "
           "measured score is in `README.md`. Token comes from the Kaggle secret "
           "`HF_TOKEN` only.\n"),
        code("CONFIRM_UPLOAD = False  # <-- owner flips to True only when ready to publish\n"
             "if CONFIRM_UPLOAD:\n"
             "    import os\n"
             "    assert os.path.exists('README.md'), 'README.md (model card) missing'\n"
             f"    os.system('python {cfg['merge']}')\n"
             "else:\n"
             "    print('Upload gated off. Set CONFIRM_UPLOAD=True on owner go.')\n"),
    ]
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"},
                       "accelerator": "GPU",
                       "kaggle": {"accelerator": "nvidiaTeslaT4",
                                  "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / pkg / cfg["nb"]
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{pkg}/{cfg['nb']}: {len(cells)} cells")
