# EDITH-2 training runbook (Kaggle free GPU)

Status 17 Dec 2026: PREPARED, NOT TRAINED. Charter
(`../edith-descendant-charter-2026-12-15.md`) says train after the
23 Dec maths paper, not before. This VM has no GPU and no torch, so
local training is not feasible; Kaggle free T4 is the route (as v1).

## Files
- `dataset_v2.jsonl` — 2,300 train pairs (expanded 17 Dec 2026)
- `eval_hard.jsonl` — 200 held-out trap prompts (expected + forbidden keywords)
- `generate_dataset_v2.py` — regenerates both (needs v1 dataset path for
  the 600; on Kaggle upload the .jsonl files directly, don't regenerate)
- `train_edith2.py` — LoRA r32, 3 epochs, fp16, completion-only loss,
  hard-eval scoring (pass rate + per-category) after training
- `merge_and_upload_edith2.py` — merge + upload to
  `syedsenterprises/edith-2-qwen2.5-1.5b`; token ONLY from Kaggle secret
  `HF_TOKEN` or env, never hardcoded/printed
- `README.md` — model card draft (score blank until measured)
- `verify.py` — counts/schema/dedup/disjoint/personal-data+PII grep
- `edith2_kaggle_train.ipynb` — ready-to-run Kaggle notebook (scripts embedded;
  only the two .jsonl + README need uploading; upload gated off by default)
- `AUDIT-2026-12-17.md` — dataset audit of the original 1,500-row set
  (138 unique outputs then; 929/2,300 now),
  eval fixes (word-boundary keywords, 11 trap categories), limitations

## Kaggle steps (after 23 Dec, owner's go)
1. New notebook, GPU T4 x1, internet on. Add secret `HF_TOKEN`
   (Hugging Face write token for syedsenterprises) in notebook secrets.
2. Upload `edith2_kaggle_train.ipynb` as the notebook; Add Input:
   `dataset_v2.jsonl`, `eval_hard.jsonl`, `README.md`. Run top to bottom.
   (Manual alternative: upload the .py scripts too and use steps 3-6.)
   Do NOT regenerate data with generate_dataset_v2.py — it predates the
   17 Dec eval fixes; use the .jsonl files as-is.
3. `!pip install -q "transformers>=4.46" "peft>=0.13" "trl>=0.12" "torchao>=0.16" datasets accelerate`
4. `!python train_edith2.py`  (adapter -> ./output, eval -> output/eval_results.json)
5. Read the hard pass rate honestly; do not compare it to any earlier
   smaller eval.
   Put the real number in README.md.
6. `!python merge_and_upload_edith2.py` -> publishes merged model.
7. No promotion posting without owner's exact-text go.

## Blockers (honest)
- No GPU/torch on this VM; cannot train or publish from here.
- HF token is not available to this agent (secure store/Kaggle secret
  only, by design) — publishing needs the owner's Kaggle run / tap.
- Charter timing: after 23 Dec maths.
