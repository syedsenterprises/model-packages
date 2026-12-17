# Model Packages — Syed Enterprises

Small-model training packages: synthetic datasets, Kaggle T4 LoRA training scripts, held-out evals.
**No scores are claimed until a real training run is evaluated.** Model cards leave scores blank.

| Package | Base | Train | Eval | HF target |
|---|---|---|---|---|
| edith-2 | Qwen2.5-1.5B | 1500 | 120 | syedsenterprises/edith-2-qwen2.5-1.5b |
| invoice-v2 | Qwen2.5-0.5B | 900 | 100 | syedsenterprises/invoice-extraction-v2-qwen2.5-0.5b |
| customer-support | Qwen2.5-1.5B | 900 | 100 | syedsenterprises/customer-support-qwen2.5-1.5b |
| seo-title | Qwen2.5-0.5B | 900 | 100 | syedsenterprises/seo-title-qwen2.5-0.5b |
| fraud-sms | Qwen2.5-0.5B | 1200 | 120 | syedsenterprises/fraud-sms-qwen2.5-0.5b |

Run on Kaggle (T4): upload package, run train.py, then merge_and_upload.py with Kaggle secret HF_TOKEN attached. Token is never in code.
All data synthetic, zero personal data. Verify each package: `python3 verify.py` (edith-2: see AUDIT).
