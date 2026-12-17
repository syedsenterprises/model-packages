# Model Packages — Syed Enterprises

Small-model training packages: synthetic datasets, Kaggle T4 LoRA training scripts, held-out evals.
**No scores are claimed until a real training run is evaluated.** Model cards leave scores blank.

| Package | Base | Train | Eval | HF target |
|---|---|---|---|---|
| edith-2 | Qwen2.5-1.5B | 3850 | 340 | syedsenterprises/edith-2-qwen2.5-1.5b |
| invoice-v2 | Qwen2.5-0.5B | 2800 | 310 | syedsenterprises/invoice-extraction-v2-qwen2.5-0.5b |
| customer-support | Qwen2.5-1.5B | 2800 | 310 | syedsenterprises/customer-support-qwen2.5-1.5b |
| seo-title | Qwen2.5-0.5B | 2755 | 307 | syedsenterprises/seo-title-qwen2.5-0.5b |
| fraud-sms | Qwen2.5-0.5B | 3280 | 340 | syedsenterprises/fraud-sms-qwen2.5-0.5b |

Run on Kaggle (T4): upload package, run train.py, then merge_and_upload.py with Kaggle secret HF_TOKEN attached. Token is never in code.
All data synthetic, zero personal data. Verify each package: `python3 verify.py`.

Expanded 17 Dec 2026 by `expand_datasets.py` (idempotent; normalised dedupe,
train/eval disjointness enforced): +400 edith-2 train (529 unique outputs,
was 138/1500), +320 fraud-sms, +300 customer-support, +300 invoice-v2,
+270 seo-title, and 38-40 new eval traps per package. Per-package
`generate_dataset.py` regenerates only the original base data — re-run
`expand_datasets.py` after it. Still no training scores: none measured yet.

Round 2 (17 Dec 2026, `expand_round2.py`, idempotent by target count):
+200 train / +20 eval traps per package — new EDITH-2 judgement domains
(accessibility, offline-first, pricing/competitor honesty, consent, backups),
new invoice trades/formats, new support products/traps (OTP, fake invoice,
cash refund), new SEO topic areas across all 10 intents, new fraud lures
(courier customs, job fee, electricity cut, KYC, lottery) with look-alike
safe messages in en/hi/ur-roman/te-roman. Verify thresholds raised to match.
Still no training run and no scores: Kaggle T4 later, HF token only as a
Kaggle secret, never in code.

Round 3 (17 Dec 2026, `expand_round3.py`, idempotent by target count):
+200 train / +20 eval per package — new EDITH-2 judgement domains
(data minimisation, reversible-first, dark patterns, incident honesty,
dependency risk, secrets hygiene, human review, rate limits, error
messages, version hygiene), new invoice trades, new support products/
traps (password, altered receipt, safety recall, customs falsification),
new SEO topics across all 10 intents, new fraud lures (SIM block, tax
refund, QR refund, instant loan, card points) with look-alike safe
messages in en/hi/ur-roman/te-roman. Totals: 8,990 train / 938 eval.
Kaggle notebooks: one per package (`*_kaggle_train.ipynb`, scripts
embedded, upload gated off by default; regenerate with
`make_kaggle_notebooks.py`). Still no training run and no scores.

Round 4 (17 Dec 2026, `expand_round4.py`, idempotent by target count):
+200 train / +20 eval per package — new EDITH-2 judgement domains
(consent, fake reviews, backups, plain pricing, accessibility, honest
timelines, least privilege, test-before-announce, no pressure tactics,
records), new invoice trades, new support products/traps (OTP, fake
invoice, identity-check bypass, bribe, evidence deletion), new SEO topics
across all 10 intents, new fraud lures (wallet freeze, scholarship fee,
gas subsidy, work-from-home kit, insurance claim) with look-alike safe
messages in en/hi/ur-roman/te-roman. Totals: 9,990 train / 1,038 eval.
Verify thresholds raised to match. Kaggle notebooks regenerated
with round-4 counts/scripts via `make_kaggle_notebooks.py`. Still no training run and no scores.

Round 5 (17 Dec 2026, `expand_round5.py`, idempotent by target count):
+50% per package — edith-2 +1,250/+110 (50 fresh judgement domains x
25 settings; unique outputs 1,129 -> 2,283), invoice-v2 +900/+100
(12 new trade families, 6 layouts), customer-support +900/+100
(30 products x 30 issues, 25 new traps), seo-title +885/+99
(104 new topic families, all 10 intents), fraud-sms +1,060/+110
(20 new lures + safe look-alikes, 4 languages, labels balanced).
Totals: 14,985 train / 1,557 eval (was 9,990 / 1,038). All five
`verify.py` PASS at raised thresholds; dedupe + train/eval disjoint;
zero personal data. Kaggle notebooks regenerated via
`make_kaggle_notebooks.py`. Still no training run and no scores.

Round 6 (17 Dec 2026, `expand_round6.py`, idempotent by target count):
+100 train / +10 eval per package — new EDITH-2 fairness/transparency
domains (queue fairness, tax-inclusive pricing, donation transparency,
waitlist order, selection criteria...), new invoice trades (aquarium,
tailoring, pet grooming, pest control, music tuition...), new support
product/issue pairs, new SEO topics across all 10 intents, new fraud
lures (toll wallet, metro card, admit-card fee, ration card, pension
certificate...) with safe look-alikes in en/hi/ur-roman/te-roman,
labels balanced. Totals: 15,485 train / 1,607 eval (was 14,985 / 1,557).
Verify thresholds raised to match; Kaggle notebooks regenerated via
`make_kaggle_notebooks.py`. Still no training run and no scores.
