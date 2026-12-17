---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
tags: [seo, title-generation, meta-description, lora, sft]
---

# SEO Title/Meta Generator — Qwen2.5-0.5B

LoRA fine-tune (r16, merged) of Qwen2.5-0.5B-Instruct that turns a
topic, keyword, and intent into an honest SEO title, meta description,
and URL slug. Trained on 2,655 synthetic examples (zero personal data,
grep-verified by `verify.py`), covering generic topics across
10 intents: how-to guide, beginner guide, checklist, tips, mistakes
to avoid, comparison, troubleshooting, planning guide, examples, and
frequently asked questions.

Rules the model is trained to follow:

- Title at most 60 characters, meta description at most 150 characters
- Keyword present in the meta description (and title)
- Hyphenated lowercase slug
- No clickbait, no false claims, no invented statistics — training
  outputs contain no digits, percentages, prices, or hype words

## Usage

Input:

```text
Topic: fixing a dripping tap
Keyword: dripping tap repair
Intent: how-to guide
```

Output (JSON only):

```json
{"title": "Dripping Tap Repair: Step-by-Step Guide", "meta_description": "Learn fixing a dripping tap step by step. This guide explains dripping tap repair in plain language, with practical checks and mistakes to avoid.", "slug": "dripping-tap-repair-guide"}
```

Use the chat template with a system prompt stating the length limits
and the no-clickbait / no-invented-statistics rules (see `train.py`).

## Eval — fill in AFTER training, publish the real score either way

- Held-out eval: 297 examples (`eval.jsonl`), disjoint
  topic/keyword/intent combinations from training, about 30 per intent.
- Pass = valid JSON with exactly the keys `title`, `meta_description`,
  `slug`; title <= 60 chars; meta <= 150 chars; valid slug; keyword in
  meta; no digits/percentages/prices; no clickbait words.
- Result: ____ / 297 (____%) — **BLANK: not trained yet. Do not quote
  a score until it has been measured on `eval.jsonl`.**
- Base model (untuned) result, for comparison: ____ / 297 (____%)

## Training

Synthetic data from `generate_dataset.py` (deterministic, seed 42;
templated title/meta variants over curated generic topics — repetition
by design for format learning, not 2,655 distinct lessons). 3 epochs
LoRA on a Kaggle free T4, fp16, completion-only loss, max length 512.
`merge_and_upload.py` merges the adapter and uploads to
`syedsenterprises/seo-title-qwen2.5-0.5b`; the Hugging Face token is
read from the Kaggle secret `HF_TOKEN` only.

## Honest limitations

0.5B format-following demo, not a copywriting expert. Titles and metas
are plain and templated in style; always review before publishing.
It can still break the length limits or JSON format on unusual inputs,
and it knows nothing about your actual page content — it will not
invent statistics, but it also cannot verify claims about your page.
Not a substitute for checking that the title matches the real content.

Round 5 (17 Dec 2026): +885 train / +99 eval (+50%) — 104 new topic families (cooking, garden, crafts, music, study, money habits, travel, home repair, work skills) across all 10 intents, eval on 36 separate topics. Titles <=60, metas <=150, no digits/clickbait. Verify PASS, zero personal data. Still not trained, scores blank.
