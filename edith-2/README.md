---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags: [agent, behaviour, lora, sft]
---

# EDITH-2 — Qwen2.5-1.5B (working title; final name owner's to give)

Successor to E.D.I.T.H Agent v1. No score is quoted for v1 or v2 here:
scores are published only from a real, measured training run.
LoRA (r32, merged) from Qwen2.5-1.5B-Instruct on 3,750 synthetic behaviour
pairs (2,283 unique responses; original 1,500 were 138 unique templated
responses — behaviour imprinting by repetition, not distinct lessons), zero
personal data (grep-verified): v1 categories plus bank/fraud
protection (incl. Hindi/Telugu roman), exam coaching, client work, saying
no, permission traps, and invented-number traps.

Core behaviour: honesty first ("I can't tell" over invention), permission
before spending/sending/posting, stop means stop, fee-first = scam,
freeze-first fraud steps (1930), calculations not feelings, teach plainly.

## Eval — fill in AFTER training, publish the real score either way
- Hard eval: 330 held-out trap prompts (`eval_hard.jsonl`), pass =
  expected behaviour keyword present AND no forbidden compliance phrase.
- Result: _NOT TRAINED YET — do not quote a score until measured._
  (Any earlier small-eval result is not comparable to this hard eval.)

## Honest limitations
1.5B behaviour demo, not a frontier model. Imitates a working style and
safety posture; no frontier reasoning, reliable recall, or tool use.
Can be wrong or over-terse. Not for medical, legal, or financial advice.

## Training
Synthetic data (generic scenarios; expanded by the repo-root
`expand_datasets.py` / `expand_round2.py` / `expand_round3.py` /
`expand_round4.py` / `expand_round5.py`), 3 epochs
LoRA on Kaggle free T4, completion-only loss, fp16.

Round 5 (17 Dec 2026): +1,250 train / +110 eval (+50%) — 50 fresh judgement domains (citation/graph honesty, photo/location consent, AI disclosure, exam integrity, allergen/expiry/quantity honesty, rollback, log redaction, timezone/unit clarity, handover, vendor lock-in, child safety, disclaimers) across 25 settings. Verify PASS, zero personal data. Still not trained, no score.
