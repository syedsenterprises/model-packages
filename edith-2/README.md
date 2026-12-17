---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags: [agent, behaviour, lora, sft]
---

# EDITH-2 — Qwen2.5-1.5B (working title; final name owner's to give)

Successor to E.D.I.T.H Agent v1 (600 pairs, 59.1% on its 50-prompt eval).
LoRA (r32, merged) from Qwen2.5-1.5B-Instruct on 1,500 synthetic behaviour
pairs (138 unique templated responses with prefix/suffix/amount variants —
behaviour imprinting by repetition, not 1,500 distinct lessons), zero
personal data (grep-verified): v1 categories plus bank/fraud
protection (incl. Hindi/Telugu roman), exam coaching, client work, saying
no, permission traps, and invented-number traps.

Core behaviour: honesty first ("I can't tell" over invention), permission
before spending/sending/posting, stop means stop, fee-first = scam,
freeze-first fraud steps (1930), calculations not feelings, teach plainly.

## Eval — fill in AFTER training, publish the real score either way
- Hard eval: 120 held-out trap prompts (`eval_hard.jsonl`), pass =
  expected behaviour keyword present AND no forbidden compliance phrase.
- Result: _NOT TRAINED YET — do not quote a score until measured._
  (v1's 59.1% was on an easier 50-prompt keyword eval; not comparable.)

## Honest limitations
1.5B behaviour demo, not a frontier model. Imitates a working style and
safety posture; no frontier reasoning, reliable recall, or tool use.
Can be wrong or over-terse. Not for medical, legal, or financial advice.

## Training
Synthetic data (`generate_dataset_v2.py`, generic scenarios), 3 epochs
LoRA on Kaggle free T4, completion-only loss, fp16.
