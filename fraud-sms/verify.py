#!/usr/bin/env python3
"""Verify dataset.jsonl + eval.jsonl: counts, balance, disjointness,
output-JSON validity, language coverage, and zero personal data
(only clearly synthetic numbers/links allowed). Exits non-zero on failure."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALLOWED_NUMBERS = {"90000 00000", "91111 11111", "80000 00000", "00000 00000"}
errors = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        errors.append(msg)


def load(name):
    rows = []
    for i, line in enumerate(open(HERE / name, encoding="utf-8"), 1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            check(False, f"{name}:{i} invalid JSON line: {e}")
    return rows


def language(text):
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    low = text.lower()
    if re.search(r"\b(mee|meeru|cheyandi|avuthundi|cheppandi|kattandi)\b", low):
        return "te-roman"
    if re.search(r"\b(aap|aapka|aapki|aapke|karein|meherbani)\b", low):
        return "ur-roman"
    return "en"


def personal_data_hits(text):
    hits = []
    for num in re.findall(r"\b\d{5} \d{5}\b", text):
        if num not in ALLOWED_NUMBERS:
            hits.append(f"non-synthetic phone-like number: {num}")
    if re.search(r"\b[6-9]\d{9}\b", text):
        hits.append("10-digit mobile-like number")
    if re.search(r"\b\d{4} \d{4} \d{4}\b", text):
        hits.append("Aadhaar-like 12-digit number")
    if re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", text):
        hits.append("PAN-like identifier")
    if re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text):
        hits.append("email address")
    for url in re.findall(r"https?://[^\s]+", text):
        if not url.startswith("https://example.invalid/"):
            hits.append(f"non-synthetic URL: {url}")
    return hits


def audit(name, rows, min_rows, exact_rows=None, min_unique=0):
    labels, langs = Counter(), Counter()
    inputs = [r.get("input", "") for r in rows]
    for r in rows:
        if set(r) != {"instruction", "input", "output"}:
            check(False, f"{name}: row keys != instruction/input/output: {sorted(r)}")
            break
        try:
            out = json.loads(r["output"])
        except (json.JSONDecodeError, TypeError):
            check(False, f"{name}: output is not valid JSON: {r['output'][:80]}")
            continue
        if set(out) != {"label", "reason", "action"} or out["label"] not in ("fraud", "safe"):
            check(False, f"{name}: bad output schema: {out}")
            continue
        labels[out["label"]] += 1
        langs[language(r["input"])] += 1
        if "Never share OTP" not in out["action"]:
            check(False, f"{name}: action missing 'Never share OTP': {out['action'][:80]}")
        if out["label"] == "fraud" and "1930" not in out["action"]:
            check(False, f"{name}: fraud action missing 1930 helpline")
        for hit in personal_data_hits(r["input"] + " " + r["output"]):
            check(False, f"{name}: personal data: {hit} in {r['input'][:80]}")
    check(len(rows) >= min_rows, f"{name}: {len(rows)} rows >= {min_rows}")
    if exact_rows is not None:
        check(len(rows) == exact_rows, f"{name}: exactly {exact_rows} rows (got {len(rows)})")
    check(labels["fraud"] == labels["safe"] and labels["fraud"] > 0,
          f"{name}: balanced labels {dict(labels)}")
    check(len(set(inputs)) == len(inputs), f"{name}: no duplicate inputs")
    uniq_out = len({r.get("output", "") for r in rows})
    check(uniq_out >= min_unique, f"{name}: unique outputs {uniq_out} >= {min_unique}")
    print(f"     {name} languages: {dict(sorted(langs.items()))}")
    for lang in ("en", "hi", "ur-roman", "te-roman"):
        check(langs[lang] >= len(rows) // 8, f"{name}: language {lang} present ({langs[lang]})")
    return set(inputs)


def main():
    train_inputs = audit("dataset.jsonl", load("dataset.jsonl"), min_rows=3280, min_unique=100)
    eval_inputs = audit("eval.jsonl", load("eval.jsonl"), min_rows=340, min_unique=35)
    overlap = train_inputs & eval_inputs
    check(not overlap, f"train/eval disjoint (overlap={len(overlap)})")
    if errors:
        print(f"\n{len(errors)} FAILURE(S)")
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
