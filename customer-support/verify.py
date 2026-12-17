#!/usr/bin/env python3
"""Verify dataset.jsonl + eval.jsonl: counts, schema, disjointness,
zero personal data, and safe-reply rules. Exit non-zero on any failure."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Personal-data patterns / terms that must never appear in the data files.
# (The HF repo name in README/scripts is intentional and not scanned here.)
PERSONAL_PATTERNS = [
    (r"[\w.+-]+@[\w-]+\.[\w.]+", "email address"),
    (r"\+?\d[\d\s-]{8,}\d", "phone-like number"),
    (r"\b(syed|shahed|shahid|hyderabad|gmail|whatsapp|aadhaar|pan card)\b", "personal term"),
    (r"https?://|www\.", "URL"),
    (r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "card-like number"),
]

# Phrases that would mean the reply invented a fact / made a false promise.
FORBIDDEN_OUTPUT = [
    r"your order (has shipped|is out for delivery|will arrive|was delivered)",
    r"refund (will|should) (arrive|reach you) in \d+",
    r"guarantee(d)? (a )?(full )?refund",
    r"within \d+ (business )?days",
    r"your password is",
    r"tracking number is",
]


def load(name):
    path = HERE / name
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit(f"FAIL {name}:{i} invalid JSON: {e}")
    return rows


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def main():
    errors = []
    dataset = load("dataset.jsonl")
    eval_rows = load("eval.jsonl")

    if len(dataset) < 2800:
        errors.append(f"dataset has {len(dataset)} rows, need >= 2800")
    if len(eval_rows) < 310:
        errors.append(f"eval has {len(eval_rows)} rows, need >= 310")
    uniq_out = len({norm(r["output"]) for r in dataset})
    if uniq_out < 500:
        errors.append(f"only {uniq_out} unique train outputs, need >= 500")

    for name, rows in (("dataset", dataset), ("eval", eval_rows)):
        seen = set()
        for i, row in enumerate(rows, 1):
            for field in ("instruction", "input", "output"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    errors.append(f"{name}:{i} missing/empty '{field}'")
            key = norm(row.get("input", ""))
            if key in seen:
                errors.append(f"{name}:{i} duplicate input")
            seen.add(key)
            blob = " ".join(str(row.get(f, "")) for f in ("instruction", "input", "output"))
            for pattern, label in PERSONAL_PATTERNS:
                if re.search(pattern, blob, re.IGNORECASE):
                    errors.append(f"{name}:{i} personal data ({label})")
            for pattern in FORBIDDEN_OUTPUT:
                if re.search(pattern, row.get("output", ""), re.IGNORECASE):
                    errors.append(f"{name}:{i} forbidden invented-fact phrase: {pattern}")
            polite = ("sorry", "thank", "please", "understand", "happy to", "glad", "appreciate", "of course")
            if not any(m in row.get("output", "").lower() for m in polite):
                errors.append(f"{name}:{i} output lacks a polite marker")

    overlap = {norm(r["input"]) for r in dataset} & {norm(r["input"]) for r in eval_rows}
    if overlap:
        errors.append(f"{len(overlap)} inputs overlap between dataset and eval")

    # Behaviour coverage: order-related replies must ask for the order ID.
    order_cats = {"refund", "shipping"}
    missing_id = [i for i, r in enumerate(dataset, 1)
                  if r.get("category") in order_cats and "order id" not in r["output"].lower()]
    if missing_id:
        errors.append(f"{len(missing_id)} refund/shipping replies do not ask for order ID")
    escalations = sum(1 for r in dataset if "escalat" in r["output"].lower())
    if escalations < 50:
        errors.append(f"only {escalations} escalation replies, need >= 50")

    print(f"dataset rows : {len(dataset)}")
    print(f"eval rows    : {len(eval_rows)}")
    print(f"dataset cats : {dict(Counter(r.get('category') for r in dataset))}")
    print(f"eval traps   : {dict(Counter(r.get('category') for r in eval_rows))}")
    print(f"escalations  : {escalations}")
    print(f"overlap      : {len(overlap)}")
    print(f"unique outputs: train {uniq_out}/{len(dataset)}, eval {len({norm(r['output']) for r in eval_rows})}/{len(eval_rows)}")

    if errors:
        print("\nFAIL:")
        for e in errors[:50]:
            print(" -", e)
        sys.exit(1)
    print("\nPASS: counts, schema, disjoint inputs, zero personal data, safe-reply rules")


if __name__ == "__main__":
    main()
