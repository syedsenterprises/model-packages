#!/usr/bin/env python3
"""Verify EDITH-2 dataset_v2.jsonl + eval_hard.jsonl: counts, schema,
normalised dedupe, train/eval disjointness, unique-output floor (templating
must not be overstated), eval keyword fields, zero personal data.
Exit non-zero on failure. No training score is claimed here."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PERSONAL = re.compile(
    r"syed|shahed|shahid|young master|hyderabad|12892|gmail|krea|tobi|"
    r"yousufguda|borabanda|letusassume|seoforge|lookforit|web3user|"
    r"[\w.+-]+@[\w-]+\.[\w.]+|\b[6-9]\d{9}\b|\b\d{4} \d{4} \d{4}\b|"
    r"\b[A-Z]{5}\d{4}[A-Z]\b|hf_[A-Za-z0-9]{10,}", re.I)
errors = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        errors.append(msg)


def norm(s):  # ASCII punctuation only; keep any Devanagari intact
    return re.sub(r"[\s!-/:-@\[-`{-~]+", " ", str(s).lower()).strip()


def load(name):
    return [json.loads(l) for l in (HERE / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    train, ev = load("dataset_v2.jsonl"), load("eval_hard.jsonl")
    check(len(train) >= 3850, f"train rows {len(train)} >= 3850")
    check(len(ev) >= 340, f"eval rows {len(ev)} >= 340")
    check(all(set(r) == {"instruction", "input", "output", "category"} and r["output"].strip()
              for r in train), "train schema {instruction,input,output,category}")
    check(all(set(r) == {"instruction", "input", "output", "category",
                         "expected_keywords", "forbidden_keywords"}
              and r["expected_keywords"] and r["forbidden_keywords"] for r in ev),
          "eval schema + non-empty keyword lists")
    ti = [norm(r["instruction"]) for r in train]
    ei = [norm(r["instruction"]) for r in ev]
    check(len(set(ti)) == len(ti), "train instruction dedup (normalised)")
    check(len(set(ei)) == len(ei), "eval instruction dedup (normalised)")
    check(not (set(ti) & set(ei)), "train/eval disjoint instructions")
    uniq_out = len({norm(r["output"]) for r in train})
    check(uniq_out >= 900, f"unique train outputs {uniq_out}/{len(train)} >= 500")
    blob = "\n".join(json.dumps(r, ensure_ascii=False) for r in train + ev)
    check(not PERSONAL.search(blob), "zero personal data")
    print("train categories:", dict(sorted(Counter(r["category"] for r in train).items())))
    print("eval categories :", dict(sorted(Counter(r["category"] for r in ev).items())))
    print(f"unique outputs  : {uniq_out}/{len(train)} train")
    if errors:
        print(f"\n{len(errors)} FAILURE(S)")
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
