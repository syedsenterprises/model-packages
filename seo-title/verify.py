#!/usr/bin/env python3
"""Verify the seo-title pack: counts, schema, disjoint train/eval,
title/meta lengths, output JSON, slug shape, keyword presence,
no clickbait / invented stats (no digits, %, prices, hype words),
zero personal data. Exit 1 on any failure.

Usage: python verify.py   (run from this directory or anywhere)
"""
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))

PERSONAL = re.compile(
    r"syed|shahed|shahid|young master|hyderabad|12892|gmail|krea|tobi|"
    r"yousufguda|borabanda|letusassume|seoforge|lookforit|web3user", re.I)
CLICKBAIT = re.compile(
    r"\b(best|top|ultimate|perfect|guaranteed|secret|shocking|amazing|"
    r"incredible|unbelievable|proven|free|cheap|fastest|easiest|"
    r"number one|you won'?t believe|must[- ]see|game[- ]changer)\b|#\d|!!",
    re.I)
SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_input(text):
    fields = {}
    for line in text.splitlines():
        if ": " in line:
            k, v = line.split(": ", 1)
            fields[k.strip().lower()] = v.strip()
    return fields


def main():
    train, ev = load("dataset.jsonl"), load("eval.jsonl")
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS" if cond else "FAIL"), name, extra)

    check("train count >= 2755", len(train) >= 2755, str(len(train)))
    check("eval count >= 307", len(ev) >= 307, str(len(ev)))
    check("schema {instruction,input,output}",
          all(set(r) == {"instruction", "input", "output"}
              and r["instruction"] and r["input"] and r["output"]
              for r in train + ev))

    ti = [r["input"].lower() for r in train]
    ei = [r["input"].lower() for r in ev]
    check("train input dedup", len(set(ti)) == len(ti))
    check("eval input dedup", len(set(ei)) == len(ei))
    check("train/eval disjoint inputs", not (set(ti) & set(ei)))

    parsed, bad_json, bad_keys = [], 0, 0
    for r in train + ev:
        try:
            out = json.loads(r["output"])
        except (json.JSONDecodeError, TypeError):
            bad_json += 1
            continue
        if set(out) != {"title", "meta_description", "slug"}:
            bad_keys += 1
            continue
        parsed.append((r, out))
    check("output is valid JSON", bad_json == 0, f"bad={bad_json}")
    check("output keys {title,meta_description,slug}", bad_keys == 0,
          f"bad={bad_keys}")

    titles = [o["title"] for _, o in parsed]
    metas = [o["meta_description"] for _, o in parsed]
    slugs = [o["slug"] for _, o in parsed]
    check("all titles <= 60 chars", all(0 < len(t) <= 60 for t in titles),
          f"max={max(map(len, titles))}")
    check("all metas <= 150 chars", all(0 < len(m) <= 150 for m in metas),
          f"max={max(map(len, metas))}")
    check("all slugs hyphenated lowercase <= 60",
          all(SLUG_RE.match(s) and len(s) <= 60 for s in slugs),
          f"max={max(map(len, slugs))}")

    kw_missing = [r["input"] for r, o in parsed
                  if parse_input(r["input"]).get("keyword", "").lower()
                  not in o["meta_description"].lower()]
    check("keyword present in every meta", not kw_missing,
          str(kw_missing[:2]))
    kw_title = sum(1 for r, o in parsed
                   if parse_input(r["input"]).get("keyword", "").lower()
                   in o["title"].lower())
    print(f"keyword present in title: {kw_title}/{len(parsed)}")

    blob_out = "\n".join(titles + metas + slugs)
    check("no digits/%/currency in outputs (no invented stats)",
          not re.search(r"\d|%|[$₹€£]", blob_out))
    check("no clickbait/hype words in outputs",
          not CLICKBAIT.search(blob_out),
          str(CLICKBAIT.findall(blob_out)[:5]))

    blob = "\n".join(json.dumps(r, ensure_ascii=False) for r in train + ev)
    check("zero personal data", not PERSONAL.search(blob),
          str(PERSONAL.findall(blob)[:5]))
    for name, pat in [("email", r"[\w.]+@[\w.]+\.\w+"),
                      ("phone10", r"\b[6-9]\d{9}\b"),
                      ("aadhaar", r"\b\d{4} \d{4} \d{4}\b"),
                      ("pan", r"\b[A-Z]{5}\d{4}[A-Z]\b"),
                      ("url", r"https?://|www\."),
                      ("hf_token", r"hf_[A-Za-z0-9]{10,}")]:
        check("no " + name, not re.search(pat, blob, re.I))

    intents = Counter(parse_input(r["input"]).get("intent", "?")
                      for r in train)
    eval_intents = Counter(parse_input(r["input"]).get("intent", "?")
                           for r in ev)
    print("train intents:", dict(sorted(intents.items())))
    print("eval intents:", dict(sorted(eval_intents.items())))
    check("eval covers every train intent",
          set(eval_intents) == set(intents) and len(intents) == 10)
    print(f"unique titles: {len(set(titles))}/{len(titles)}, "
          f"unique metas: {len(set(metas))}/{len(metas)}, "
          f"unique slugs: {len(set(slugs))}/{len(slugs)}")
    print("ALL CHECKS PASSED" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
