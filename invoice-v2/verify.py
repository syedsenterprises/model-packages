#!/usr/bin/env python3
"""Verify invoice-v2 package: counts, disjointness, strict-JSON outputs,
arithmetic, GSTIN-like format, and zero personal data. Exits non-zero on failure."""
import json
import re
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Built by concatenation so this checker does not itself contain the literals.
FORBIDDEN = ["Syed" + " " + "Shahed", "syeds" + "interprises", "syed" + "shahid",
             "shah" + ".voidheart", "128" + "92"]
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?[6-9]\d{9}(?!\d)")
GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]$")
TOP_KEYS = {"invoice_number", "invoice_date", "due_date", "currency", "seller", "buyer",
            "items", "subtotal", "discount_total", "tax_rate_percent", "tax_amount", "total"}
ITEM_KEYS = {"description", "quantity", "unit_price", "discount_percent", "line_total"}
CURRENCIES = {"INR", "USD", "EUR", "GBP", "AED"}

errors = []


def check(cond, msg):
    if not cond:
        errors.append(msg)


def load(name):
    path = HERE / name
    check(path.exists(), f"missing {name}")
    if not path.exists():
        return []
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"{name}:{i} not JSON: {exc}")
    return rows


def check_row(row, where):
    check(set(row) == {"instruction", "input", "output"}, f"{where}: keys {sorted(row)}")
    check(bool(row.get("instruction")) and bool(row.get("input")), f"{where}: empty instruction/input")
    try:
        out = json.loads(row["output"])
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        errors.append(f"{where}: output not strict JSON: {exc}")
        return None
    check(set(out) == TOP_KEYS, f"{where}: output keys {sorted(out)}")
    check(out.get("currency") in CURRENCIES, f"{where}: currency {out.get('currency')}")
    try:
        inv, due = date.fromisoformat(out["invoice_date"]), date.fromisoformat(out["due_date"])
        check(due >= inv, f"{where}: due_date before invoice_date")
    except (ValueError, KeyError, TypeError):
        errors.append(f"{where}: dates not YYYY-MM-DD")
    seller = out.get("seller") or {}
    check(set(seller) == {"name", "tax_id"}, f"{where}: seller keys")
    if out.get("currency") == "INR":
        check(bool(GSTIN_RE.match(seller.get("tax_id") or "")),
              f"{where}: INR tax_id not GSTIN-like: {seller.get('tax_id')}")
    check(set(out.get("buyer") or {}) == {"name"}, f"{where}: buyer keys")
    items = out.get("items") or []
    check(1 <= len(items) <= 5, f"{where}: item count {len(items)}")
    gross = subtotal = 0.0
    for it in items:
        check(set(it) == ITEM_KEYS, f"{where}: item keys {sorted(it)}")
        expected = round(it["quantity"] * it["unit_price"] * (1 - it["discount_percent"] / 100), 2)
        check(abs(expected - it["line_total"]) <= 0.02,
              f"{where}: line_total {it['line_total']} != {expected}")
        gross += it["quantity"] * it["unit_price"]
        subtotal += it["line_total"]
    check(abs(subtotal - out["subtotal"]) <= 0.02, f"{where}: subtotal mismatch")
    check(abs((gross - subtotal) - out["discount_total"]) <= 0.05, f"{where}: discount_total mismatch")
    check(abs(out["subtotal"] * out["tax_rate_percent"] / 100 - out["tax_amount"]) <= 0.02,
          f"{where}: tax_amount mismatch")
    check(abs(out["subtotal"] + out["tax_amount"] - out["total"]) <= 0.02, f"{where}: total mismatch")
    return out


def main():
    train, held_out = load("dataset.jsonl"), load("eval.jsonl")
    check(len(train) >=2800, f"dataset.jsonl has {len(train)} rows, need >=2800")
    check(len(held_out) >=310, f"eval.jsonl has {len(held_out)} rows, need >=310")
    check(len({r["output"] for r in train}) == len(train), "unique train outputs == rows")

    train_outs = [check_row(r, f"dataset:{i}") for i, r in enumerate(train, 1)]
    eval_outs = [check_row(r, f"eval:{i}") for i, r in enumerate(held_out, 1)]

    train_inputs = {r.get("input") for r in train}
    eval_inputs = {r.get("input") for r in held_out}
    check(len(train_inputs) == len(train), "duplicate inputs inside dataset.jsonl")
    check(len(eval_inputs) == len(held_out), "duplicate inputs inside eval.jsonl")
    check(not (train_inputs & eval_inputs), "train/eval inputs overlap (not disjoint)")
    train_numbers = {o["invoice_number"] for o in train_outs if o}
    eval_numbers = {o["invoice_number"] for o in eval_outs if o}
    check(not (train_numbers & eval_numbers), "train/eval invoice numbers overlap")

    # Zero personal data: scan data files + docs/scripts (this file excluded;
    # it references the forbidden strings only in split form).
    scanned = []
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path.name != Path(__file__).name and path.suffix in {".jsonl", ".md", ".py", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            scanned.append(path.name)
            for bad in FORBIDDEN:
                check(bad.lower() not in text.lower(), f"{path.name}: contains forbidden personal string")
            check(not EMAIL_RE.search(text), f"{path.name}: contains an email address")
            check(not PHONE_RE.search(text), f"{path.name}: contains a phone-like number")

    currencies = sorted({o["currency"] for o in train_outs + eval_outs if o})
    print(f"dataset.jsonl: {len(train)}  eval.jsonl: {len(held_out)}")
    print(f"currencies: {currencies}")
    print(f"disjoint inputs: {not (train_inputs & eval_inputs)}  "
          f"disjoint invoice numbers: {not (train_numbers & eval_numbers)}")
    print(f"personal-data scan over: {', '.join(scanned)}")
    if errors:
        print(f"\nFAILED ({len(errors)} errors):")
        for err in errors[:30]:
            print(" -", err)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
