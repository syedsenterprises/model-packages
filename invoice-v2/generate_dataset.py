#!/usr/bin/env python3
"""Generate synthetic invoice-extraction v2 data (harder, messy-OCR style).

All companies, people, tax IDs and invoice numbers are invented.
No real personal data, emails, or phone numbers are emitted.
Deterministic: seed 42. Writes dataset.jsonl (900) + eval.jsonl (100),
disjoint by input text and invoice number.
"""
import json
import random
import string
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

SEED = 42
N_TRAIN = 900
N_EVAL = 100
OUT_DIR = Path(__file__).resolve().parent

INSTRUCTION = (
    "Extract the invoice fields from the messy OCR text and return ONLY strict JSON "
    "with keys: invoice_number, invoice_date, due_date, currency, seller, buyer, items, "
    "subtotal, discount_total, tax_rate_percent, tax_amount, total. "
    "Dates must be YYYY-MM-DD. seller is {name, tax_id} (tax_id is the GSTIN/tax ID or null). "
    "buyer is {name}. Each item is {description, quantity, unit_price, discount_percent, line_total}. "
    "Numbers must be plain numbers without currency symbols or commas. Do not add explanations."
)

SELLER_A = ["Northwind", "Bluepeak", "Vertex", "Quantia", "Silverline", "Orbital", "Cedarworks",
            "Nimbus", "Kitefield", "Harborly", "Pixelforge", "Astrabyte", "Greenstack", "Novacore",
            "Brightlane", "Cloudhaven", "Ironleaf", "Solaris", "Terrawise", "Echoforge"]
SELLER_B = ["Technologies", "Solutions", "Systems", "Labs", "Industries", "Services",
            "Enterprises", "Digital", "Logistics", "Consulting", "Networks", "Studio"]
SELLER_SUFFIX = ["Pvt Ltd", "LLP", "Ltd", "Inc", "LLC", "GmbH", "FZE", ""]
BUYER_A = ["Acme", "Globex", "Initech", "Umbrella", "Starkway", "Waynefield", "Cyberdyne",
           "Aperture", "Hooli", "Piedmont", "Massive", "BlueSun", "Oceanic", "Gekko", "Tyrell"]
BUYER_B = ["Retail", "Hospitality", "Foods", "Pharma", "Textiles", "Motors", "Media",
           "Education", "Travel", "Fitness", "Realty", "Packaging"]
ITEMS = [
    ("Cloud hosting - monthly plan", 1, 12), ("Website maintenance service", 1, 12),
    ("SEO audit report", 1, 5), ("Laptop stand aluminium", 1, 40),
    ("Wireless keyboard", 1, 60), ("USB-C docking station", 1, 30),
    ("Office chair ergonomic", 1, 25), ("Printer toner cartridge", 1, 50),
    ("Consulting hours", 2, 40), ("Training workshop seat", 1, 30),
    ("Software licence annual", 1, 100), ("Data backup storage 1TB", 1, 20),
    ("Network switch 24-port", 1, 10), ("LED monitor 24 inch", 1, 20),
    ("Graphic design package", 1, 8), ("Content writing 1000 words", 1, 20),
    ("Delivery and installation", 1, 10), ("Annual support contract", 1, 4),
    ("Barcode scanner", 1, 30), ("Thermal receipt rolls pack", 5, 100),
    ("Domain renewal 1 year", 1, 10), ("SSL certificate wildcard", 1, 5),
    ("Accounting software subscription", 1, 24), ("Video editing service", 1, 15),
]
CURRENCIES = [  # code, symbol, weight, unit-price range, tax label, tax rates
    ("INR", "Rs.", 45, (149, 45000), "GST", [0, 5, 12, 18, 28]),
    ("USD", "$", 20, (9, 1200), "Sales Tax", [0, 5, 7.5, 8.25, 10]),
    ("EUR", "EUR", 15, (9, 1100), "VAT", [0, 5, 10, 19, 21]),
    ("GBP", "GBP", 10, (8, 950), "VAT", [0, 5, 20]),
    ("AED", "AED", 10, (35, 4500), "VAT", [0, 5]),
]


def money(x) -> float:
    return float(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def fake_gstin(rng):
    state = rng.randint(1, 38)
    pan = "".join(rng.choices(string.ascii_uppercase, k=5))
    digits = "".join(rng.choices(string.digits, k=4))
    return f"{state:02d}{pan}{digits}{rng.choice(string.ascii_uppercase)}" \
           f"{rng.choice(string.ascii_uppercase + string.digits)}Z{rng.choice(string.ascii_uppercase + string.digits)}"


def fake_tax_id(rng, currency):
    if currency == "INR":
        return fake_gstin(rng)
    if rng.random() < 0.2:
        return None
    if currency == "USD":
        return f"{rng.randint(10,99)}-{rng.randint(1000000,9999999)}"
    return f"{currency[:2]}{rng.randint(100000000,999999999)}"


def fmt_date(rng, d: date) -> str:
    style = rng.randrange(4)
    if style == 0:
        return d.isoformat()
    if style == 1:
        return d.strftime("%d/%m/%Y")
    if style == 2:
        return d.strftime("%d %b %Y")
    return d.strftime("%d-%m-%Y")


def fmt_amount(rng, symbol, value) -> str:
    s = f"{value:,.2f}"
    style = rng.randrange(4)
    if style == 0:
        return f"{symbol} {s}"
    if style == 1:
        return f"{symbol}{s}"
    if style == 2:
        return s
    return f"{s} {symbol}"


def ocr_mangle(rng, text: str) -> str:
    """Mangle labels only (never values): case, spacing, OCR-ish letter swaps."""
    if rng.random() < 0.35:
        text = text.upper()
    elif rng.random() < 0.25:
        text = text.lower()
    if rng.random() < 0.3:
        text = text.replace("Invoice", "INV0ICE").replace("INVOICE", "INV0ICE") \
                   .replace("Total", "T0TAL").replace("TOTAL", "T0TAL")
    if rng.random() < 0.25:
        text = text.replace(":", " :").replace("  ", " ")
    return text


def make_one(rng, idx: int):
    currency, symbol, _w, (lo, hi), tax_label, tax_rates = rng.choices(
        CURRENCIES, weights=[c[2] for c in CURRENCIES])[0]
    seller_name = f"{rng.choice(SELLER_A)} {rng.choice(SELLER_B)} {rng.choice(SELLER_SUFFIX)}".strip()
    buyer_name = f"{rng.choice(BUYER_A)} {rng.choice(BUYER_B)} {rng.choice(['Ltd', 'LLC', 'Pvt Ltd', 'Group', ''])}".strip()
    tax_id = fake_tax_id(rng, currency)
    inv_date = date(2024, 1, 1) + timedelta(days=rng.randint(0, 900))
    due_date = inv_date + timedelta(days=rng.choice([7, 14, 15, 30, 30, 45, 60]))
    inv_no = f"INV-{inv_date.year}-{idx:05d}{rng.choice(string.ascii_uppercase)}"
    tax_rate = rng.choice(tax_rates)

    items, gross_total, subtotal = [], Decimal("0"), Decimal("0")
    for desc, qlo, qhi in rng.sample(ITEMS, rng.randint(1, 5)):
        qty = rng.randint(qlo, qhi)
        unit = money(rng.uniform(lo, hi))
        discount = rng.choice([0, 0, 0, 5, 10, 12.5, 15, 20, 25])
        gross = Decimal(str(qty)) * Decimal(str(unit))
        line = (gross * (Decimal("100") - Decimal(str(discount))) / Decimal("100")) \
            .quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        gross_total += gross
        subtotal += line
        items.append({"description": desc, "quantity": qty, "unit_price": unit,
                      "discount_percent": discount, "line_total": float(line)})
    subtotal = subtotal.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    discount_total = (gross_total - subtotal).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    tax_amount = (subtotal * Decimal(str(tax_rate)) / Decimal("100")) \
        .quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    total = subtotal + tax_amount

    output = {
        "invoice_number": inv_no,
        "invoice_date": inv_date.isoformat(),
        "due_date": due_date.isoformat(),
        "currency": currency,
        "seller": {"name": seller_name, "tax_id": tax_id},
        "buyer": {"name": buyer_name},
        "items": items,
        "subtotal": float(subtotal),
        "discount_total": float(discount_total),
        "tax_rate_percent": tax_rate,
        "tax_amount": float(tax_amount),
        "total": float(total),
    }

    tax_id_line = tax_id if tax_id else "N/A"
    gstin_label = "GSTIN" if currency == "INR" else "Tax ID"
    item_lines = []
    for i, it in enumerate(items, 1):
        sep = rng.choice([" | ", "  ", " ; ", " - "])
        item_lines.append(
            f"{i}) {it['description']}{sep}{it['quantity']} x {fmt_amount(rng, symbol, it['unit_price'])}"
            f"{sep}disc {it['discount_percent']}%{sep}{fmt_amount(rng, symbol, it['line_total'])}")
    header = rng.choice([
        f"Tax Invoice\n{seller_name}\n{gstin_label}: {tax_id_line}",
        f"*** INVOICE ***\nFrom: {seller_name} ({gstin_label} {tax_id_line})",
        f"{seller_name}\n{gstin_label} {tax_id_line}\n--- INVOICE ---",
        f"Invoice  |  Seller: {seller_name}  |  {gstin_label}: {tax_id_line}",
    ])
    meta = [
        f"Invoice No: {inv_no}",
        f"Invoice Date: {fmt_date(rng, inv_date)}",
        f"Due Date: {fmt_date(rng, due_date)}",
        f"Currency: {currency}",
        f"Billed To: {buyer_name}",
    ]
    if rng.random() < 0.4:
        rng.shuffle(meta)
    totals = [
        f"Subtotal: {fmt_amount(rng, symbol, float(subtotal))}",
        f"Total Discount: {fmt_amount(rng, symbol, float(discount_total))}",
        f"{tax_label} ({tax_rate}%): {fmt_amount(rng, symbol, float(tax_amount))}",
        f"Grand Total: {fmt_amount(rng, symbol, float(total))}",
    ]
    noise = rng.choice(["", "\n-- scanned copy --", "\n[page 1 of 1]", "\nThank you for your business.",
                        "\nPayment terms: as per due date above."])
    raw = "\n".join([header, *meta, "Items:", *item_lines, *totals]) + noise
    # Mangle label lines only; keep value-bearing lines readable enough to extract.
    lines = [ocr_mangle(rng, ln) if rng.random() < 0.5 else ln for ln in raw.split("\n")]
    # Undo mangling inside proper names / IDs if case was flipped on those lines:
    text = "\n".join(lines)
    for token in (seller_name, buyer_name, inv_no, tax_id or ""):
        if token:
            text = text.replace(token.upper(), token).replace(token.lower(), token)
    for it in items:
        text = text.replace(it["description"].upper(), it["description"]) \
                   .replace(it["description"].lower(), it["description"])
    return {"instruction": INSTRUCTION, "input": text,
            "output": json.dumps(output, ensure_ascii=False, separators=(",", ":"))}


def main():
    rng = random.Random(SEED)
    rows, seen_inputs, seen_numbers = [], set(), set()
    idx = 0
    while len(rows) < N_TRAIN + N_EVAL:
        idx += 1
        row = make_one(rng, idx)
        number = json.loads(row["output"])["invoice_number"]
        if row["input"] in seen_inputs or number in seen_numbers:
            continue
        seen_inputs.add(row["input"])
        seen_numbers.add(number)
        rows.append(row)
    train, held_out = rows[:N_TRAIN], rows[N_TRAIN:]
    for name, data in [("dataset.jsonl", train), ("eval.jsonl", held_out)]:
        with open(OUT_DIR / name, "w", encoding="utf-8") as fh:
            for row in data:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(data)} rows")
    print(f"disjoint inputs: {not ({r['input'] for r in train} & {r['input'] for r in held_out})}")


if __name__ == "__main__":
    main()
