# fraud-sms-qwen2.5-0.5b

Fraud SMS / WhatsApp classifier for India, fine-tuned (LoRA) from
**Qwen/Qwen2.5-0.5B-Instruct**. Given a message in **English, Hindi
(Devanagari), Urdu-roman, or Telugu-roman**, it returns JSON:

```json
{"label": "fraud", "reason": "...", "action": "Do not click, reply or pay. Never share OTP, PIN, CVV or card details. Block the sender and report it: call 1930 (India cyber fraud helpline) and report at cybercrime.gov.in."}
```

- `label`: `fraud` or `safe`
- `reason`: short explanation of the scam pattern (or why it looks safe)
- `action`: what to do — for fraud, always: never share OTP, call **1930**

## Scores

Not yet evaluated. Fill in only from a real run on `eval.jsonl` — never estimate.

| Metric | Score |
|---|---|
| Accuracy (eval.jsonl, n=330) |  |
| Fraud precision |  |
| Fraud recall |  |
| Safe precision |  |
| Safe recall |  |
| JSON-valid output rate |  |

## Data

Fully **synthetic, template-generated** data — no real messages, names, or
phone numbers. All numbers are clearly fake (`90000 00000` style) and all
links point to `example.invalid`.

- `dataset.jsonl` — 3,180 rows, balanced 1,590 fraud / 1,590 safe,
  about 795 per language (English, Hindi, Urdu-roman, Telugu-roman)
- `eval.jsonl` — 330 rows, balanced 165/165, inputs disjoint from training
- Fraud patterns (KYC-block, OTP phishing, lottery fee, courier/customs,
  electricity cut, UPI collect/refund, QR-code, job fee, instant loan,
  SIM upgrade, tax refund, "new number" impersonation, double-money,
  card/CVV harvest) and safe patterns (genuine OTP warning, debit/salary
  alerts, delivery, appointment, bill/recharge receipts, booking, school
  notice, statement, UPI confirmation, meeting, weather warning)
- Row format: `{"instruction", "input", "output"}` where `output` is a JSON
  string with `label`, `reason`, `action`

Regenerate and check:

```bash
python3 generate_dataset.py
python3 verify.py   # counts, balance, disjointness, JSON, zero personal data
```

## Training (Kaggle T4)

1. Upload this folder as a Kaggle dataset (or add the `.jsonl` files) and
   open a notebook with a **T4 GPU**.
2. `!pip install -q peft accelerate`
3. `!python train.py` — fp16 LoRA (r=16, alpha=32), 3 epochs, lr 2e-4,
   batch 8 × grad-accum 2, max length 512, prompt tokens masked.
   Adapter saves to `/kaggle/working/fraud-sms-lora`.
4. Add your Hugging Face token as a Kaggle Secret named **`HF_TOKEN`**
   (notebook Settings → Secrets). The token is read only from Kaggle
   Secrets — never hardcode or print it.
5. `!python merge_and_upload.py` — merges the adapter and uploads to
   `syedsenterprises/fraud-sms-qwen2.5-0.5b`.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch, json

tok = AutoTokenizer.from_pretrained("syedsenterprises/fraud-sms-qwen2.5-0.5b")
model = AutoModelForCausalLM.from_pretrained(
    "syedsenterprises/fraud-sms-qwen2.5-0.5b", torch_dtype=torch.float16).cuda()

msg = "Aapka bank account aaj band ho jayega. Foran KYC update karein: https://example.invalid/verify"
prompt = tok.apply_chat_template(
    [{"role": "user", "content":
      "Classify this SMS/WhatsApp message as fraud or safe. Reply only with "
      "JSON containing label, reason and action.\n\n" + msg}],
    tokenize=False, add_generation_prompt=True)
ids = tok(prompt, return_tensors="pt").to("cuda")
out = model.generate(**ids, max_new_tokens=160, do_sample=False)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Limitations

- Trained on synthetic templates, so real-world wording will differ;
  treat output as a warning aid, **not** proof a message is safe.
- A "safe" label never means sharing OTP/PIN is safe — banks never ask
  for OTP. When in doubt, verify in the official app or the number on
  your card, and report fraud on **1930** / cybercrime.gov.in.
- Small 0.5B model: expect occasional malformed JSON; parse defensively.

## License

Base model Qwen2.5-0.5B-Instruct is Apache-2.0. Synthetic dataset in this
package may be reused freely.

Round 5 (17 Dec 2026): +1,060 train / +110 eval (+50%) — 20 new lures (parcel customs, job fee, electricity cut, KYC expiry, lottery, SIM block, tax/QR refund, instant loan, card points, wallet freeze, scholarship, gas subsidy, WFH kit, insurance claim, OTP-call prep, address fee, exam result, pension, charity) with safe look-alikes in English, Hindi (Devanagari), Urdu-roman and Telugu-roman. Verify PASS (balanced labels, disjoint, zero personal data). Still not trained, scores blank.
