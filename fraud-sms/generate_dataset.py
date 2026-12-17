#!/usr/bin/env python3
"""Generate a synthetic, balanced fraud/safe SMS+WhatsApp dataset.

Languages: English, Hindi (Devanagari), Urdu-roman, Telugu-roman.
All numbers/links are clearly synthetic (90000 00000 style, example.invalid).
No real names, phone numbers, or personal data. Deterministic (seed 42).

Writes dataset.jsonl (1200 rows) and eval.jsonl (120 rows, disjoint inputs)
next to this script. Each row: {"instruction", "input", "output"} where
output is a JSON string: {"label": "fraud|safe", "reason": ..., "action": ...}
"""
import json
import random
from pathlib import Path

SEED = 42
TRAIN_PER_LANG_CLASS = 150   # 4 langs x 2 classes x 150 = 1200
EVAL_PER_LANG_CLASS = 15     # 4 langs x 2 classes x 15  = 120

INSTRUCTIONS = [
    "Classify this SMS/WhatsApp message as fraud or safe. Reply only with JSON containing label, reason and action.",
    "You are a fraud SMS detector for India. Decide fraud or safe and return JSON with label, reason and action.",
    'Check if this message is a scam. Output JSON: {"label": "fraud|safe", "reason": "...", "action": "..."}',
]

# Clearly synthetic identifiers only.
FAKE_NUMBERS = ["90000 00000", "91111 11111", "80000 00000", "00000 00000"]
FAKE_LINKS = [
    "https://example.invalid/verify",
    "https://example.invalid/kyc-update",
    "https://example.invalid/claim-now",
    "https://example.invalid/secure-login",
]
AMOUNTS = [99, 149, 199, 249, 299, 499, 750, 999, 1250, 1500, 1999, 2500,
           3000, 4999, 5000, 7500, 9999, 10000, 15000, 25000, 49999, 50000, 75000, 100000]
CHANNELS = ["SMS: ", "WhatsApp: ", ""]

# Reasons are aligned by template index across languages (14 fraud, 14 safe).
FRAUD_REASONS = [
    "Urgent KYC/account-block threat with an unofficial link or number.",
    "Asks the victim to share an OTP; banks never ask for OTP.",
    "Fake lottery/prize that demands an upfront fee.",
    "Fake courier/customs hold demanding an urgent clearance fee via link.",
    "Electricity disconnection threat pushing payment via unofficial link/number.",
    "Refund trick: entering UPI PIN or approving a collect request sends money, it never receives it.",
    "QR-code trick: scanning a QR and entering PIN pays money out, it never receives money.",
    "Too-good job offer demanding an upfront registration fee.",
    "Instant-loan bait demanding an advance processing charge.",
    "SIM-upgrade scam asking for OTP; operator never needs your OTP.",
    "Fake tax-refund message harvesting bank details via unofficial link.",
    "Impersonation from a 'new number' asking for urgent money and secrecy.",
    "Guaranteed double-money investment promise, a classic Ponzi-style scam.",
    "Fake account-freeze alert harvesting card number, CVV and OTP.",
]
SAFE_REASONS = [
    "Genuine OTP message that warns never to share it; no link or request.",
    "Informational debit alert pointing to the official app; asks for nothing.",
    "Informational salary credit alert; asks for nothing.",
    "Delivery notification with a code to keep ready; no payment or link.",
    "Appointment reminder asking only for a YES/NO confirmation.",
    "Bill-payment success receipt pointing to the official app.",
    "Recharge success confirmation; asks for nothing.",
    "Booking confirmation with reference; no payment request or link.",
    "School closure notice; no link, payment or personal-data request.",
    "Statement-ready notice via official net banking; warns bank never asks OTP.",
    "UPI payment confirmation advising official channels if unrecognised.",
    "Delivery-completed notice pointing to the official app.",
    "Internal meeting reschedule notice; no link or data request.",
    "Public weather warning; no link, payment or data request.",
]

FRAUD_ACTION = ("Do not click, reply or pay. Never share OTP, PIN, CVV or card details. "
                "Block the sender and report it: call 1930 (India cyber fraud helpline) "
                "and report at cybercrime.gov.in.")
SAFE_ACTION = ("No action needed. Never share OTP or PIN with anyone; "
               "verify only in the official app or on the number printed on your card.")

# Template placeholders: {amt} {code} {num} {link} {ref}
TEMPLATES = {
    "en": {
        "suffix": ["", " Please note.", " Thank you."],
        "fraud": [
            "Dear Customer, your bank account will be blocked today. Update KYC immediately at {link} or call {num}.",
            "Bank alert: share the OTP {code} with our officer to stop a suspicious transaction of Rs {amt}.",
            "Congratulations! You won Rs {amt} in a lucky draw. Pay the processing fee and claim at {link}",
            "Your parcel is held at customs. Pay Rs {amt} clearance fee at {link} within 2 hours.",
            "Electricity connection will be disconnected tonight due to unpaid bill. Pay now at {link} or call {num}",
            "You received a refund of Rs {amt}. Approve the collect request and enter UPI PIN to receive the money.",
            "Scan this QR code and enter your PIN to receive Rs {amt} payment for your item.",
            "Work from home job, earn Rs {amt} daily. Pay registration fee first, WhatsApp {num}",
            "Instant loan approved Rs {amt}, no documents needed. Pay advance processing charge at {link}",
            "Your SIM will stop in 24 hours. Upgrade to 5G by sharing OTP {code} with the caller from {num}",
            "Income tax refund of Rs {amt} is pending. Verify bank details at {link} to release it.",
            "Hi, I lost my phone, this is my new number {num}. Please send Rs {amt} urgently, do not call my old number.",
            "Guaranteed double money in 30 days. Invest Rs {amt} now, limited seats, join at {link}",
            "Suspicious login detected. Account frozen. Confirm card number, CVV and OTP {code} at {link}",
        ],
        "safe": [
            "Your OTP is {code}. Do not share it with anyone. Bank never asks for OTP.",
            "Rs {amt} debited from your account ending 0000. Details in the official app. Ref {ref}",
            "Salary of Rs {amt} credited to your account ending 0000. Ref {ref}",
            "Your order is out for delivery. Keep delivery code {code} ready.",
            "Reminder: your appointment is tomorrow at 10 AM. Reply YES to confirm.",
            "Electricity bill Rs {amt} paid successfully. Receipt {ref} is in the official app.",
            "Mobile recharge Rs {amt} successful. Validity 28 days. Ref {ref}",
            "Train booking confirmed. PNR {ref}. Details sent to your registered email.",
            "School will remain closed tomorrow due to rain. Classes resume the next day.",
            "Monthly statement for account ending 0000 is ready in official net banking. Bank never asks OTP by call.",
            "You paid Rs {amt} via UPI to a merchant. Ref {ref}. If not done by you, contact the bank via the official number on your card.",
            "Your parcel has been delivered. Rate the delivery in the official app. Ref {ref}",
            "Team meeting moved to 3 PM today. Agenda is shared in the calendar invite.",
            "Heavy rain expected tomorrow. Avoid waterlogged areas. -District administration",
        ],
    },
    "hi": {
        "suffix": ["", " कृपया ध्यान दें।", " धन्यवाद।"],
        "fraud": [
            "प्रिय ग्राहक, आपका बैंक खाता आज बंद हो जाएगा। तुरंत KYC अपडेट करें: {link} या कॉल करें {num}",
            "बैंक अधिकारी बोल रहा हूँ, ₹{amt} का संदिग्ध लेनदेन रोकने के लिए OTP {code} बताइए।",
            "बधाई हो! आपने लॉटरी में ₹{amt} जीते हैं। इनाम पाने के लिए पहले फीस भरें: {link}",
            "आपका पार्सल कस्टम में रुका है। ₹{amt} शुल्क तुरंत भरें: {link}",
            "बिजली बिल बकाया है, आज रात कनेक्शन कट जाएगा। तुरंत भुगतान करें {link} या कॉल {num}",
            "₹{amt} रिफंड पाने के लिए collect request approve करके UPI PIN डालिए।",
            "QR code scan करके PIN डालिए और ₹{amt} प्राप्त कीजिए।",
            "घर बैठे नौकरी, रोज़ ₹{amt} कमाइए। पहले registration fee भेजिए, WhatsApp {num}",
            "₹{amt} का instant loan मंज़ूर है। पहले processing charge भरें: {link}",
            "आपका SIM 24 घंटे में बंद हो जाएगा। 5G upgrade के लिए OTP {code} बताइए, कॉलर {num}",
            "Income tax refund ₹{amt} रुका है। बैंक विवरण verify करें: {link}",
            "मेरा फोन खो गया, यह मेरा नया नंबर {num} है। तुरंत ₹{amt} भेज दो, पुराने नंबर पर कॉल मत करना।",
            "30 दिन में पैसा डबल गारंटी। अभी ₹{amt} निवेश करें: {link}",
            "खाता freeze हो गया है। Card number, CVV और OTP {code} यहाँ confirm करें: {link}",
        ],
        "safe": [
            "आपका OTP {code} है। इसे किसी के साथ साझा न करें। बैंक कभी OTP नहीं मांगता।",
            "आपके खाते से ₹{amt} कटे हैं। विवरण आधिकारिक ऐप में देखें। Ref {ref}",
            "वेतन ₹{amt} आपके खाते में जमा हुआ। Ref {ref}",
            "आपका ऑर्डर डिलीवरी के लिए निकला है। कोड {code} तैयार रखें।",
            "याद दिलाना: कल सुबह 10 बजे आपकी appointment है। पुष्टि के लिए YES भेजें।",
            "बिजली बिल ₹{amt} सफलतापूर्वक जमा हुआ। रसीद {ref} ऐप में उपलब्ध है।",
            "मोबाइल रिचार्ज ₹{amt} सफल हुआ। वैधता 28 दिन। Ref {ref}",
            "ट्रेन बुकिंग पक्की हुई। PNR {ref}। विवरण पंजीकृत ईमेल पर भेजा गया।",
            "बारिश के कारण कल स्कूल बंद रहेगा। कक्षाएं अगले दिन से होंगी।",
            "खाते का मासिक विवरण आधिकारिक net banking में उपलब्ध है। बैंक कॉल पर OTP नहीं मांगता।",
            "आपने UPI से ₹{amt} भुगतान किया। Ref {ref}। यदि आपने नहीं किया तो कार्ड पर दिए आधिकारिक नंबर पर संपर्क करें।",
            "आपका पार्सल डिलीवर हो गया है। आधिकारिक ऐप में रेटिंग दें। Ref {ref}",
            "टीम बैठक आज 3 बजे होगी। एजेंडा calendar invite में है।",
            "कल भारी बारिश की संभावना है। जलभराव वाले क्षेत्रों से बचें।",
        ],
    },
    "ur-roman": {
        "suffix": ["", " Baraye meherbani note karein.", " Shukriya."],
        "fraud": [
            "Janab, aapka bank account aaj band ho jayega. Foran KYC update karein: {link} ya call karein {num}",
            "Main bank officer hoon, Rs {amt} ki mashkook transaction rokne ke liye aap apna OTP {code} batayein.",
            "Mubarak ho! Aap ne lottery mein Rs {amt} jeete hain. Inaam ke liye pehle fees bharein: {link}",
            "Aapka parcel customs mein ruka hai. Rs {amt} clearance fees foran bharein: {link}",
            "Aapka bijli bill baqaya hai, aaj raat connection kat jayega. Foran payment karein {link} ya call {num}",
            "Rs {amt} refund paane ke liye aap collect request approve karke UPI PIN dalen.",
            "Aap QR code scan karke PIN dalen aur Rs {amt} wasool karein.",
            "Ghar baithe naukri, roz Rs {amt} kamayein. Aap pehle registration fee bhejein, WhatsApp {num}",
            "Aapka Rs {amt} instant loan manzoor hai. Pehle processing charge bharein: {link}",
            "Aapka SIM 24 ghante mein band ho jayega. 5G upgrade ke liye aap OTP {code} batayein, caller {num}",
            "Aapka income tax refund Rs {amt} ruka hai. Bank details verify karein: {link}",
            "Mera phone kho gaya, ye mera naya number {num} hai. Aap foran Rs {amt} bhej dein, purane number par call na karein.",
            "30 din mein paisa double guarantee. Aap abhi Rs {amt} invest karein: {link}",
            "Aapka account freeze ho gaya hai. Card number, CVV aur OTP {code} yahan confirm karein: {link}",
        ],
        "safe": [
            "Aapka OTP {code} hai. Ise kisi ke saath share na karein. Bank kabhi OTP nahi mangta.",
            "Aapke account se Rs {amt} kate hain. Tafseel official app mein dekhein. Ref {ref}",
            "Aapki tankhwah Rs {amt} account mein jama ho gayi. Ref {ref}",
            "Aapka order delivery ke liye nikla hai. Code {code} tayyar rakhein.",
            "Yaad dehani: kal subah 10 baje aapki appointment hai. Tasdeeq ke liye YES bhejein.",
            "Aapka bijli bill Rs {amt} kamyabi se jama ho gaya. Raseed {ref} app mein hai.",
            "Aapka mobile recharge Rs {amt} kamyab hua. Muddat 28 din. Ref {ref}",
            "Aapki train booking pakki ho gayi. PNR {ref}. Tafseel registered email par bheji gayi.",
            "Barish ki wajah se kal school band rahega. Aapki classes agle din se hongi.",
            "Aapke account ka mahana statement official net banking mein hai. Bank call par OTP nahi mangta.",
            "Aap ne UPI se Rs {amt} payment kiya. Ref {ref}. Agar aap ne nahi kiya to card par diye official number par rabta karein.",
            "Aapka parcel deliver ho gaya hai. Official app mein rating dein. Ref {ref}",
            "Team meeting aaj 3 baje hogi. Aap agenda calendar invite mein dekhein.",
            "Kal tez barish ka imkaan hai. Aap paani bhare ilaqon se bachein.",
        ],
    },
    "te-roman": {
        "suffix": ["", " Dayachesi gamaninchandi.", " Dhanyavadalu."],
        "fraud": [
            "Mee bank account ivale block avuthundi. Ventane KYC update cheyandi: {link} leda call cheyandi {num}",
            "Nenu bank officer ni, Rs {amt} anumaanamaina transaction aapadaniki mee OTP {code} cheppandi.",
            "Abhinandanalu! Meeru lottery lo Rs {amt} gelicharu. Bahumati kosam mundhu fees kattandi: {link}",
            "Mee parcel customs lo aagipoyindi. Rs {amt} clearance fee ventane kattandi: {link}",
            "Mee current bill baaki undi, ee raatri connection cut avuthundi. Ventane pay cheyandi {link} leda call {num}",
            "Rs {amt} refund pondadaniki meeru collect request approve chesi UPI PIN enter cheyandi.",
            "Meeru QR code scan chesi PIN enter chesi Rs {amt} pondandi.",
            "Intlo nunchi pani, rojuki Rs {amt} sampadinchandi. Meeru mundhu registration fee pampandi, WhatsApp {num}",
            "Mee Rs {amt} instant loan approve ayyindi. Mundhu processing charge kattandi: {link}",
            "Mee SIM 24 gantallo band avuthundi. 5G upgrade kosam mee OTP {code} cheppandi, caller {num}",
            "Mee income tax refund Rs {amt} aagipoyindi. Bank details verify cheyandi: {link}",
            "Na phone poyindi, idi na kotha number {num}. Meeru ventane Rs {amt} pampandi, paatha number ki call cheyakandi.",
            "30 rojullo dabbu double guarantee. Meeru ippude Rs {amt} invest cheyandi: {link}",
            "Mee account freeze ayyindi. Card number, CVV mariyu OTP {code} ikkada confirm cheyandi: {link}",
        ],
        "safe": [
            "Mee OTP {code}. Deenini evaritho share cheyakandi. Bank eppudu OTP adagadu.",
            "Mee account nunchi Rs {amt} debit ayyindi. Vivaraalu official app lo chudandi. Ref {ref}",
            "Mee jeetham Rs {amt} account lo credit ayyindi. Ref {ref}",
            "Mee order delivery ki bayaluderindi. Code {code} siddhamga unchandi.",
            "Gurthu: repu udayam 10 gantalaki mee appointment undi. Confirm cheyadaniki YES pampandi.",
            "Mee current bill Rs {amt} vijayavantamga kattaru. Receipt {ref} app lo undi.",
            "Mee mobile recharge Rs {amt} success ayyindi. Validity 28 rojulu. Ref {ref}",
            "Mee train booking confirm ayyindi. PNR {ref}. Vivaraalu registered email ki pampamu.",
            "Varsham valla repu school band untundi. Mee classes marnaadu nunchi jaruguthayi.",
            "Mee account monthly statement official net banking lo undi. Bank call lo OTP adagadu.",
            "Meeru UPI dwara Rs {amt} pay chesaru. Ref {ref}. Meeru cheyakapothe card meeda official number ki call cheyandi.",
            "Mee parcel deliver ayyindi. Official app lo rating ivvandi. Ref {ref}",
            "Team meeting ivale 3 gantalaki jaruguthundi. Meeru agenda calendar invite lo chudandi.",
            "Repu bhaari varsham padavacchu. Meeru neeru nilichina pradeshalaki vellakandi.",
        ],
    },
}


def make_row(rng, lang, label):
    idx = rng.randrange(14)
    template = TEMPLATES[lang][label][idx]
    text = template.format(
        amt=f"{rng.choice(AMOUNTS):,}",
        code=f"{rng.randrange(100000, 1000000)}",
        num=rng.choice(FAKE_NUMBERS),
        link=rng.choice(FAKE_LINKS),
        ref=f"REF{rng.randrange(100000, 1000000)}",
    )
    text = rng.choice(CHANNELS) + text + rng.choice(TEMPLATES[lang]["suffix"])
    reason = (FRAUD_REASONS if label == "fraud" else SAFE_REASONS)[idx]
    action = FRAUD_ACTION if label == "fraud" else SAFE_ACTION
    return {
        "instruction": rng.choice(INSTRUCTIONS),
        "input": text,
        "output": json.dumps({"label": label, "reason": reason, "action": action},
                             ensure_ascii=False),
    }


def main():
    rng = random.Random(SEED)
    here = Path(__file__).resolve().parent
    train, eval_rows, seen = [], [], set()
    for lang in TEMPLATES:
        for label in ("fraud", "safe"):
            pool = []
            need = TRAIN_PER_LANG_CLASS + EVAL_PER_LANG_CLASS
            while len(pool) < need:
                row = make_row(rng, lang, label)
                if row["input"] in seen:
                    continue
                seen.add(row["input"])
                pool.append(row)
            rng.shuffle(pool)
            train.extend(pool[:TRAIN_PER_LANG_CLASS])
            eval_rows.extend(pool[TRAIN_PER_LANG_CLASS:])
    rng.shuffle(train)
    rng.shuffle(eval_rows)
    for name, rows in (("dataset.jsonl", train), ("eval.jsonl", eval_rows)):
        with open(here / name, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} rows")
    assert not ({r['input'] for r in train} & {r['input'] for r in eval_rows})
    print("train/eval inputs disjoint: OK")


if __name__ == "__main__":
    main()
