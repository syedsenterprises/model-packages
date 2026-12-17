#!/usr/bin/env python3
"""Generate synthetic SEO title/meta/slug data. Deterministic (seed 42).

Task: topic + keyword + intent -> JSON {title, meta_description, slug}
  title <= 60 chars, meta_description <= 150 chars, slug hyphenated.
  No clickbait, no false claims, no invented statistics: outputs contain
  no digits, percentages, prices, superlatives or hype words by design.

Writes dataset.jsonl (900 train) and eval.jsonl (100, disjoint
topic/keyword/intent combos, stratified 10 per intent) beside this file.
Each row: {"instruction": ..., "input": ..., "output": "<JSON string>"}.
Zero personal data: all topics are generic.
"""
import json
import os
import random
import re

SEED = 42
TRAIN_PER_INTENT = 90
EVAL_PER_INTENT = 10
HERE = os.path.dirname(os.path.abspath(__file__))

# (category, topic, keyword) -- generic topics only, no brands/people/places.
TOPICS = [
    # SEO / marketing
    ("seo", "improving a slow website", "website speed optimization"),
    ("seo", "writing helpful blog posts", "blog content writing"),
    ("seo", "choosing topics for a small blog", "content topic research"),
    ("seo", "setting up a business profile on search", "local business listing"),
    ("seo", "writing product descriptions for an online shop", "product description writing"),
    ("seo", "planning a simple email newsletter", "email newsletter planning"),
    ("seo", "growing an email list with a signup form", "email list building"),
    ("seo", "using social media for a small shop", "social media marketing"),
    ("seo", "measuring website visits with analytics", "website analytics basics"),
    ("seo", "improving internal links on a website", "internal linking strategy"),
    ("seo", "writing clear page headings", "heading structure for web pages"),
    ("seo", "adding image descriptions for accessibility", "image alt text"),
    ("seo", "planning content for a new website", "website content planning"),
    ("seo", "checking a website for broken links", "broken link checking"),
    ("seo", "writing a clear about page", "about page writing"),
    # Small business
    ("business", "pricing handmade products", "handmade product pricing"),
    ("business", "keeping simple business records", "small business bookkeeping"),
    ("business", "writing invoices for freelance work", "freelance invoice writing"),
    ("business", "handling customer complaints politely", "customer complaint handling"),
    ("business", "planning a small shop inventory", "shop inventory planning"),
    ("business", "picking a name for a new business", "choosing a business name"),
    ("business", "writing a simple business plan", "small business plan"),
    ("business", "managing cash flow in a small business", "small business cash flow"),
    ("business", "hiring a first part-time helper", "hiring part-time staff"),
    ("business", "setting opening hours for a shop", "shop opening hours"),
    ("business", "packaging products for shipping", "product packaging for shipping"),
    ("business", "offering refunds in an online shop", "online shop refund policy"),
    ("business", "collecting customer feedback", "customer feedback collection"),
    ("business", "planning seasonal promotions", "seasonal promotion planning"),
    ("business", "keeping business documents organised", "business document organization"),
    # Home / DIY
    ("home", "fixing a dripping tap", "dripping tap repair"),
    ("home", "painting a small bedroom", "bedroom painting"),
    ("home", "organising a kitchen cupboard", "kitchen cupboard organization"),
    ("home", "cleaning a washing machine", "washing machine cleaning"),
    ("home", "removing stains from cotton clothes", "cotton stain removal"),
    ("home", "fixing a squeaky door", "squeaky door repair"),
    ("home", "sealing gaps around windows", "window gap sealing"),
    ("home", "choosing curtains for a living room", "living room curtains"),
    ("home", "arranging furniture in a small room", "small room furniture layout"),
    ("home", "storing winter clothes", "winter clothes storage"),
    ("home", "cleaning tile grout", "tile grout cleaning"),
    ("home", "unblocking a slow sink drain", "slow drain unblocking"),
    ("home", "hanging pictures on a wall", "hanging wall pictures"),
    ("home", "keeping a home first aid kit", "home first aid kit"),
    ("home", "preparing a home for heavy rain", "home rain preparation"),
    # Cooking
    ("cooking", "making fluffy rice on the stove", "stovetop rice cooking"),
    ("cooking", "planning weekly family meals", "weekly meal planning"),
    ("cooking", "storing fresh vegetables", "vegetable storage"),
    ("cooking", "baking bread at home", "homemade bread baking"),
    ("cooking", "making a simple vegetable soup", "vegetable soup recipe"),
    ("cooking", "cooking lentils in a pressure cooker", "pressure cooker lentils"),
    ("cooking", "reducing food waste in the kitchen", "kitchen food waste reduction"),
    ("cooking", "choosing ripe fruit at the market", "choosing ripe fruit"),
    ("cooking", "making homemade yoghurt", "making yoghurt at home"),
    ("cooking", "freezing cooked meals safely", "freezing cooked meals"),
    ("cooking", "seasoning food without much salt", "low salt seasoning"),
    ("cooking", "cleaning a cast iron pan", "cast iron pan cleaning"),
    ("cooking", "sharpening kitchen knives", "kitchen knife sharpening"),
    ("cooking", "growing herbs on a windowsill", "windowsill herb growing"),
    ("cooking", "planning a packed lunch", "packed lunch planning"),
    # Study / career
    ("study", "revising for an exam in short sessions", "exam revision planning"),
    ("study", "taking useful class notes", "class note taking"),
    ("study", "writing a first resume", "resume writing for beginners"),
    ("study", "preparing for a job interview", "job interview preparation"),
    ("study", "learning touch typing", "touch typing practice"),
    ("study", "improving spoken English at home", "spoken english practice"),
    ("study", "studying maths with worked examples", "maths study methods"),
    ("study", "writing a formal email", "formal email writing"),
    ("study", "planning a study timetable", "study timetable planning"),
    ("study", "remembering vocabulary with flashcards", "vocabulary flashcards"),
    ("study", "picking a suitable online course", "choosing an online course"),
    ("study", "building a simple portfolio", "portfolio building"),
    ("study", "asking for a reference letter", "reference letter request"),
    ("study", "managing time as a student", "student time management"),
    ("study", "proofreading an essay", "essay proofreading"),
    # Tech
    ("tech", "backing up phone photos", "phone photo backup"),
    ("tech", "choosing a password manager", "password manager selection"),
    ("tech", "organising files on a laptop", "laptop file organization"),
    ("tech", "setting up two-factor authentication", "two-factor authentication setup"),
    ("tech", "clearing space on an Android phone", "android storage cleanup"),
    ("tech", "using spreadsheets for a household budget", "household budget spreadsheet"),
    ("tech", "recording clear audio on a phone", "phone audio recording"),
    ("tech", "editing photos on a phone", "phone photo editing"),
    ("tech", "joining an online meeting from home", "online meeting setup"),
    ("tech", "protecting a home wifi network", "home wifi security"),
    ("tech", "transferring files between phones", "phone file transfer"),
    ("tech", "using keyboard shortcuts", "keyboard shortcuts"),
    ("tech", "scanning documents with a phone", "phone document scanning"),
    ("tech", "managing app notifications", "app notification management"),
    ("tech", "choosing a laptop for study", "laptop buying for students"),
    # Fitness / wellness (general habits, no medical claims)
    ("wellness", "starting a walking routine", "walking routine for beginners"),
    ("wellness", "stretching after desk work", "desk stretching routine"),
    ("wellness", "planning home workouts without equipment", "home workout planning"),
    ("wellness", "improving sleep habits", "sleep habit improvement"),
    ("wellness", "drinking enough water during the day", "daily water intake habits"),
    ("wellness", "taking breaks from screens", "screen break habits"),
    ("wellness", "building a morning routine", "morning routine planning"),
    ("wellness", "cycling safely in traffic", "cycling safety basics"),
    ("wellness", "warming up before exercise", "exercise warm-up routine"),
    ("wellness", "keeping a simple fitness journal", "keeping a fitness journal"),
    ("wellness", "choosing comfortable walking shoes", "walking shoe selection"),
    ("wellness", "practising balance exercises at home", "home balance exercises"),
    ("wellness", "planning rest days between workouts", "workout rest day planning"),
    ("wellness", "sitting comfortably at a desk", "desk posture setup"),
    ("wellness", "meditating for a few minutes a day", "daily meditation practice"),
    # Gardening / pets
    ("garden", "growing tomatoes in pots", "growing tomatoes in pots"),
    ("garden", "watering houseplants correctly", "houseplant watering"),
    ("garden", "starting a compost bin", "compost bin setup"),
    ("garden", "pruning a rose bush", "rose bush pruning"),
    ("garden", "growing chillies at home", "growing chillies at home"),
    ("garden", "feeding a new puppy", "puppy feeding basics"),
    ("garden", "training a dog to walk on a lead", "dog lead training"),
    ("garden", "keeping a cat indoors happily", "indoor cat care"),
    ("garden", "cleaning a fish tank", "fish tank cleaning"),
    ("garden", "choosing plants for a shady balcony", "shade balcony plants"),
    ("garden", "saving seeds from vegetables", "vegetable seed saving"),
    ("garden", "dealing with aphids on plants", "aphid control on plants"),
    ("garden", "repotting a houseplant", "repotting houseplants"),
    ("garden", "growing mint without it spreading", "growing mint in pots"),
    ("garden", "preparing soil for vegetables", "vegetable soil preparation"),
    # Travel
    ("travel", "packing a carry-on bag", "carry-on packing"),
    ("travel", "planning a budget weekend trip", "budget weekend trip planning"),
    ("travel", "travelling by train with children", "train travel with children"),
    ("travel", "choosing travel insurance", "travel insurance selection"),
    ("travel", "keeping documents safe while travelling", "travel document safety"),
    ("travel", "planning a day trip by bus", "bus day trip planning"),
    ("travel", "finding vegetarian food while travelling", "vegetarian travel food"),
    ("travel", "packing for rainy weather", "rainy weather packing"),
    ("travel", "planning a road trip with rest stops", "road trip planning"),
    ("travel", "visiting a museum with children", "museum visits with children"),
    # Money basics (no promises, no advice claims)
    ("money", "making a monthly household budget", "monthly budget planning"),
    ("money", "tracking daily expenses", "expense tracking"),
    ("money", "saving for an emergency fund", "emergency fund saving"),
    ("money", "understanding a bank statement", "bank statement basics"),
    ("money", "comparing savings accounts", "savings account comparison"),
    ("money", "avoiding common online payment scams", "online payment scam safety"),
    ("money", "planning for school fees", "school fee planning"),
    ("money", "reducing electricity bills at home", "reducing electricity bills"),
    ("money", "shopping for groceries on a budget", "grocery budget shopping"),
    ("money", "keeping receipts organised", "receipt organization"),
    # Productivity / creators
    ("creator", "planning a content calendar", "content calendar planning"),
    ("creator", "filming videos with a phone", "phone video filming"),
    ("creator", "writing captions for social posts", "social media caption writing"),
    ("creator", "recording a podcast at home", "home podcast recording"),
    ("creator", "editing short videos", "short video editing"),
    ("creator", "designing a simple poster", "poster design basics"),
    ("creator", "organising ideas in a notebook", "idea notebook organization"),
    ("creator", "running a weekly review", "weekly review routine"),
    ("creator", "decluttering a desk", "desk decluttering"),
    ("creator", "focusing on one task at a time", "single-task focus habits"),
]

# intent key -> (human label, title templates, meta templates, slug suffix)
# {K} = Title-Cased keyword, {k} = keyword, {t} = topic.
INTENTS = {
    "how_to": ("how-to guide",
        ["{K}: Step-by-Step Guide", "How to Approach {K}",
         "{K} Explained Step by Step", "{K}: A Practical How-To Guide"],
        ["Learn {t} step by step. This guide explains {k} in plain language, with practical checks and mistakes to avoid.",
         "A step-by-step guide to {k}, covering {t} in plain language with practical checks.",
         "This guide walks through {t}, explaining {k} clearly from start to finish."],
        "guide"),
    "beginner_guide": ("beginner guide",
        ["{K} for Beginners", "Getting Started With {K}",
         "{K}: A Beginner Guide", "{K} Basics for Beginners"],
        ["New to {k}? This beginner guide covers {t} in plain language, with simple first steps and common questions.",
         "A beginner-friendly introduction to {k}, covering {t} with clear first steps.",
         "Start here for {k}: a plain-language guide to {t} for beginners."],
        "for-beginners"),
    "checklist": ("checklist",
        ["{K} Checklist", "{K}: A Practical Checklist",
         "{K} Checklist: What to Cover", "A Simple {K} Checklist"],
        ["Use this {k} checklist when {t}. It lists what to prepare, what to check, and what people often forget.",
         "A practical {k} checklist covering {t}, from preparation to final checks.",
         "This checklist for {k} helps you cover the essentials of {t} without missing steps."],
        "checklist"),
    "tips": ("tips",
        ["{K}: Practical Tips", "Useful Tips for {K}",
         "{K} Tips for Everyday Use", "Practical {K} Tips"],
        ["Practical tips for {t}, covering {k} habits that are simple to follow and easy to keep up.",
         "Useful {k} tips for {t}, explained in plain language with everyday examples.",
         "Simple, practical advice on {k}, focused on {t} at home or at work."],
        "tips"),
    "mistakes_to_avoid": ("mistakes to avoid",
        ["{K} Mistakes to Avoid", "Common {K} Mistakes",
         "{K}: Mistakes to Watch For", "Avoiding Common {K} Mistakes"],
        ["Common mistakes people make when {t}, and how to avoid them. A clear look at {k} pitfalls and simple fixes.",
         "Avoid these common {k} mistakes when {t}, with simple ways to put things right.",
         "This guide covers frequent {k} mistakes during {t} and how to avoid each one."],
        "mistakes-to-avoid"),
    "comparison": ("comparison",
        ["{K} Options Compared", "Comparing {K} Options",
         "{K}: How to Choose", "{K} Compared: What to Consider"],
        ["Comparing {k} options side by side: what each approach offers for {t}, and how to choose what fits your needs.",
         "A clear comparison of {k} options for {t}, covering costs, effort, and trade-offs.",
         "How to choose between {k} options when {t}, with the main differences explained."],
        "options-compared"),
    "troubleshooting": ("troubleshooting",
        ["{K} Problems and Fixes", "Troubleshooting {K}",
         "{K}: Common Issues", "{K} Troubleshooting Guide"],
        ["Troubleshooting common {k} problems that come up when {t}, with checks to try before calling for help.",
         "Common {k} issues during {t} and simple fixes to try, explained step by step.",
         "A troubleshooting guide for {k}: likely causes, simple checks, and when to get help."],
        "troubleshooting"),
    "planning": ("planning guide",
        ["{K}: A Planning Guide", "Planning Your {K}",
         "{K} Plan: Where to Start", "How to Plan {K}"],
        ["Plan {t} with a clear {k} plan: what to decide first, what to prepare, and how to keep track of progress.",
         "A planning guide for {k}, covering {t} from first decisions to a simple schedule.",
         "How to plan {k} when {t}, with preparation steps and a realistic timeline."],
        "planning-guide"),
    "examples": ("examples",
        ["{K} Examples", "{K}: Examples and Ideas",
         "{K} Examples to Learn From", "Examples of {K} in Practice"],
        ["Examples of {k} in practice, showing different approaches to {t} that you can adapt to your own situation.",
         "See {k} examples and ideas for {t}, with notes on what works in each case.",
         "Practical {k} examples covering {t}, from simple setups to more detailed ones."],
        "examples"),
    "faq": ("frequently asked questions",
        ["{K}: Common Questions", "Common Questions About {K}",
         "{K} Questions, Answered Simply", "{K}: Questions and Answers"],
        ["Common questions about {k}, answered in plain language, including what to know before {t}.",
         "Frequently asked questions on {k} and {t}, with short, clear answers.",
         "Answers to common {k} questions, covering the basics of {t}."],
        "common-questions"),
}

INSTRUCTIONS = [
    'Generate an SEO title, meta description, and URL slug for the given topic, keyword, and intent. '
    'Title at most 60 characters, meta description at most 150 characters. '
    'No clickbait, no false claims, no invented statistics. '
    'Reply with JSON only: {"title": ..., "meta_description": ..., "slug": ...}.',
    'Write an SEO title (60 characters or fewer), a meta description (150 characters or fewer), '
    'and a URL slug for this topic, keyword, and intent. Keep it honest: no clickbait, '
    'no false claims, no invented numbers. Output JSON only with keys title, meta_description, slug.',
    'Create a search title, meta description, and slug from the topic, keyword, and intent below. '
    'Limits: title <= 60 characters, meta description <= 150 characters. '
    'Do not use clickbait, false claims, or made-up statistics. Respond with JSON only: '
    '{"title": ..., "meta_description": ..., "slug": ...}.',
    'For the given topic, keyword, and intent, produce an SEO title, meta description, and URL slug. '
    'The title must be 60 characters or less and the meta description 150 characters or less. '
    'Avoid clickbait, false claims, and invented statistics. Return JSON only.',
    'Turn this topic, keyword, and intent into an SEO title (max 60 characters), '
    'meta description (max 150 characters), and slug. Honest wording only: no clickbait, '
    'no false claims, no invented stats. JSON only: {"title": ..., "meta_description": ..., "slug": ...}.',
]

ACRONYMS = {"seo", "diy", "faq", "faqs", "cv", "ai", "ux", "ui", "wifi"}
SMALL = {"a", "an", "the", "to", "for", "with", "and", "or", "of", "in", "on", "at", "by"}


def title_case(text):
    words = text.split()
    out = []
    for i, w in enumerate(words):
        parts = w.split("-")
        cased = []
        for p in parts:
            low = p.lower()
            if low in ACRONYMS:
                cased.append(low.upper() if low != "wifi" else "WiFi")
            elif low in SMALL and i > 0:
                cased.append(low)
            else:
                cased.append(low.capitalize())
        out.append("-".join(cased))
    return " ".join(out)


def slugify(text, max_len=60):
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if len(slug) <= max_len:
        return slug
    cut = slug[:max_len].rsplit("-", 1)[0].strip("-")
    return cut or slug[:max_len].strip("-")


def fit_title(templates, keyword, rng):
    order = templates[:]
    rng.shuffle(order)
    for tpl in order:
        title = tpl.format(K=title_case(keyword))
        if len(title) <= 60:
            return title
    # Fallback: keyword alone (keywords are kept short), then trim words.
    title = title_case(keyword)
    while len(title) > 60 and " " in title:
        title = title.rsplit(" ", 1)[0]
    return title[:60].strip()


def fit_meta(templates, topic, keyword, rng):
    order = templates[:]
    rng.shuffle(order)
    for tpl in order:
        meta = tpl.format(t=topic, k=keyword)
        if len(meta) <= 150:
            return meta
    meta = f"Guide to {keyword}: {topic} explained in plain language."
    if len(meta) > 150:  # trim topic words, keyword stays near the front
        meta = meta[:147].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return meta


def make_row(category, topic, keyword, intent_key, rng):
    label, titles, metas, suffix = INTENTS[intent_key]
    title = fit_title(titles, keyword, rng)
    meta = fit_meta(metas, topic, keyword, rng)
    slug = slugify(f"{keyword} {suffix.replace('-', ' ')}")
    assert len(title) <= 60 and len(meta) <= 150, (title, meta)
    assert keyword.lower() in meta.lower(), meta
    return {
        "instruction": rng.choice(INSTRUCTIONS),
        "input": f"Topic: {topic}\nKeyword: {keyword}\nIntent: {label}",
        "output": json.dumps(
            {"title": title, "meta_description": meta, "slug": slug},
            ensure_ascii=False),
    }


def main():
    rng = random.Random(SEED)
    combos_by_intent = {k: [] for k in INTENTS}
    for category, topic, keyword in TOPICS:
        for intent_key in INTENTS:
            combos_by_intent[intent_key].append((category, topic, keyword))
    train, ev = [], []
    for intent_key, combos in combos_by_intent.items():
        rng.shuffle(combos)
        need = TRAIN_PER_INTENT + EVAL_PER_INTENT
        assert len(combos) >= need, (intent_key, len(combos))
        for combo in combos[:EVAL_PER_INTENT]:
            ev.append(make_row(*combo, intent_key, rng))
        for combo in combos[EVAL_PER_INTENT:need]:
            train.append(make_row(*combo, intent_key, rng))
    rng.shuffle(train)
    rng.shuffle(ev)
    # Disjointness guard on the full input (topic+keyword+intent).
    assert not ({r["input"] for r in train} & {r["input"] for r in ev})
    assert len({r["input"] for r in train}) == len(train)
    assert len({r["input"] for r in ev}) == len(ev)
    for name, rows in (("dataset.jsonl", train), ("eval.jsonl", ev)):
        path = os.path.join(HERE, name)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
