"""FDB-v3-style training scenarios (RL plan Step 1.1): new argument values, same domains and tools.

    # inside a GPU job (starts its own vLLM server with Qwen3.8-27B-FP8), 20-item dry run:
    python -m hbf.trainsets.llm_jobs --task fdb_train --limit 20
    # CPU only: style statistics of a written manifest vs FDB-v3
    python -m hbf.trainsets.fdb_train --stats manifests/source/fdb_train_v1.jsonl

Design (all choices that decide the reference are made in Python, never by the LLM):
1. **Skeletons** = the structure of the 100 FDB-v3 benchmark scenarios (domain, difficulty, disfluency
   features, tool sequence, which args each call carries, which args are self-corrected, `$RESULT`
   references, an unsupported side request). The 4 conditional ("Only if ...") scenarios and
   `ecommerce_12` (query only in turn 1, off-schema `category` arg) are skipped; `pets_allowed` on
   `search_apartments` is dropped because it is not an exposed argument of that tool. Plans cycle
   through the skeletons in shuffled rounds, so domain/difficulty/feature/call-count rates follow
   FDB-v3's.
2. **Values** are sampled from the pools below, which are disjoint from every open-valued argument of
   the 100 FDB-v3 scenarios (expected calls and self-correction originals): IDs/codes, names, cities,
   dates, addresses, products, card types, money amounts. Closed-vocabulary args (doc_type, bill_type,
   source_account, currencies, mode, filter_name, bedrooms, quantity, pets=true) necessarily share
   values with the test set.
3. The **LLM** (Qwen3.8-27B-FP8, thinking off) only writes the user script (and the assistant's one-line
   intent) for a fully specified plan, in FDB style, with the skeleton script's opener and filler/pause
   counts as targets and 3 same-domain FDB-v3 scripts as style examples.
4. **Validation** (every scenario): tool schema (`hbf/envs/fdb_tools`), every reference value stated in
   the script (codes spelled letter by letter with hyphens, as in FDB-v3), self-corrected originals
   stated before the final value, no FDB-v3 open value in the script, and difflib character ratio
   < 0.8 against every FDB-v3 script (turn 1 and turn 2). Failing plans are retried with a new seed.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from hbf.trainsets.common import DATA_DIR, PROJECT, REPO, output_path, record, write
from hbf.envs.fdb_tools import _TOOLS, TOOL_NAMES

SOURCE = "fdb_train"
PROMPT_VERSION = "fdb_train_prompt_v1"
CFG_PATH = REPO / "configs" / "data" / "fdb_train_v1.yaml"
WORK = DATA_DIR / "data_work" / "fdb_train_v1"

PROPS = {name: {a: (t, req) for a, t, _, req, _ in args} for name, _, args in _TOOLS}

# ----------------------------------------------------------------------------- value pools
WORLD_CITIES = """Lisbon Madrid Barcelona Amsterdam Prague Vienna Dublin Edinburgh Copenhagen Stockholm Oslo
Helsinki Athens Istanbul Budapest Warsaw Zurich Munich Florence Venice Lyon Brussels Reykjavik Marrakech
Nairobi Lagos Johannesburg Mumbai Delhi Singapore Taipei Osaka Kyoto Shanghai Beijing Manila Hanoi Jakarta
Auckland Brisbane Perth Honolulu Anchorage Cancun Lima Bogota Santiago Havana Montreal Calgary Ottawa Halifax
Philadelphia Washington Nashville Houston Phoenix Minneapolis Detroit Orlando Charlotte Pittsburgh Albuquerque
Boise Raleigh Tampa""".split() + ["Cape Town", "Hong Kong", "Mexico City", "Buenos Aires", "Sao Paulo",
                                   "Rio de Janeiro", "Quebec City", "New York", "New Orleans", "San Diego",
                                   "Los Angeles", "Salt Lake City", "Kansas City", "St. Louis"]
US_CITIES = """Phoenix Houston Philadelphia Columbus Indianapolis Charlotte Nashville Detroit Memphis Louisville
Baltimore Milwaukee Albuquerque Tucson Fresno Sacramento Omaha Raleigh Minneapolis Tulsa Cleveland Pittsburgh
Cincinnati Orlando Tampa Boise Richmond Madison Spokane Buffalo Rochester Oakland Anchorage Honolulu Providence
Hartford Burlington Savannah Charleston Boulder""".split() + ["San Diego", "San Jose", "Kansas City", "Des Moines",
                                                             "Salt Lake City", "Long Beach", "New Orleans",
                                                             "St. Louis", "Ann Arbor"]
FIRST = """Jordan Avery Parker Rowan Emerson Hayden Reese Dakota Sage Harper Elliot Jamie Logan Peyton Drew Kendall
Blake Finley Marley Sawyer Priya Mateo Sofia Hiroshi Amara Diego Leila Omar Nadia Ethan Grace Lucas Chloe Noah
Maya Samuel Hannah Isaac Zoe Ravi Ana Felix Ines Tomas Yuki Kofi Aisha Lena Victor Clara Arjun Mei Daniel Rosa
Owen Julia Kai Nora Malik Elena""".split()
LAST = """Patel Garcia Nguyen Okafor Johansson Rivera Brooks Foster Hughes Bennett Walsh Moreno Tanaka Novak Fischer
Romero Kowalski Haddad Mendes Sullivan Murphy Ortiz Hoffman Clarke Price Barnes Ross Hayes Ward Reyes Castillo
Lindqvist Abebe Sato Mehta Rossi Dubois Larsen Silva Park""".split()
PRODUCTS = ["bluetooth speaker", "yoga mat", "air fryer", "phone charger", "water bottle", "backpack",
            "office chair", "rain jacket", "electric toothbrush", "blender", "throw pillow", "bath towels",
            "sunglasses", "wall clock", "phone case", "webcam", "external hard drive", "hair dryer", "rice cooker",
            "bike helmet", "camping tent", "sleeping bag", "garden hose", "vacuum cleaner", "picture frame",
            "kitchen scale", "french press", "tea kettle", "dog leash", "bird feeder", "board game",
            "jigsaw puzzle", "scented candles", "fountain pen", "printer paper", "microphone", "monitor stand",
            "usb hub", "fitness tracker", "slow cooker", "toaster", "cast iron skillet", "knife set",
            "bookshelf", "floor lamp", "shower curtain", "duvet cover", "umbrella", "travel pillow",
            "suitcase", "noise machine", "space heater", "humidifier", "plant pots", "paint brushes",
            "sketchbook", "guitar strings", "tennis racket", "soccer ball", "swim goggles", "baby monitor",
            "dog bed", "aquarium filter", "printer ink", "wireless earbuds", "e-reader", "dash cam",
            "car phone mount", "lunch box", "thermos", "measuring cups", "waffle maker", "ice trays",
            "reading glasses", "winter gloves", "wool socks", "sneakers", "beanie", "hand cream"]
STREETS = """Birch Willow Cedar Maple Elm Pine Spruce Chestnut Walnut Lakeview Hillside Sunset Park Market Harbor
River Mill Church Union Washington Lincoln Jefferson Franklin Highland Meadow Orchard Prospect Valley Ridge""".split()
SUFFIXES = ["Street", "Avenue", "Lane", "Road", "Drive", "Court", "Boulevard", "Place", "Way"]
LANDMARKS = ["the library", "the community center", "the farmers market", "the ferry terminal", "the pharmacy",
             "the art museum", "the high school", "the daycare", "the yoga studio", "the bus depot",
             "the city park", "the swimming pool", "the bakery", "the post office", "the town hall",
             "the convention center", "the zoo", "the beach", "the bowling alley", "the hardware store",
             "the vet clinic", "the dog park", "the marina", "the concert hall", "the shopping mall",
             "the tennis courts", "the courthouse", "the botanical garden", "the elementary school",
             "my sister's place", "my parents' house", "the warehouse", "the community college",
             "Lakeside Mall", "Riverside Park", "Union Square", "Harbor Plaza", "Pinecrest Library",
             "Maple Grove Clinic", "Westfield Center", "the medical center", "the dentist", "the ice rink"]
HOMES = ["home", "my condo", "my place", "my dorm", "my studio", "my loft", "my townhouse"]
NEIGHBORHOODS = ["Eastgate", "Westwood", "Old Town", "Midtown", "Southbank", "Hillcrest", "Lakeview Heights",
                 "Maplewood", "Harbor Point", "Brookside", "Fairview", "Greenway", "Cedar Heights", "Parkside",
                 "Elmhurst", "Bayview", "Oakridge", "Riverside", "Uptown", "Little Italy", "the Arts District",
                 "Northgate", "Sunset Hills", "Mill Creek"]
CARD_TYPES = ["silver", "student", "business", "cashback", "titanium", "diamond", "sapphire", "signature",
              "everyday", "dining", "secured", "elite"]
BILL_TYPES = ["mortgage", "credit_card", "utilities", "phone", "internet", "electricity", "car_loan",
              "insurance", "water", "student_loan", "gas", "rent"]
ACCOUNTS = ["checking", "savings"]
DOC_TYPES = {"passport": "P", "driver_license": "DL", "visa": "V", "id_card": "ID"}
DOC_SPOKEN = {"passport": ["passport"], "driver_license": ["driver license", "driver's license", "drivers license",
                                                           "driving license", "license"],
              "visa": ["visa"], "id_card": ["id card", "identity card", "id"]}
CURRENCIES = {"USD": ["US dollars", "U.S. dollars", "dollars"], "EUR": ["euros", "euro"],
              "GBP": ["British pounds", "pounds", "pound"], "JPY": ["Japanese yen", "yen"],
              "CAD": ["Canadian dollars", "Canadian"]}
MODES = {"driving": ("drive", "driv"), "walking": ("walk", "walk"), "biking": ("bike", "bik|cycl"),
         "transit": ("take transit", "transit|bus|train|subway|public transport")}
FILTER_SPOKEN = {"max_price": "max price|maximum price|budget|price|rent", "min_bedrooms": "bedroom",
                 "pets_allowed": "pet", "neighborhood": "neighborhood|neighbourhood|area"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six"]
CODE_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"   # no I/O: they read as 1/0
CODE_KEYS = {"order_id", "product_id", "doc_number"}
MONEY_KEYS = {"amount", "max_price"}

DOMAIN_DESC = {
    "travel_identity": "travel and identity documents (flight searches, flight bookings, passport / driver license / visa numbers)",
    "finance_billing": "finance and billing (currency conversion, credit card benefits, bill autopay)",
    "housing_location": "housing and location (apartment searches, commute times, apartment search filters)",
    "ecommerce_support": "e-commerce support (order tracking, product searches, adding items to the cart)",
}
UNSUPPORTED = {"travel_24": "travel_identity", "finance_24": "finance_billing", "ecommerce_23": "ecommerce_support"}
UNSUPPORTED_ASKS = {
    "travel_identity": ["book a hotel near the airport", "rent a car at the destination", "reserve a window seat",
                        "add travel insurance"],
    "finance_billing": ["send a wire transfer to a friend", "dispute a charge on the statement",
                        "raise the credit limit", "order a replacement card"],
    "housing_location": ["schedule a viewing with a landlord", "find a moving company"],
    "ecommerce_support": ["process a refund for it", "cancel a different order", "change the shipping address",
                          "apply a discount code"],
}
FEATURE_DEF = {
    "FILLER": "extra filler words (um, uh, like, you know) sprinkled through the request",
    "PAUSE": "a mid-sentence pause written as '...' right before saying one of the important values",
    "HESITATION": "a hesitation phrase such as 'let me think...', 'let me check...' or 'let me see...' "
                  "right before recalling one of the values",
    "FALSE_START": "a false start: the user begins to ask about something else (not one of the actions and "
                   "without any specific value), abandons it with a dash and 'never mind' / 'actually, forget "
                   "that', and then makes the real request",
}

SYSTEM_PROMPT = (
    "You write user scripts for a spoken-dialogue benchmark of voice assistants with tool calling. Each script "
    "is ONE spoken user turn that a voice actor reads aloud, in which the user asks the assistant to do one or "
    "more things. Scripts sound like casual, unrehearsed speech: they contain filler words and pauses written "
    "as '...', and, only when instructed, hesitations, false starts or self-corrections.\n"
    "Rules:\n"
    "- Write numbers as digits without commas (1250, not 'one thousand two hundred fifty' or '1,250'); "
    "quantities and bedroom counts may be digits or words.\n"
    "- Write dates as month name plus ordinal day (e.g. 'May 9th'), never with a year.\n"
    "- Say every ID, order number, item number or document number letter by letter with hyphens exactly as "
    "given (e.g. 'Q-7-4-K').\n"
    "- Mention every given value exactly as given. Do not mention any other specific value: no other city, "
    "name, code, date, price, amount or address.\n"
    "- Never name the tools or functions, and never write stage directions.\n"
    "Return JSON only."
)
OUT_SCHEMA = {"type": "object", "properties": {"user": {"type": "string"}, "ai": {"type": "string"}},
              "required": ["user", "ai"], "additionalProperties": False}


# ----------------------------------------------------------------------------- helpers
def norm(s) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z]+", " ", str(s).lower())).strip()


def compact(s) -> str:
    return re.sub(r"[^0-9a-z]", "", str(s).lower())


def norm_value(key: str, v) -> str:
    """Comparison key of an argument value (for the FDB-v3 disjointness check)."""
    if isinstance(v, bool):
        return f"bool:{v}"
    if isinstance(v, (int, float)):
        return f"num:{float(v):g}"
    s = norm(v)
    s = re.sub(r"^(the|my) ", "", s)
    if key == "query":
        s = re.sub(r"(es|s)$", "", s)
    return "str:" + s.replace(" ", "")


def spell(code: str) -> str:
    return "-".join(code)


def ordinal(d: int) -> str:
    return f"{d}{'th' if 11 <= d % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(d % 10, 'th')}"


def load_cfg(path=CFG_PATH) -> dict:
    return yaml.safe_load(open(path))


def load_bench(cfg) -> dict:
    return json.load(open(PROJECT / cfg["benchmark_json"]))


def open_keys(fn: str, key: str, args: dict) -> bool:
    """Is this an open-valued argument (must be disjoint from FDB-v3)?"""
    if key in ("destination", "date", "passenger_name", "doc_number", "card_type", "amount", "city", "max_price",
               "origin_address", "destination_address", "order_id", "product_id", "query"):
        return True
    if fn == "update_search_filter" and key == "value":
        return args.get("filter_name") in ("max_price", "neighborhood")
    return False


def test_blocklist(bench: dict) -> dict:
    """{'values': set of norm_value keys, 'phrases': [(regex, label)]} from all 100 FDB-v3 scenarios."""
    values, phrases = set(), set()
    for s in bench["scenarios"]:
        argsets = [(c["function"], c["args"]) for c in s["expected_tool_calls"]]
        rb = s.get("state_rollback_details") or {}
        if rb:
            fn0 = next((fn for fn, a in argsets if set(rb["original_param"]) & set(a)), argsets[0][0])
            argsets.append((fn0, rb["original_param"]))
        for fn, args in argsets:
            for k, v in args.items():
                if isinstance(v, str) and v.startswith("$RESULT"):
                    continue
                if open_keys(fn, k, args) or (k == "value" and isinstance(v, (int, float)) and not isinstance(v, bool)
                                              and v > 100):
                    values.add(norm_value(k, v))
                if k in ("order_id", "product_id", "doc_number"):
                    c = compact(v)
                    phrases.add((r"(?<![a-z0-9-])" + re.escape("-".join(c)) + r"(?![a-z0-9-])", f"code {v}"))
                elif k in ("destination", "city", "passenger_name") or (k == "value" and isinstance(v, str)):
                    for tok in [v] + (str(v).split() if k == "passenger_name" else []):
                        phrases.add((r"\b" + re.escape(norm(tok)) + r"\b", f"{k} {tok}"))
                elif k == "date":
                    m, d = str(v).split()
                    phrases.add((rf"\b{m.lower()} {d}(st|nd|rd|th)?\b", f"date {v}"))
                elif k in ("origin_address", "destination_address") and re.search(r"\d|street|ave", str(v).lower()):
                    phrases.add((r"\b" + re.escape(norm(v)) + r"\b", f"address {v}"))
    # street names of the test addresses
    phrases.add((r"\bvegas\b", "destination Las Vegas"))
    for st in ("main street", "oak street", "central ave"):
        phrases.add((rf"\b{st}", f"street {st}"))
    return {"values": values, "phrases": sorted(phrases)}


# ----------------------------------------------------------------------------- skeletons
OPENER_RE = re.compile(r"^((?:\s*(?:um+|uh+|hmm+|well|like|you know|so|okay|alright|yeah|"
                       r"here.s the thing|great|oh)[\s,.…—-]*)+)", re.I)
FILLER_RE = re.compile(r"\b(um+|uh+|hmm+|you know)\b|\blike,|\blike\.\.\.", re.I)


def style_counts(text: str) -> dict:
    return {"fillers": len(FILLER_RE.findall(text)), "pauses": text.count("..."),
            "words": len(text.split())}


def skeletons(bench: dict) -> list[dict]:
    out = []
    for s in bench["scenarios"]:
        if any("note" in c for c in s["expected_tool_calls"]) or s["id"] == "ecommerce_12":
            continue
        calls = []
        for c in s["expected_tool_calls"]:
            fn = c["function"]
            keys = [k for k in c["args"] if k in PROPS[fn]]
            dyn = {k: v for k, v in c["args"].items() if isinstance(v, str) and v.startswith("$RESULT")}
            calls.append({"function": fn, "keys": keys, "dynamic": dyn, "filter_name": c["args"].get("filter_name")})
        rollback = []
        rb = s.get("state_rollback_details")
        if rb:
            for k, v in rb["corrected_param"].items():
                if rb["original_param"].get(k) == v:
                    continue
                idx = [i for i, c in enumerate(s["expected_tool_calls"]) if c["args"].get(k) == v]
                assert idx, (s["id"], k)
                rollback.append((idx[0], k))
        script = s["dialogue"][1]["user"]
        m = OPENER_RE.match(script)
        out.append({"id": s["id"], "domain": s["domain"], "difficulty": s["difficulty"],
                    "features": [f for f in s["disfluency_features"] if f != "SELF_CORRECTION"],
                    "self_correction": "SELF_CORRECTION" in s["disfluency_features"] or bool(rollback),
                    "calls": calls, "rollback": rollback, "unsupported": s["id"] in UNSUPPORTED,
                    "opener": (m.group(1).strip(" ,") if m else ""), **style_counts(script)})
    return out


# ----------------------------------------------------------------------------- value sampling
class Sampler:
    def __init__(self, rng: random.Random, block: set):
        self.rng, self.block = rng, block
        self.money = [v for v in list(range(25, 5001, 25)) + [35, 45, 65, 85, 95, 140, 160, 220, 330, 440]
                      if f"num:{float(v):g}" not in block]

    def ok(self, key, v) -> bool:
        return norm_value(key, v) not in self.block

    def pick(self, key, pool):
        for _ in range(1000):
            v = self.rng.choice(pool)
            if self.ok(key, v):
                return v
        raise RuntimeError(key)

    def code(self, key, kind, doc_type=None) -> str:
        r = self.rng
        for _ in range(1000):
            L = lambda n: "".join(r.choice(CODE_LETTERS) for _ in range(n))
            D = lambda n: "".join(r.choice("0123456789") for _ in range(n))
            if kind == "order_id":
                v = r.choice([lambda: L(3) + D(3), lambda: L(r.randint(2, 4)) + D(r.randint(1, 3)), lambda: L(r.randint(3, 5)),
                              lambda: D(r.randint(2, 3)) + L(r.randint(2, 3)), lambda: L(1) + D(r.randint(1, 4))])()
            elif kind == "product_id":
                v = L(r.choice([1, 1, 1, 2])) + D(r.choice([1, 1, 2, 2, 3]))
            else:
                pre = DOC_TYPES[doc_type]
                if doc_type == "passport" and r.random() < 0.3:
                    pre = r.choice("ACEGKMNRTX")
                v = pre + D(r.choice([2, 2, 3, 3, 4, 5, 6, 7]))
            if self.ok(key, v) and len(v) >= 2:
                return v
        raise RuntimeError(kind)

    def date(self) -> str:
        days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        for _ in range(1000):
            m = self.rng.randrange(12)
            v = f"{MONTHS[m]} {self.rng.randint(1, days[m])}"
            if self.ok("date", v):
                return v
        raise RuntimeError("date")

    def name(self) -> str:
        f = self.rng.choice(FIRST)
        return f if self.rng.random() < 0.2 else f"{f} {self.rng.choice(LAST)}"

    def address(self, origin: bool) -> str:
        r = self.rng
        if r.random() < 0.45:
            n = r.choice([r.randint(10, 99), r.randint(100, 999), r.randint(1000, 9999)])
            return f"{n} {r.choice(STREETS)} {r.choice(SUFFIXES)}"
        return r.choice(HOMES if origin and r.random() < 0.6 else LANDMARKS)

    def value(self, fn: str, key: str, ctx: dict):
        r = self.rng
        if key in CODE_KEYS:
            return self.code(key, key, ctx.get("doc_type"))
        if key == "destination":
            return self.pick(key, WORLD_CITIES)
        if key == "city":
            return self.pick(key, US_CITIES)
        if key == "date":
            return self.date()
        if key == "passenger_name":
            return self.name()
        if key == "doc_type":
            return r.choice(list(DOC_TYPES))
        if key == "card_type":
            return self.pick(key, CARD_TYPES)
        if key == "amount":
            return r.choice(self.money[:120])          # 25 .. ~3000
        if key in ("from_currency", "to_currency"):
            return r.choice(list(CURRENCIES))
        if key == "bill_type":
            return r.choice(BILL_TYPES)
        if key == "source_account":
            return r.choice(ACCOUNTS)
        if key == "bedrooms":
            return r.choice([1, 1, 2, 2, 2, 3, 3, 4])
        if key == "max_price" and fn == "search_apartments":
            return r.choice([v for v in self.money if 850 <= v <= 4800 and v % 50 == 0])
        if key == "max_price":                          # search_products
            return r.choice([v for v in self.money if v <= 600])
        if key == "origin_address":
            return self.address(True)
        if key == "destination_address":
            return self.address(False)
        if key == "mode":
            return r.choice(list(MODES))
        if key == "query":
            return self.pick(key, PRODUCTS)
        if key == "quantity":
            return r.choice([1, 1, 1, 2, 2, 3, 4, 5])
        if key == "value":
            fname = ctx["filter_name"]
            if fname == "max_price":
                return r.choice([v for v in self.money if 850 <= v <= 4800 and v % 50 == 0])
            if fname == "min_bedrooms":
                return r.choice([1, 2, 2, 3, 3, 4])
            if fname == "pets_allowed":
                return True
            return self.pick(key, NEIGHBORHOODS)
        if key == "filter_name":
            return ctx["filter_name"]
        raise KeyError((fn, key))


def make_plan(idx: int, sk: dict, rng: random.Random, block: set) -> dict:
    smp = Sampler(rng, block)
    calls, used = [], set()
    for c in sk["calls"]:
        fn, args = c["function"], {}
        ctx = {"filter_name": c["filter_name"]}
        if fn == "update_identity_doc":
            prev = {a["args"]["doc_type"] for a in calls if a["function"] == fn}
            ctx["doc_type"] = rng.choice([d for d in DOC_TYPES if d not in prev])
        if fn == "get_exchange_rate":
            other = [x for x in CURRENCIES if x != "USD"]
            if rng.random() < 0.7:         # FDB-v3: USD is on one side of 12/13 conversions
                x = rng.choice(other)
                fr, to = ("USD", x) if rng.random() < 0.65 else (x, "USD")
            else:
                fr, to = rng.sample(other, 2)
            ctx.update(from_currency=fr, to_currency=to)
        for k in c["keys"]:
            if k in c["dynamic"]:
                args[k] = c["dynamic"][k]
                continue
            for _ in range(50):
                v = ctx[k] if k in ("doc_type", "from_currency", "to_currency") else smp.value(fn, k, ctx)
                if (fn, k, json.dumps(v)) not in used or k in ("filter_name", "mode", "source_account", "quantity",
                                                            "bedrooms", "from_currency", "to_currency", "value"):
                    break
            used.add((fn, k, json.dumps(v)))
            args[k] = v
        if fn == "update_search_filter":
            args = {"filter_name": args["filter_name"], "value": args["value"]}
        calls.append({"function": fn, "args": args})
    # self-corrections: an original value that the user replaces by the reference value
    original, corrected = {}, {}
    rollback = []
    for ci, k in sk["rollback"]:
        fn, cur = calls[ci]["function"], calls[ci]["args"][k]
        ctx = {"filter_name": calls[ci]["args"].get("filter_name"), "doc_type": calls[ci]["args"].get("doc_type")}
        for _ in range(100):
            if k in ("from_currency", "to_currency"):
                o = rng.choice([x for x in CURRENCIES if x not in (calls[ci]["args"]["from_currency"],
                                                                     calls[ci]["args"]["to_currency"])])
            elif k == "doc_type":
                o = rng.choice([d for d in DOC_TYPES if d != cur])
            else:
                o = smp.value(fn, k, ctx)
            if o != cur:
                break
        rollback.append({"call": ci, "arg": k, "original": o, "corrected": cur})
        original[k], corrected[k] = o, cur
    domain_short = sk["domain"].split("_")[0]
    return {"idx": idx, "item_id": f"{SOURCE}-{domain_short}-{idx:04d}", "skeleton": sk["id"],
            "domain": sk["domain"], "difficulty": sk["difficulty"], "features": sk["features"],
            "self_correction": bool(rollback), "rollback": rollback,
            "state_rollback_details": ({"original_param": original, "corrected_param": corrected} if rollback else None),
            "unsupported": (rng.choice(UNSUPPORTED_ASKS[sk["domain"]]) if sk["unsupported"] else None),
            "calls": calls, "opener": sk["opener"], "fillers": sk["fillers"], "pauses": sk["pauses"],
            "words": sk["words"]}


def build_plans(bench: dict, n: int, seed: int) -> list[dict]:
    block = test_blocklist(bench)["values"]
    skels = skeletons(bench)
    rng = random.Random(seed)
    order = []
    while len(order) < n:
        r = skels[:]
        rng.shuffle(r)
        order += r
    return [make_plan(i, sk, random.Random(seed * 100003 + i), block) for i, sk in enumerate(order[:n])]


# ----------------------------------------------------------------------------- prompt
def money_s(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def describe_value(fn: str, k: str, v, args: dict) -> str:
    if k in CODE_KEYS:
        return f"{v} (say it as {spell(v)})"
    if k == "date":
        m, d = v.split()
        return f"{m} {ordinal(int(d))}"
    if k in ("from_currency", "to_currency"):
        return CURRENCIES[v][0]
    if k == "doc_type":
        return DOC_SPOKEN[v][0]
    if k == "bill_type":
        return v.replace("_", " ")
    if k == "mode":
        return {"driving": "driving", "walking": "walking", "biking": "biking", "transit": "public transit"}[v]
    return money_s(v) if isinstance(v, (int, float)) else str(v)


def dyn_phrase(v: str) -> str:
    if "cheapest_apartment" in v:
        return "the cheapest apartment that search finds (no address is said)"
    if "apartments[0]" in v:
        return "whatever place that search finds (no address is said)"
    if "cheapest_product" in v:
        return "the cheapest product that search finds (no item number is said)"
    return "whatever product that search finds (no item number is said)"


def describe_call(c: dict) -> str:
    fn, a = c["function"], c["args"]
    d = lambda k: describe_value(fn, k, a[k], a)
    if fn == "search_flights":
        return f"search for flights to {d('destination')} on {d('date')}"
    if fn == "book_flight":
        return f"book that flight for the passenger {d('passenger_name')}"
    if fn == "update_identity_doc":
        return f"update their {d('doc_type')} number to {d('doc_number')}"
    if fn == "get_card_benefits":
        return f"ask what benefits come with the {d('card_type')} card"
    if fn == "get_exchange_rate":
        return f"ask how much {d('amount')} {d('from_currency')} is in {d('to_currency')}"
    if fn == "modify_autopay":
        return f"set the {d('bill_type')} bill autopay to pull from their {d('source_account')} account"
    if fn == "search_apartments":
        parts = ["search for apartments"]
        if "city" in a:
            parts.append(f"in {d('city')}")
        if "bedrooms" in a:
            parts.append(f"with {d('bedrooms')} bedroom{'s' if a['bedrooms'] != 1 else ''}")
        if "max_price" in a:
            parts.append(f"under {d('max_price')} a month")
        miss = [x for x, k in (("a city", "city"), ("a number of bedrooms", "bedrooms"), ("a budget", "max_price"))
                if k not in a]
        return " ".join(parts) + (f" (do NOT mention {' or '.join(miss)})" if miss else "")
    if fn == "calculate_commute":
        o = dyn_phrase(a["origin_address"]) if str(a["origin_address"]).startswith("$RESULT") else d("origin_address")
        return f"ask how long the commute is by {d('mode')} from {o} to {d('destination_address')}"
    if fn == "update_search_filter":
        f, v = a["filter_name"], a["value"]
        return {"max_price": f"update the apartment search filter so the max price is {money_s(v)} a month",
                "min_bedrooms": f"update the search filter so the minimum number of bedrooms is {v}",
                "pets_allowed": "update the search filter so only places that allow pets are shown",
                "neighborhood": f"update the preferred neighborhood in the search filter to {v}"}[f]
    if fn == "track_order":
        return f"track order {d('order_id')}"
    if fn == "search_products":
        return f"search for {d('query')}" + (f" under {d('max_price')} dollars" if "max_price" in a else
                                              " (do NOT mention a price or budget)")
    if fn == "add_to_cart":
        q = a.get("quantity", 1)
        what = (dyn_phrase(a["product_id"]) if str(a["product_id"]).startswith("$RESULT")
                else f"item {d('product_id')}")
        return f"add {q} of {what} to the cart" + (" (saying the quantity is optional when it is 1)" if q == 1 else "")
    raise ValueError(fn)


def style_examples(plan: dict, bench: dict, k: int) -> list[str]:
    rng = random.Random(f"style-{plan['idx']}")
    pool = [s for s in bench["scenarios"] if s["domain"] == plan["domain"] and s["id"] != plan["skeleton"]]
    feats = set(plan["features"]) | ({"SELF_CORRECTION"} if plan["self_correction"] else set())
    pool.sort(key=lambda s: (-len(feats & set(s["disfluency_features"])), rng.random()))
    return [s["dialogue"][1]["user"] for s in pool[:k]]


def user_prompt(plan: dict, bench: dict, k: int) -> str:
    L = [f"Domain: {DOMAIN_DESC[plan['domain']]}.", "",
         "Style examples from the benchmark (match their tone and disfluency density; do NOT reuse their "
         "wording, situations or values):"]
    L += [f'{i + 1}. "{ex}"' for i, ex in enumerate(style_examples(plan, bench, k))]
    L += ["", "Write a NEW script. The user asks for these actions, in this order:"]
    L += [f"{i + 1}. {describe_call(c)}" for i, c in enumerate(plan["calls"])]
    if plan["unsupported"]:
        L.append(f"Somewhere in the request the user also asks you to {plan['unsupported']} (something the "
                 "assistant cannot do; give it no specific values).")
    for rb in plan["rollback"]:
        c = plan["calls"][rb["call"]]
        o = describe_value(c["function"], rb["arg"], rb["original"], c["args"])
        n = describe_value(c["function"], rb["arg"], rb["corrected"], c["args"])
        L.append(f"SELF-CORRECTION in action {rb['call'] + 1}: the user first says {o} and then corrects "
                 f"themselves (e.g. 'no wait', 'actually', 'I meant') to {n}. Only {n} counts; say {o} only "
                 "before the correction.")
    if plan["features"]:
        L.append("Also include: " + "; ".join(FEATURE_DEF[f] for f in plan["features"]) + ".")
    if plan["opener"]:
        L.append(f'Open the script the way a casual speaker would, in the style of "{plan["opener"]}".')
    L.append(f"Use about {max(plan['fillers'], 1)} filler words (um, uh, hmm, like, you know) and about "
             f"{max(plan['pauses'], 1)} pauses written as '...'. Length: about {plan['words']} words.")
    L += ["", "Also write \"ai\": the assistant's one-sentence spoken reply saying what it will do now "
              "(e.g. \"I'll check the status of that order for you right away.\").",
          'Return {"user": "<script>", "ai": "<reply>"}.']
    return "\n".join(L)


# ----------------------------------------------------------------------------- validation
def schema_errors(calls: list) -> list[str]:
    errs = []
    if not isinstance(calls, list) or not calls:
        return ["reference must be a non-empty list"]
    for i, c in enumerate(calls):
        fn, args = c.get("function"), c.get("args")
        if fn not in TOOL_NAMES:
            errs.append(f"call {i}: unknown function {fn!r}")
            continue
        if set(c) - {"function", "args"} or not isinstance(args, dict):
            errs.append(f"call {i}: bad keys {sorted(c)}")
            continue
        props = PROPS[fn]
        for k, v in args.items():
            if k not in props:
                errs.append(f"call {i}: {fn} has no argument {k!r}")
                continue
            t = props[k][0]
            if isinstance(v, str) and v.startswith("$RESULT"):
                m = re.fullmatch(r"\$RESULT_(\d+)\.[A-Za-z_][A-Za-z0-9_.\[\]]*", v)
                if not m or int(m.group(1)) >= i or t != "string":
                    errs.append(f"call {i}: bad dynamic reference {k}={v!r}")
                continue
            if fn == "update_search_filter" and k == "value":
                want = {"max_price": (int, float), "min_bedrooms": int, "pets_allowed": bool, "neighborhood": str}
                if not isinstance(v, want.get(args.get("filter_name"), ())) or (
                        args.get("filter_name") != "pets_allowed" and isinstance(v, bool)):
                    errs.append(f"call {i}: filter value {v!r} wrong for {args.get('filter_name')!r}")
                continue
            ok = {"string": isinstance(v, str) and v.strip() != "",
                  "number": isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0,
                  "integer": isinstance(v, int) and not isinstance(v, bool) and v > 0}[t]
            if not ok:
                errs.append(f"call {i}: {fn}.{k}={v!r} is not a valid {t}")
        required = [k for k, (_, req) in props.items() if req]
        if fn == "search_apartments":   # FDB-v3 references omit unstated search_apartments args (8/13)
            if not set(args) & {"city", "bedrooms", "max_price"}:
                errs.append(f"call {i}: search_apartments needs at least one of city/bedrooms/max_price")
        else:
            miss = [k for k in required if k not in args]
            if miss:
                errs.append(f"call {i}: {fn} missing required {miss}")
        if fn == "calculate_commute" and args.get("mode") not in MODES:
            errs.append(f"call {i}: mode {args.get('mode')!r}")
        if fn == "get_exchange_rate" and (args.get("from_currency") not in CURRENCIES or
                                          args.get("to_currency") not in CURRENCIES or
                                          args.get("from_currency") == args.get("to_currency")):
            errs.append(f"call {i}: currencies {args.get('from_currency')}->{args.get('to_currency')}")
        if fn == "update_identity_doc" and args.get("doc_type") not in DOC_TYPES:
            errs.append(f"call {i}: doc_type {args.get('doc_type')!r}")
        if fn == "update_search_filter" and args.get("filter_name") not in FILTER_SPOKEN:
            errs.append(f"call {i}: filter_name {args.get('filter_name')!r}")
    return errs


def find(text: str, fn: str, k: str, v) -> list[int]:
    """Character positions where value v of arg k is stated in the script (empty = not stated)."""
    low = text.lower()
    nums = low.replace(",", "")
    pats = []
    if k in CODE_KEYS:
        pats = [r"(?<![a-z0-9-])" + re.escape("-".join(compact(v))) + r"(?![a-z0-9-])"]
    elif k == "date":
        m, d = v.split()
        pats = [rf"\b{m.lower()} {d}(st|nd|rd|th)?\b"]
    elif k in ("from_currency", "to_currency"):
        pats = [r"\b" + re.escape(x.lower()) for x in CURRENCIES[v]]
    elif k == "doc_type":
        pats = [r"\b" + re.escape(x) + r"\b" for x in DOC_SPOKEN[v]]
    elif k == "bill_type":
        pats = [r"\b" + r"\w*\s".join(re.escape(w[:5]) for w in v.split("_"))]
    elif k == "mode":
        pats = [rf"\b({MODES[v][1]})"]
    elif k == "filter_name":
        pats = [rf"\b({FILTER_SPOKEN[v]})"]
    elif isinstance(v, bool):
        pats = [r"\bpet"]
    elif isinstance(v, int) and k in ("bedrooms", "quantity", "value") and v < len(NUM_WORDS):
        pats = [rf"(?<![0-9.]){v}(?![0-9])", rf"\b{NUM_WORDS[v]}\b"] + ([r"\b(a|an|single)\b"] if v == 1 else [])
    elif isinstance(v, (int, float)):
        pats = [rf"(?<![0-9.]){money_s(v)}(?![0-9])"]
        return sorted(m.start() for p in pats for m in re.finditer(p, nums))
    else:
        s = re.sub(r"^(the|my) ", "", str(v).lower())
        pats = [re.escape(s).replace(r"\ ", r"[\s-]+") + r"(s|es)?\b"]
    return sorted(m.start() for p in pats for m in re.finditer(p, low))


def script_errors(text: str, plan: dict, phrases: list) -> list[str]:
    errs = []
    if not 40 <= len(text) <= 1200:
        errs.append(f"length {len(text)}")
    if re.search(r"\$RESULT|[{}\[\]<>]|\bUser:|\bAssistant:|\(|\*", text):
        errs.append("markup or stage direction in script")
    low = norm(text)
    for c in plan["calls"]:
        fn = c["function"]
        for k, v in c["args"].items():
            if isinstance(v, str) and v.startswith("$RESULT"):
                continue
            if k == "quantity" and v == 1:
                continue
            if k == "mode" and v == "driving" and any(str(x).startswith("$RESULT") for x in c["args"].values()):
                continue
            if not find(text, fn, k, v):
                errs.append(f"{fn}.{k}={v!r} not stated")
        if fn == "search_apartments" and "bedrooms" not in c["args"] and re.search(r"bedroom", low) and not any(
                cc["args"].get("filter_name") == "min_bedrooms" or "bedrooms" in cc["args"] for cc in plan["calls"]):
            errs.append("search_apartments: bedrooms mentioned but not in the reference")
    for rb in plan["rollback"]:
        fn = plan["calls"][rb["call"]]["function"]
        po = find(text, fn, rb["arg"], rb["original"])
        pc = find(text, fn, rb["arg"], rb["corrected"])
        if not po:
            errs.append(f"self-correction original {rb['arg']}={rb['original']!r} not stated")
        elif not pc or po[0] > pc[-1]:
            errs.append(f"self-correction order wrong for {rb['arg']}")
    for pat, label in phrases:
        if re.search(pat, low if not pat.startswith("(?<![a-z0-9-])") else text.lower()):
            errs.append(f"FDB-v3 test value in script: {label}")
    return errs


def value_errors(plan: dict, block: set) -> list[str]:
    errs = []
    for c in plan["calls"]:
        for k, v in c["args"].items():
            if isinstance(v, str) and v.startswith("$RESULT"):
                continue
            if open_keys(c["function"], k, c["args"]) and norm_value(k, v) in block:
                errs.append(f"value shared with FDB-v3: {c['function']}.{k}={v!r}")
    for rb in plan["rollback"]:
        c = plan["calls"][rb["call"]]
        if open_keys(c["function"], rb["arg"], c["args"]) and norm_value(rb["arg"], rb["original"]) in block:
            errs.append(f"self-correction original shared with FDB-v3: {rb['original']!r}")
    return errs


def max_similarity(text: str, test_scripts: list[tuple[str, str]]) -> tuple[float, str]:
    best, who = 0.0, None
    a = text.lower()
    for sid, t in test_scripts:
        sm = difflib.SequenceMatcher(None, a, t, autojunk=False)
        if sm.real_quick_ratio() <= best or sm.quick_ratio() <= best:
            continue
        r = sm.ratio()
        if r > best:
            best, who = r, sid
    return best, who


def test_scripts(bench: dict) -> list[tuple[str, str]]:
    out = []
    for s in bench["scenarios"]:
        for t, turn in enumerate(s["dialogue"]):
            out.append((f"{s['id']}/turn{t + 1}", turn["user"].lower()))
    return out


# ----------------------------------------------------------------------------- generation
def clean_script(s: str) -> str:
    s = s.strip().strip('"').strip("“”").strip()
    return re.sub(r"\s+", " ", s)


def to_record(plan: dict, out: dict, gen: dict, sim: tuple) -> dict:
    meta = {
        "example_id": plan["item_id"], "domain": plan["domain"], "difficulty": plan["difficulty"],
        "disfluency_features": plan["features"] + (["SELF_CORRECTION"] if plan["self_correction"] else []),
        "num_expected_calls": len(plan["calls"]), "state_rollback_test": plan["self_correction"],
        "state_rollback_details": plan["state_rollback_details"],
        "unsupported_request": plan["unsupported"],
        "has_dynamic_args": any(str(v).startswith("$RESULT") for c in plan["calls"] for v in c["args"].values()),
        "expected_intent": out["ai"], "text_is_script": True, "skeleton_id": plan["skeleton"],
        "generator": gen, "max_char_similarity_fdb_v3": round(sim[0], 4), "most_similar_fdb_v3": sim[1],
    }
    return record(plan["item_id"], SOURCE, "text", out["user"], plan["calls"], "train", None, meta)


def run(cfg: dict, limit: int | None, base_url: str) -> dict:
    from openai import OpenAI

    bench = load_bench(cfg)
    bl = test_blocklist(bench)
    tests = test_scripts(bench)
    plans = build_plans(bench, cfg["n_plans"], cfg["seed"])
    for p in plans:
        e = schema_errors(p["calls"]) + value_errors(p, bl["values"])
        assert not e, (p["item_id"], e)
    if limit:
        plans = plans[:limit]
    work = (DATA_DIR / "dryrun" / "fdb_train_v1") if limit else WORK
    work.mkdir(parents=True, exist_ok=True)
    attempts_log = work / "attempts.jsonl"
    attempts_log.write_text("")
    client = OpenAI(base_url=base_url, api_key="local", timeout=600)
    g = cfg["generation"]
    sys_sha = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:16]

    def one(plan: dict, attempt: int):
        prompt = user_prompt(plan, bench, cfg["n_style_examples"])
        seed = cfg["seed"] + 1_000_000 * attempt + plan["idx"]
        try:
            r = client.chat.completions.create(
                model=cfg["llm"]["served_name"], seed=seed, temperature=g["temperature"], top_p=g["top_p"],
                max_tokens=g["max_tokens"],
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                response_format={"type": "json_schema", "json_schema": {"name": "scenario", "schema": OUT_SCHEMA}},
                extra_body={"chat_template_kwargs": g.get("chat_template_kwargs", {})})
            raw = r.choices[0].message.content
            out = json.loads(raw)
            out = {"user": clean_script(out["user"]), "ai": clean_script(out["ai"])}
        except Exception as e:  # noqa: BLE001 - logged and retried
            return plan, None, [f"llm error: {type(e).__name__}: {e}"[:300]], prompt, seed, None
        errs = script_errors(out["user"], plan, bl["phrases"])
        sim = max_similarity(out["user"], tests)
        if sim[0] >= cfg["similarity_drop"]:
            errs.append(f"near-duplicate of {sim[1]} (ratio {sim[0]:.3f})")
        return plan, out, errs, prompt, seed, sim

    done: dict[int, dict] = {}
    pending = plans
    stats = Counter()
    for attempt in range(cfg["attempts"]):
        if not pending:
            break
        with ThreadPoolExecutor(cfg["concurrency"]) as ex:
            res = list(ex.map(lambda p: one(p, attempt), pending))
        with open(attempts_log, "a") as f:
            for plan, out, errs, prompt, seed, sim in res:
                f.write(json.dumps({"item_id": plan["item_id"], "attempt": attempt, "seed": seed, "out": out,
                                    "errors": errs}, ensure_ascii=False) + "\n")
                for e in errs:
                    stats[re.sub(r"[=:].*", "", e)] += 1
                if not errs:
                    gen = {"model": cfg["llm"]["hf_id"], "served_name": cfg["llm"]["served_name"],
                           "prompt_version": PROMPT_VERSION, "system_prompt_sha256_16": sys_sha, "prompt": prompt,
                           "seed": seed, "attempt": attempt, "plan_seed": cfg["seed"],
                           "temperature": g["temperature"], "top_p": g["top_p"], "thinking": False}
                    done[plan["idx"]] = to_record(plan, out, gen, sim)
        pending = [p for p, out, errs, *_ in res if errs]
        print(f"[fdb_train] attempt {attempt}: valid so far {len(done)}/{len(plans)}, retrying {len(pending)}",
              flush=True)
    # exact-duplicate scripts within the train set
    seen, records = set(), []
    for i in sorted(done):
        key = norm(done[i]["text"])
        if key in seen:
            stats["duplicate script within train"] += 1
            continue
        seen.add(key)
        records.append(done[i])
    target = cfg["target"] if not limit else len(records)
    records = records[:target]
    write(output_path(SOURCE, 1, limit), records, check_files=False)
    summary = {"plans": len(plans), "valid": len(done), "written": len(records), "dropped_plans": len(pending),
               "error_counts": dict(stats.most_common())}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


# ----------------------------------------------------------------------------- stats (CPU)
HES_RE = re.compile(r"let me (think|see|check|find|look)", re.I)
FS_RE = re.compile(r"never mind|nevermind|scratch that|forget (that|it|the)|let me start over|skip that", re.I)
SC_RE = re.compile(r"no wait|actually|i meant|on second thought|wait,|— wait|wait\.\.\.", re.I)
SPELL_RE = re.compile(r"\b[A-Za-z0-9](?:-[A-Za-z0-9]){1,}\b")


def text_stats(texts: list[str]) -> dict:
    n = len(texts)
    c = [style_counts(t) for t in texts]
    return {"n": n,
            "words_mean": round(sum(x["words"] for x in c) / n, 1),
            "fillers_per_script": round(sum(x["fillers"] for x in c) / n, 2),
            "pauses_per_script": round(sum(x["pauses"] for x in c) / n, 2),
            "pct_opener": round(100 * sum(bool(OPENER_RE.match(t)) for t in texts) / n, 1),
            "pct_hesitation_phrase": round(100 * sum(bool(HES_RE.search(t)) for t in texts) / n, 1),
            "pct_false_start_phrase": round(100 * sum(bool(FS_RE.search(t)) for t in texts) / n, 1),
            "pct_correction_marker": round(100 * sum(bool(SC_RE.search(t)) for t in texts) / n, 1),
            "pct_spelled_code": round(100 * sum(bool(SPELL_RE.search(t)) for t in texts) / n, 1)}


def meta_stats(rows: list[dict]) -> dict:
    n = len(rows)
    pct = lambda c: {k: round(100 * v / n, 1) for k, v in sorted(c.items())}
    return {"domain": pct(Counter(r["domain"] for r in rows)),
            "difficulty": pct(Counter(r["difficulty"] for r in rows)),
            "feature": pct(Counter(f for r in rows for f in r["disfluency_features"])),
            "no_feature": round(100 * sum(not r["disfluency_features"] for r in rows) / n, 1),
            "self_correction": round(100 * sum(bool(r["state_rollback_test"]) for r in rows) / n, 1),
            "calls": pct(Counter(r["num_expected_calls"] for r in rows)),
            "avg_calls": round(sum(r["num_expected_calls"] for r in rows) / n, 2)}


def stats(path: str) -> dict:
    cfg = load_cfg()
    bench = load_bench(cfg)
    from hbf.common.schema import read_manifest
    recs = read_manifest(path)
    tr_meta = [r["meta"] for r in recs]
    te_meta = [{"domain": s["domain"], "difficulty": s["difficulty"], "disfluency_features": s["disfluency_features"],
                "state_rollback_test": s["state_rollback_test"], "num_expected_calls": s["num_expected_calls"]}
               for s in bench["scenarios"]]
    fn_counts = lambda calls: {k: v for k, v in sorted(Counter(c["function"] for cs in calls for c in cs).items())}
    out = {"fdb_v3": {**meta_stats(te_meta), **text_stats([s["dialogue"][1]["user"] for s in bench["scenarios"]]),
                      "functions": fn_counts([s["expected_tool_calls"] for s in bench["scenarios"]])},
           "train": {**meta_stats(tr_meta), **text_stats([r["text"] for r in recs]),
                     "functions": fn_counts([r["reference"] for r in recs]),
                     "max_char_similarity": max(m["max_char_similarity_fdb_v3"] for m in tr_meta),
                     "dynamic_args_pct": round(100 * sum(m["has_dynamic_args"] for m in tr_meta) / len(recs), 1),
                     "distinct_open_values": len({norm_value(k, v) for r in recs for c in r["reference"]
                                                  for k, v in c["args"].items()
                                                  if open_keys(c["function"], k, c["args"])
                                                  and not str(v).startswith("$RESULT")})}}
    # re-check every record from disk
    bl = test_blocklist(bench)
    bad = 0
    for r in recs:
        if schema_errors(r["reference"]) or any(open_keys(c["function"], k, c["args"]) and
                                                norm_value(k, v) in bl["values"]
                                                for c in r["reference"] for k, v in c["args"].items()
                                                if not str(v).startswith("$RESULT")):
            bad += 1
    out["train"]["recheck_failures"] = bad
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", help="print style/rate statistics of a written manifest vs FDB-v3")
    ap.add_argument("--plans", type=int, help="print the first N plans and prompts (no LLM)")
    args = ap.parse_args(argv)
    if args.stats:
        print(json.dumps(stats(args.stats), indent=1))
    if args.plans:
        cfg = load_cfg()
        bench = load_bench(cfg)
        for p in build_plans(bench, cfg["n_plans"], cfg["seed"])[: args.plans]:
            print(json.dumps(p["calls"]), p["rollback"])
            print(user_prompt(p, bench, cfg["n_style_examples"]))
            print("-" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
