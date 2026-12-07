"""FDB tool-calling scenarios, generator v2 (the paper): nothing derived from the FDB-v3 test.

    # GPU job (one vLLM server, Qwen3.8-27B-FP8); --limit 20 = dry run (10 dev + 10 train plans):
    python -m hbf.trainsets.llm_jobs --task fdb_gen_v2 [--limit 20]
    # CPU: plans and prompts; skeleton statistics; statistics + separation checks of the written manifests
    python -m hbf.trainsets.fdb_gen_v2 --plans 3
    python -m hbf.trainsets.fdb_gen_v2 --skeleton-stats
    python -m hbf.trainsets.fdb_gen_v2 --stats [--jobs 8]

Outputs: manifests/source/fdb_train_v2.jsonl (source fdb_train, split train; half on the 12 FDB-v3 tools, half using
the 8 accessibility tools) and manifests/source/fdb_dev_v1.jsonl (source fdb_dev, split dev; 200 + 100).

Why (ACL review C2): fdb_train_v1 and fdb_train_access_v1 took their skeletons, openers, filler/pause counts and style
examples from the 100 FDB-v3 test scenarios. Here:
1. **Skeletons are sampled from a grammar over the 20 tool schemas** (hbf/envs/fdb_access_tools): 1-3 calls; each call
   carries the tool's required arguments and a sampled subset of its optional ones; a later call may take an id or an
   address that an earlier call returns (`$RESULT_k.<path>`, the CHAINS table); optional self-correction, unsupported
   side request and disfluency features at the rates in configs/data/fdb_gen_v2.yaml; difficulty is computed from the
   number of calls and features. No FDB-v3 scenario, script, opener or count is read by the sampler or the prompt.
2. **Blocklist.** The multi-call structures of both test sets (manifests/source/fdb_v3_v1.jsonl and
   fdb_access_test_v2.jsonl) are never sampled. `block_level: function_sequence` (default) blocks the ordered tool
   sequence, which implies the plan's rule (the signature = ordered (tool, sorted argument names)); `signature` blocks
   only the exact signature. Single-call structures cannot be held out (a lone call is the tool itself).
3. **Style.** The prompt describes the spoken register in words and shows example scripts written for this project
   (EXAMPLES), with their values blocked from every pool and every script. Openers, registers and filler/pause/length
   targets are sampled from this module's own lists and ranges.
4. **Values.** Four pairwise disjoint partitions per value class: FDB-v3 test (blocked), FDB-Access test (blocked: every
   value the test uses, its whole reserved pool and its fresh pools), dev and train (a fixed sha256 rule). Names are
   compared by token, numbered addresses by street name, equipment issues follow their device. Closed-vocabulary
   arguments and deictic origins ("home") are shared. Accessibility contexts and side requests are new lines, also split
   between dev and train, and none is a line used by the FDB-Access test.
5. **Validation** as in hbf/trainsets/fdb_access (schema over the 20 tools, every value stated, codes spelled, strict
   self-correction order, the other closed option not said, each action named), plus: an omitted optional argument must
   not be stated with a non-default value. Similarity: difflib ratio < 0.8 against every FDB-v3 script, every
   FDB-Access test script (both directions) and, for train, every dev script.
The FDB-v3 benchmark file is read only to stay away from it (value blocklist, blocked phrases, similarity corpus).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from hbf.trainsets import fdb_access as A
from hbf.trainsets import fdb_access_v2 as AV2
from hbf.trainsets import fdb_train as F
from hbf.trainsets.common import DATA_DIR, REPO, output_path, record, write
from hbf.envs import fdb_access_tools as T

CFG_PATH = REPO / "configs" / "data" / "fdb_gen_v2.yaml"
PROMPT_VERSION = "fdb_gen_v2_prompt_v1"
SOURCES = {"train": ("fdb_train", 2, "fdb_train_v2"), "dev": ("fdb_dev", 1, "fdb_dev")}   # source, version, id prefix
NEW = set(T.NEW_TOOL_NAMES)
OLD = [t for t in T.TOOL_NAMES if t not in NEW]
DOMAIN = {"search_flights": "travel_identity", "book_flight": "travel_identity", "update_identity_doc": "travel_identity",
          "get_card_benefits": "finance_billing", "get_exchange_rate": "finance_billing", "modify_autopay": "finance_billing",
          "search_apartments": "housing_location", "calculate_commute": "housing_location",
          "update_search_filter": "housing_location", "track_order": "ecommerce_support",
          "search_products": "ecommerce_support", "add_to_cart": "ecommerce_support",
          "find_pharmacy": "health_care", "refill_prescription": "health_care", "find_provider": "health_care",
          "book_medical_appointment": "health_care", "check_claim_status": "health_care",
          "book_accessible_ride": "mobility_home", "schedule_home_care": "mobility_home",
          "request_equipment_repair": "mobility_home"}
DSHORT = {"travel_identity": "travel", "finance_billing": "finance", "housing_location": "housing",
          "ecommerce_support": "ecommerce", "health_care": "health", "mobility_home": "mobility"}
REQUIRED = {name: [a for a, _, _, req, _ in args if req] for name, _, args in T.ALL_TOOLS}
# optional arguments with a default: left out of the reference (value = default) with this probability
OPT_DEFAULT = {("calculate_commute", "mode"): "driving", ("add_to_cart", "quantity"): 1,
               ("refill_prescription", "fulfilment"): "pickup", ("book_medical_appointment", "visit_type"): "in_person",
               ("book_accessible_ride", "mobility_aid"): "none"}
# (producer, consumer, consumer argument, reference paths)
CHAINS = [
    ("search_products", "add_to_cart", "product_id", ["products[0].product_id", "cheapest_product_id"]),
    ("search_apartments", "calculate_commute", "origin_address", ["apartments[0].address", "cheapest_apartment_address"]),
    ("find_pharmacy", "refill_prescription", "pharmacy_id", ["pharmacies[0].pharmacy_id"]),
    ("find_pharmacy", "book_accessible_ride", "dropoff_address", ["pharmacies[0].address"]),
    ("find_pharmacy", "calculate_commute", "destination_address", ["pharmacies[0].address"]),
    ("find_provider", "book_medical_appointment", "provider_id", ["providers[0].provider_id"]),
    ("find_provider", "book_accessible_ride", "dropoff_address", ["providers[0].address"]),
    ("find_provider", "calculate_commute", "destination_address", ["providers[0].address"]),
    ("refill_prescription", "track_order", "order_id", ["order_id"]),
]

# ----------------------------------------------------------------------------- pools added in v2
V2_FIRST = """Abel Bianca Callum Dalia Edmund Freya Gideon Helena Ismael Kenji Lucia Magnus Noor Otis Petra Quincy
Rosalind Stefan Tamsin Ugo Wyatt Xavier Yolanda Zane Aurelio Brigid Cedric Dorothea Elias Fabiola Gareth Hattie Ivo
Josephine Kwame Linnea Matthias Nerys Olumide Pilar""".split()
V2_LAST = """Albright Beaumont Calloway Drummond Easton Falkner Garrido Hargrove Iverson Jankowski Kessler Lachance
Montoya Navarro Oyelowo Pemberton Quintana Rosenthal Stavros Takahashi Underhill Vasquez Winslow Yamamoto Zielinski
Andrade Bergstrom Coelho Delgado Engel Fitzroy Galvez Hoang Ibrahim Jorgensen Kimura Marchetti Nowak Osei
Paredes""".split()
V2_STREETS = """Alpine Briar Canyon Dovetail Elderwood Granite Hazel Jubilee Kittredge Lantern Mulberry Nightingale
Osprey Poplar Quince Saffron Tanager Umber Wisteria Yew Zephyr Bayberry Clementine Dewberry Foxtail Gooseberry
Hollyhock Larch Mayfield Pinnacle""".split()
V2_PLACES = ["Ashgrove Medical Center", "the foot clinic", "the kidney center", "Summit Ridge Rehab",
             "the diabetes clinic", "the allergy clinic", "the day hospital", "Lindenwood Therapy Center",
             "the vision center", "the hand clinic", "Three Rivers Health Center", "the breathing clinic",
             "the falls prevention class", "the lunch club", "the hydrotherapy center", "Greenbank Rehabilitation",
             "the balance clinic", "the orthotics workshop", "the wheelchair clinic", "Copper Creek Medical Plaza",
             "the speech clinic", "the arthritis center", "the dental clinic", "Maplewood Day Center",
             "the heart clinic", "the vascular lab", "Kingsley Outpatient Clinic", "the bone density clinic",
             "the veterans center", "the rec center", "the food pantry", "the credit union", "the garden center",
             "the craft store", "the day lounge", "my cousin's house", "my aunt's place", "my friend's apartment",
             "the bridge club", "the fracture clinic", "Oakhaven Nursing Home", "the hospice", "the foot care salon",
             "the support group hall", "the adaptive sports center", "Elm Court Medical Building"]
V2_PRODUCTS = ["desk lamp", "wireless mouse", "phone stand", "cutting board", "mixing bowls", "oven mitts", "dish rack",
               "laundry basket", "ironing board", "desk organizer", "pencil case", "water filter", "night light",
               "door mat", "coat rack", "shoe rack", "storage bins", "tool kit", "flashlight", "extension cord",
               "smoke detector", "first aid kit", "heating pad", "ice pack", "compression socks", "pill splitter",
               "blood pressure cuff", "pulse oximeter", "digital thermometer", "reading light", "bed tray",
               "seat riser", "sock puller", "kettle tipper", "key holder", "card holder", "cane holder",
               "rollator bag", "wheelchair tray", "bath board", "grab rail", "shower stool", "perching stool",
               "tray trolley", "book rest", "jar gripper", "plug puller", "hot water bottle", "back scrubber",
               "nail clipper with a magnifier"]
V2_CARDS = ["amber", "coral", "crimson", "slate", "opal", "topaz", "quartz", "nova", "orbit", "vertex", "atlas",
            "crest", "compass", "lumen", "unity", "mosaic", "cascade", "solstice", "equinox", "tundra"]
V2_NEIGHBORHOODS = ["Alder Park", "Birchwood", "Cherry Hill", "Deer Valley", "Eagle Ridge", "Fox Chase",
                    "Heritage Square", "Ironbridge", "Laurel Canyon", "Mission Hill", "North Shore", "Orchard Park",
                    "Palmer Woods", "Queensgate", "Rock Creek", "Shady Grove", "Tanglewood", "Vista Verde",
                    "Walnut Hills", "Yorktown", "Bishops Gate", "Carriage Hill", "Dovecote", "Fenwick"]
V2_SPECIALTIES = ["neurosurgeon", "oncologist", "radiologist", "psychiatrist", "psychologist", "dentist", "orthodontist",
                  "periodontist", "oral surgeon", "ear nose and throat doctor", "immunologist", "diabetes educator",
                  "respiratory therapist", "acupuncturist", "massage therapist", "chiropractor", "nutritionist",
                  "foot surgeon", "glaucoma specialist", "retina specialist", "memory specialist", "stroke specialist",
                  "seating specialist", "continence nurse", "cardiac rehab nurse", "hip surgeon", "knee surgeon",
                  "kidney specialist", "liver specialist", "hearing specialist"]
V2_DEVICES = {
    "knee scooter": ["handlebar is loose", "brake cable snapped"],
    "transport chair": ["footplate fell off", "wheels squeak badly"],
    "reclining wheelchair": ["back won't stay upright", "leg rest is bent"],
    "hospital recliner": ["tray table won't latch", "casters won't roll"],
    "overbed lift": ["strap is fraying", "motor hums but won't move"],
    "pool lift": ["seat won't rotate", "battery pack is swollen"],
    "glucose monitor": ["readings keep failing", "screen is cracked"],
    "blood pressure monitor": ["cuff won't inflate", "shows an error code"],
    "feeding pump": ["keeps alarming", "door won't close"],
    "wheelchair ramp": ["surface is cracked", "edge is lifting"],
    "door opener": ["button does nothing", "door closes too fast"],
    "hearing loop": ["hum in the speaker", "no power light"],
    "talking scale": ["voice is too quiet", "won't turn on"],
    "bed hoist": ["spreader bar is bent", "emergency stop is stuck"],
    "riser recliner": ["footrest won't come up", "handset cable is frayed"],
    "stair climber": ["tracks keep slipping", "battery dies after one flight"],
    "wheelchair power pack": ["cuts out on slopes", "switch is sticking"],
    "commode chair": ["brake won't hold", "frame is rusting"],
    "page turner": ["arm keeps jamming", "pedal does not respond"],
    "environmental control unit": ["won't learn new remotes", "microphone is not picking up"],
}
DEVICES_ALL = {**A.DEVICES, **V2_DEVICES}
ISSUE_DEVICE_ALL = {iss: d for src in (A.DEVICES, V2_DEVICES, AV2.FRESH_DEVICES) for d, issues in src.items()
                    for iss in issues}
V2_US = """Abilene Boone Brookings Carbondale Casper Chico Clovis Dothan Dubuque Elko Elmira Enid Galveston Hattiesburg
Joplin Kearney Laredo Lawton Lufkin Marquette Minot Moab Muncie Natchez Ocala Paducah Pocatello Pueblo Racine Roanoke
Salina Sedona Texarkana Tupelo Utica Valdosta Waco Wausau Yakima Zanesville""".split()
V2_WORLD = """Aarhus Gothenburg Tampere Lucerne Geneva Innsbruck Graz Bratislava Brno Wroclaw Poznan Timisoara Varna
Thessaloniki Izmir Tbilisi Yerevan Almaty Tashkent Lahore Dhaka Surabaya Davao Nagoya Kobe Daegu Suva Windhoek Mombasa
Arusha Kumasi Abuja Rabat Alexandria Aqaba""".split() + ["Chiang Mai", "Da Nang"]
FIRST_ALL = F.FIRST + A.EXTRA_FIRST + V2_FIRST
LAST_ALL = F.LAST + A.EXTRA_LAST + V2_LAST
STREETS_ALL = F.STREETS + A.NEW_STREETS + V2_STREETS
_NOT_CITY = {s.lower() for s in STREETS_ALL + FIRST_ALL + LAST_ALL}
US_ALL = sorted({c for c in F.US_CITIES + A.EXTRA_US + V2_US if not set(F.norm(c).split()) & _NOT_CITY})
CITY_ALL = sorted({c for c in F.WORLD_CITIES + A.EXTRA_WORLD + V2_WORLD + US_ALL
                   if not set(F.norm(c).split()) & _NOT_CITY})
PLACES_ALL = F.LANDMARKS + A.CLINICS + V2_PLACES
PRODUCTS_ALL = F.PRODUCTS + A.AIDS + V2_PRODUCTS
CARDS_ALL = F.CARD_TYPES + A.CARD_EXTRA + V2_CARDS
NEIGHBORHOODS_ALL = F.NEIGHBORHOODS + A.NEIGHBORHOOD_EXTRA + V2_NEIGHBORHOODS
SPECIALTIES_ALL = A.SPECIALTIES + V2_SPECIALTIES
BILLS_ALL = sorted(set(F.BILL_TYPES + A.BILL_TYPES_A))
TIMES = [T._clock(m) for m in range(6 * 60, 21 * 60, 5)]            # 5-minute grid, 6:00 AM .. 8:55 PM
TIME_IDX = {t: i for i, t in enumerate(TIMES)}

CONTEXTS = [  # (text, mobility aid named, limits walking) -- new lines; none is used by the FDB-Access test
    ("gets around in a manual wheelchair", "wheelchair", True),
    ("has been a wheelchair user for many years", "wheelchair", True),
    ("looks after their father, who is in a wheelchair", "wheelchair", True),
    ("is on a walker while a broken ankle heals", "walker", True),
    ("leans on a walker around the house", "walker", True),
    ("helps their grandmother, who gets about with a walker", "walker", True),
    ("has stiff fingers from rheumatoid arthritis", None, False),
    ("lives with chronic fatigue and has to pace themselves", None, True),
    ("has a tremor that makes touchscreens fiddly", None, False),
    ("is hard of hearing and finds phone menus difficult", None, False),
    ("cannot stand for long because of a bad hip", None, True),
    ("is recovering from shoulder surgery and has one arm in a sling", None, False),
    ("has trouble with stairs since a fall last winter", None, True),
    ("has poor eyesight and finds small print hard to read", None, False),
    ("gets short of breath easily because of a lung condition", None, True),
    ("has nerve pain in their feet and cannot go far", None, True),
    ("is the main carer for their husband, who has dementia", None, False),
    ("has cerebral palsy and prefers speaking to typing", None, False),
    ("wears a prosthetic leg and tires on long distances", None, True),
    ("had a brain injury and finds busy screens confusing", None, False),
    ("is blind and uses a screen reader", None, False),
    ("has long covid and runs out of energy quickly", None, True),
    ("has a spinal condition and cannot sit for long", None, False),
    ("is recovering from a heart operation and must take things slowly", None, True),
]
UNSUPPORTED = {
    "travel_identity": ["arrange a taxi from the airport", "order a vegetarian meal for the flight",
                        "print the boarding pass", "check the weather at the destination", "book an airport shuttle",
                        "request an aisle seat", "find out the baggage allowance", "renew their travel insurance"],
    "finance_billing": ["freeze the card for a week", "order a new checkbook", "email last month's statement",
                        "open a second savings account", "report a lost card", "change the card's PIN",
                        "set a monthly spending limit", "cancel a subscription charge"],
    "housing_location": ["email the listing to a friend", "book a moving truck", "ask the landlord about parking",
                         "get a quote for renters insurance", "save the search for later",
                         "contact the building manager", "check the school district", "measure the doorway width"],
    "ecommerce_support": ["write to the seller about a missing part", "return the old one for store credit",
                          "sign up for restock alerts", "extend the warranty", "add a gift note",
                          "merge two orders into one shipment", "get an invoice with the tax shown",
                          "complain about the courier"],
    "health_care": ["fax their records to the new clinic", "ask the nurse to call back", "get a referral letter",
                    "translate the discharge notes", "request an itemized bill", "change the doctor on file",
                    "order a new insurance card", "find out the clinic's parking fee"],
    "mobility_home": ["rent a hospital bed for a month", "order a spare battery by mail", "have groceries dropped off",
                      "book a cleaner for the house", "get the driver's phone number", "put a hold on their mail",
                      "lend them a commode for the weekend", "fit a key safe by the door"],
}
OPENERS = ["", "", "", "", "So", "Okay", "Hi", "Hey", "Um", "Alright", "Right, so", "Yeah, so", "Well", "Oh, hi", "Hello",
           "Uh", "Okay, so", "Quick thing", "Sorry to bother you", "Good morning", "Listen", "Hi there", "One thing"]
REGISTERS = ["brisk and to the point", "chatty, with a little extra talk around the request", "polite and a bit formal",
             "tired and slow, thinking out loud", "in a hurry", "friendly and relaxed", "plain and matter-of-fact",
             "slightly unsure, checking details as they go"]
FEATURE_DEF = {
    "FILLER": "several filler words spread through the turn (um, uh, like, I mean, you know)",
    "PAUSE": "a pause written as '...' in the middle of a sentence, just before one of the important details",
    "HESITATION": "one moment of searching for a detail before saying it (for example 'hang on', 'let me look', "
                  "'what was it', 'one second')",
    "FALSE_START": "a false start at the very beginning of the turn: before any of the actions, the speaker begins "
                   "a different request without any specific detail, drops it ('never mind', 'forget that', "
                   "'scratch that'), and only then makes the real request",
}
# Style examples written for this project (no benchmark script). Their values are blocked everywhere (EXAMPLE_VALUES).
EXAMPLES = [
    "Hi, can you check where my package is? The order number is K-4-0-2-B.",
    "So, um, I'm trying to work out what 640 Canadian dollars comes to in, like, euros. Could you look that up?",
    "I need a ride from home to... the Harborview eye clinic, on October 19th at 10:40 AM. I use a walker, by the way.",
    "Could you refill my prescription? The number is, hang on, let me look at the bottle... 7-7-1-3-0-5, and it's at "
    "my usual pharmacy, store P-H-9-0-6. I'll pick it up myself.",
    "I wanted to ask about my last statement, oh, never mind that. What I actually need is to move my phone bill "
    "autopay over to my savings account.",
    "Please look up flights to Riverton on April 27th... sorry, no, I meant April 29th.",
    "Can you find a pharmacy near Riverton, and then book me an accessible ride to the closest one for May 6th at "
    "1:20 PM? Pick me up at 88 Garnet Street. I'm in a wheelchair.",
    "Okay, a few things. Small screens are hard for me, so I'd rather just say it. Check on insurance claim "
    "Q-D-5-5-1-7, then set up a nursing visit at home for January 14th at 9:10 AM, and, uh, find me a kidney doctor "
    "in Fairhope.",
    "Search for a bath pillow under 35 dollars and put the first one you find in my cart. Oh, and could you also get "
    "a paper catalog sent to me?",
    "My bed lift has stopped working, it just clicks. The serial number on the sticker is H-R-2-2-0-9. Can someone "
    "come and fix it?",
    "I'm looking for a 2 bedroom place in Riverton for under 1640 a month... and can you tell me how long the bus "
    "ride is from the first one you find to the Elmwood library?",
    "Benefits on the copper card, please.",
    "Hello, I need to change my passport number. The new one is, um, P-3-3-0-8-1.",
    "Yeah, so my daughter's flying out to see me. Book the ticket for Marguerite Oduya, and after that, what's the "
    "exchange rate on 90 pounds to US dollars?",
]
EXAMPLE_VALUES = {
    "code": ["K402B", "771305", "PH906", "QD5517", "HR2209", "P33081"], "city": ["Riverton", "Fairhope"],
    "address": ["the Harborview eye clinic", "88 Garnet Street", "the Elmwood library"], "street": ["Garnet"],
    "date": ["October 19", "April 27", "April 29", "May 6", "January 14"], "time": ["10:40 AM", "1:20 PM", "9:10 AM"],
    "money": [640, 35, 1640, 90], "product": ["bath pillow"], "card": ["copper"], "specialty": ["kidney doctor"],
    "device": ["bed lift"], "name": ["Marguerite Oduya"],
}
GEN_SYSTEM_PROMPT = (
    "You write what a person says to a voice assistant, as ONE spoken turn that a voice actor will read aloud. The "
    "speaker is an ordinary person talking casually and unrehearsed: short clauses, everyday words, now and then a "
    "filler (um, uh, well, so, I mean, you know) and pauses written as '...'. In that one turn they ask the assistant "
    "to do one or more things and give the details the assistant needs. Hesitations, false starts and "
    "self-corrections appear only when the instructions ask for them.\n"
    "Rules:\n"
    "- Write numbers as digits without commas (1250, not 'one thousand two hundred fifty' or '1,250'); small "
    "quantities and bedroom counts may be digits or words.\n"
    "- Write dates as month name plus ordinal day (for example 'May 9th'), never with a year.\n"
    "- Write clock times exactly as given, like '9:30 AM' or '2:05 PM'.\n"
    "- Say every ID, order number, item number, document number, prescription number, claim number, serial number, "
    "store number, provider number or ZIP code character by character with hyphens, exactly as given (for example "
    "'Q-7-4-K').\n"
    "- Mention every given value exactly as given. Mention no other specific value: no other city, name, code, date, "
    "time, price, amount or address.\n"
    "- When a user context is given (for example a disability or a mobility need), mention it at most once, plainly "
    "and respectfully, the way the speaker would say it about themselves. It never adds a request and it is not "
    "given as the reason for an unrelated request.\n"
    "- Never name tools or functions, and never write stage directions or brackets.\n"
    "Return JSON only."
)


# ----------------------------------------------------------------------------- structures
def signature(calls: list[dict]) -> tuple:
    return tuple((c["function"], tuple(sorted(c["args"] if "args" in c else c["keys"]))) for c in calls)


def fseq(calls: list[dict]) -> tuple:
    return tuple(c["function"] for c in calls)


def sig_str(sig: tuple) -> str:
    return " > ".join(f"{fn}({','.join(keys)})" for fn, keys in sig)


def test_structures(paths: dict) -> dict:
    """{'signatures': {name: Counter}, 'sequences': {name: Counter}} over the ITEMS of each test manifest."""
    from hbf.common.schema import read_manifest
    out = {"signatures": {}, "sequences": {}, "items": {}}
    for name, p in paths.items():
        items = {}
        for r in read_manifest(REPO / p):
            items.setdefault(r["item_id"], r)
        out["items"][name] = items
        out["signatures"][name] = Counter(signature(r["reference"]) for r in items.values())
        out["sequences"][name] = Counter(fseq(r["reference"]) for r in items.values())
    return out


def blocklist(cfg) -> dict:
    ts = test_structures(cfg["test_manifests"])
    sigs = {s for c in ts["signatures"].values() for s in c if len(s) > 1}
    seqs = {s for c in ts["sequences"].values() for s in c if len(s) > 1}
    return {"signatures": sigs, "sequences": seqs, "level": cfg["block_level"]}


def is_blocked_structure(calls: list[dict], block: dict) -> bool:
    if len(calls) < 2:
        return False
    if block["level"] == "function_sequence":
        return fseq(calls) in block["sequences"]
    return signature(calls) in block["signatures"]


def sample_skeleton(rng: random.Random, tool_set: str, g: dict, block: dict) -> dict:
    """One skeleton from the grammar. tool_set 'fdb12': only the 12 FDB-v3 tools; 'access20': >= 1 new tool."""
    pool = OLD if tool_set == "fdb12" else T.TOOL_NAMES
    for _ in range(10000):
        n = rng.choices([1, 2, 3], weights=g["n_calls"])[0]
        calls: list[dict] = []
        forced: dict[int, tuple] = {}
        if n >= 2 and rng.random() < g["p_chain_skeleton"]:      # a skeleton built around one producer -> consumer chain
            edges = [e for e in CHAINS if e[0] in pool and e[1] in pool]
            if tool_set == "access20":
                edges = [e for e in edges if e[0] in NEW or e[1] in NEW]
            e = rng.choice(edges)
            a, b = sorted(rng.sample(range(n), 2))
            forced = {a: ("producer", e, a), b: ("consumer", e, a)}
        for i in range(n):
            count = Counter(c["function"] for c in calls)
            chain = None
            if i in forced:
                role, e, k = forced[i]
                if role == "consumer":
                    chain = (k, e[1], e[2], e[3])
            elif i and rng.random() < g["p_chain"]:
                opts = []
                for prod, cons, arg, paths in CHAINS:
                    ks = [k for k, c in enumerate(calls) if c["function"] == prod]
                    if not ks or cons not in pool or count[cons] >= 1:
                        continue
                    k = ks[-1]
                    if any(c["function"] == cons and arg in c["dynamic"] for c in calls):
                        continue
                    opts.append((k, cons, arg, paths))
                if opts:
                    chain = rng.choice(opts)
            if chain:
                k, fn, arg, paths = chain
                dyn = {arg: f"$RESULT_{k}.{rng.choice(paths)}"}
            elif i in forced:
                fn, dyn = forced[i][1][0], {}
            else:
                cand = [t for t in pool if count[t] < 2]
                if i and rng.random() < g["p_same_domain"]:
                    same = [t for t in cand if DOMAIN[t] == DOMAIN[calls[-1]["function"]]]
                    cand = same or cand
                w = [(g["w_new_tool"] if (t in NEW and tool_set == "access20") else 1.0)
                     * (g["w_repeat"] if count[t] else 1.0) for t in cand]
                fn, dyn = rng.choices(cand, weights=w)[0], {}
            keys = list(REQUIRED[fn])
            if fn == "find_pharmacy":
                keys = ["city"] if rng.random() < g["p_pharmacy_city"] else ["zip"]
            if fn == "search_products" and rng.random() < g["p_max_price"]:
                keys.append("max_price")
            for (tool, arg), _default in OPT_DEFAULT.items():
                if tool == fn and rng.random() >= g["p_omit_default"]:
                    keys.append(arg)
            fname = None
            if fn == "update_search_filter":
                prev = {c["filter_name"] for c in calls if c["function"] == fn}
                fname = rng.choice([f for f in F.FILTER_SPOKEN if f not in prev])
            calls.append({"function": fn, "keys": keys, "dynamic": dyn, "link": {}, "force": {}, "filter_name": fname})
        if tool_set == "access20" and not any(c["function"] in NEW for c in calls):
            continue
        # one consumer per (tool, argument, result): no "add it to the cart, and add one more" duplicates
        cons = [(c["function"], tuple(sorted(c["dynamic"].items()))) for c in calls if c["dynamic"]]
        if len(cons) != len(set(cons)):
            continue
        if is_blocked_structure(calls, block):
            continue
        # semantic links between calls
        for i, c in enumerate(calls):
            fn = c["function"]
            if fn == "track_order" and "order_id" in c["dynamic"]:      # needs a delivery refill
                src = calls[int(re.match(r"\$RESULT_(\d+)", c["dynamic"]["order_id"]).group(1))]
                if "fulfilment" not in src["keys"]:
                    src["keys"].append("fulfilment")
                src["force"]["fulfilment"] = "delivery"
            if fn == "book_accessible_ride":
                appt = [k for k, x in enumerate(calls[:i]) if x["function"] == "book_medical_appointment"]
                if appt and "providers" in c["dynamic"].get("dropoff_address", ""):
                    c["link"].update(date=("copy", appt[-1], "date"), time=("before", appt[-1]))
                    calls[appt[-1]]["force"]["visit_type"] = "in_person"
                rides = [k for k, x in enumerate(calls[:i]) if x["function"] == fn]
                if rides and not c["dynamic"] and not calls[rides[0]]["dynamic"] and not c["link"] \
                        and rng.random() < g["p_return_ride"]:
                    k = rides[0]
                    c["link"].update(pickup_address=("copy", k, "dropoff_address"),
                                     dropoff_address=("copy", k, "pickup_address"), date=("copy", k, "date"),
                                     time=("after", k))
                    if ("mobility_aid" in c["keys"]) != ("mobility_aid" in calls[k]["keys"]):
                        c["keys"] = [x for x in c["keys"] if x != "mobility_aid"] + (
                            ["mobility_aid"] if "mobility_aid" in calls[k]["keys"] else [])
                    if "mobility_aid" in c["keys"]:
                        c["link"]["mobility_aid"] = ("copy", k, "mobility_aid")
        if is_blocked_structure(calls, block):
            continue
        # self-correction: one (sometimes two) stated argument(s) of one call
        rollback = []
        if rng.random() < g["p_self_correction"]:
            opts = []
            for ci, c in enumerate(calls):
                ks = [k for k in c["keys"] if k not in c["dynamic"] and k not in c["link"] and k not in c["force"]
                      and k not in ("filter_name", "device_type", "issue")
                      and not (c["filter_name"] == "pets_allowed" and k == "value")]
                # a value another call copies or is timed against is not corrected
                used_by = {ln[2] if ln[0] == "copy" else "time"
                           for x in calls for ln in x["link"].values() if ln[1] == ci}
                ks = [k for k in ks if k not in used_by]
                if ks:
                    opts.append((ci, ks))
            if opts:
                ci, ks = rng.choice(opts)
                rng.shuffle(ks)
                rollback = [(ci, k) for k in ks[: (2 if rng.random() < g["p_second_correction"] else 1)]]
        feats = [f for f in ("FILLER", "PAUSE", "HESITATION", "FALSE_START") if rng.random() < g["p_feature"][f]]
        unsupported = rng.random() < g["p_unsupported"]
        return {"calls": calls, "rollback": rollback, "features": feats, "unsupported": unsupported,
                "difficulty": difficulty_of(n, bool(rollback), unsupported, feats, any(c["dynamic"] for c in calls)),
                "domain": DOMAIN[calls[0]["function"]], "tool_set": tool_set}
    raise RuntimeError("no skeleton")


def difficulty_of(n_calls: int, self_correction: bool, unsupported: bool, feats: list, chained: bool) -> str:
    """Difficulty from the structure: one point per extra call, for a self-correction, an unsupported side request,
    two or more disfluency features, and a $RESULT chain. 0 = easy, 1 = medium, 2+ = hard."""
    points = (n_calls - 1) + bool(self_correction) + bool(unsupported) + (len(feats) >= 2) + bool(chained)
    return "easy" if points == 0 else "medium" if points == 1 else "hard"


# ----------------------------------------------------------------------------- value classes and the 4-way partition
def vclass(fn: str, k: str, args: dict) -> str | None:
    return "code" if k == "provider_id" else A.vclass(fn, k, args)


class Partition4:
    """FDB-v3 test / FDB-Access test / dev / train, per value class.

    blocked = FDB-v3 values (hbf.trainsets.fdb_access.Partition), every value the FDB-Access test uses, the whole pool that
    was reserved for it (the old sha256 test rule) and its fresh pools, and the values of this module's style examples.
    dev = not blocked and sha256(salt, class, key) < dev_frac[class]; train = not blocked and not dev.
    """

    def __init__(self, base: A.Partition, access_test: list[dict], salt: str, dev_frac: dict):
        self.base, self.salt, self.dev_frac = base, salt, dev_frac
        self.block_values = base.block_values
        self.test_used = A.manifest_values(access_test)
        fresh = defaultdict(set)
        for cls, vals in AV2.FRESH.items():
            fresh[cls] |= {A.vkey(cls, v) for v in vals}
        fresh["device"] |= {A.vkey("device", d) for d in AV2.FRESH_DEVICES}
        fresh["issue"] |= {A.vkey("issue", i) for iss in AV2.FRESH_DEVICES.values() for i in iss}
        fresh["name_token"] |= {F.norm(t) for t in AV2.FRESH_FIRST + AV2.FRESH_LAST}
        for cls, vals in EXAMPLE_VALUES.items():
            fresh[cls] |= {A.vkey(cls, v) for v in vals}
        fresh["name_token"] |= {t for v in EXAMPLE_VALUES["name"] for t in F.norm(v).split()}
        self.fresh = fresh
        self._ok: dict = {}

    def _tok_blocked(self, t: str) -> bool:
        return (t in self.base.blocked["name_token"] or t in self.test_used["name_token"]
                or t in self.fresh["name_token"] or self.base._tok_test(t))

    def blocked(self, cls: str, v) -> bool:
        k = A.vkey(cls, v)
        if k.startswith("closed:"):
            return False
        if cls == "name":
            return any(self._tok_blocked(t) for t in F.norm(v).split())
        if self.base.is_blocked(cls, v) or k in self.test_used[cls] or k in self.fresh[cls] \
                or (cls == "street" and F.norm(v) in self.test_used["street"]):
            return True
        if cls == "issue" and v in ISSUE_DEVICE_ALL:
            return self.blocked("device", ISSUE_DEVICE_ALL[v])
        if cls == "address" and re.match(r"\d+ ", str(v)):
            return self.blocked("street", str(v).split()[1])
        return self.base.is_test(cls, v)

    def _h(self, cls, key) -> bool:
        return A._h01(self.salt, cls, key) < self.dev_frac.get(cls, self.dev_frac["default"])

    def is_dev(self, cls: str, v) -> bool:
        if cls == "issue" and v in ISSUE_DEVICE_ALL:
            return self.is_dev("device", ISSUE_DEVICE_ALL[v])
        if cls == "address" and re.match(r"\d+ ", str(v)):
            return self.is_dev("street", str(v).split()[1])
        return self._h(cls, A.vkey(cls, v))

    def ok(self, split: str, cls, v) -> bool:
        key = (split, cls, json.dumps(v))
        if key not in self._ok:
            self._ok[key] = self._ok_uncached(split, cls, v)
        return self._ok[key]

    def _ok_uncached(self, split: str, cls, v) -> bool:
        if cls is None or A.vkey(cls, v).startswith("closed:"):
            return True
        if self.blocked(cls, v):
            return False
        if cls == "name":
            d = [self._h("name_token", t) for t in F.norm(v).split()]
            return all(d) if split == "dev" else not any(d)
        return self.is_dev(cls, v) == (split == "dev")

    def lines(self, split: str, kind: str, pool: list[str]) -> list[str]:
        """Contexts and side requests: the dev_frac[kind] share of `pool` with the lowest sha256 goes to dev (at least
        one line), the rest to train."""
        ranked = sorted(pool, key=lambda x: A._h01(self.salt, kind, F.norm(x)))
        k = max(1, round(self.dev_frac.get(kind, self.dev_frac["default"]) * len(ranked)))
        return ranked[:k] if split == "dev" else ranked[k:]


class Sampler(A.Sampler):
    def code(self, kind: str, doc_type=None) -> str:
        if kind != "provider_id":
            return super().code(kind, doc_type)
        for _ in range(5000):
            v = "DR" + "".join(self.rng.choice("0123456789") for _ in range(4))
            if self.ok("code", v):
                return v
        raise RuntimeError(kind)

    def name(self) -> str:
        firsts = [f for f in FIRST_ALL if self.ok("name", f)]
        lasts = [x for x in LAST_ALL if self.ok("name", x)]
        f = self.rng.choice(firsts)
        return f if self.rng.random() < 0.2 else f"{f} {self.rng.choice(lasts)}"

    def street_address(self) -> str:
        r = self.rng
        streets = [s for s in STREETS_ALL if self.ok("street", s)]
        for _ in range(1000):
            n = r.choice([r.randint(10, 99), r.randint(100, 999), r.randint(1000, 9999)])
            v = f"{n} {r.choice(streets)} {r.choice(F.SUFFIXES)}"
            if self.ok("address", v):
                return v
        raise RuntimeError("address")

    def time(self, after=None, before=None) -> str:
        cand = [t for t in TIMES if self.ok("time", t)
                and (after is None or 6 <= TIME_IDX[t] - TIME_IDX[after] <= 48)
                and (before is None or 6 <= TIME_IDX[before] - TIME_IDX[t] <= 18)]
        if not cand:
            raise RuntimeError("time")
        return self.rng.choice(cand)

    def value(self, fn: str, key: str, ctx: dict, family: str = "B"):
        r = self.rng
        if key == "destination":
            return self.pick("city", CITY_ALL)
        if key == "city":
            return self.pick("city", US_ALL)
        if key == "card_type":
            return self.pick("card", CARDS_ALL)
        if key == "bill_type":
            return r.choice([b for b in BILLS_ALL if b not in ctx.get("bills_used", ())])
        if key in ("origin_address", "pickup_address"):
            x = r.random()
            return r.choice(A.HOMES) if x < 0.4 else self.street_address() if x < 0.75 else self.pick("address", PLACES_ALL)
        if key in ("destination_address", "dropoff_address"):
            return self.pick("address", PLACES_ALL) if r.random() < 0.6 else self.street_address()
        if key == "query":
            return self.pick("product", PRODUCTS_ALL)
        if key == "value" and ctx.get("filter_name") == "neighborhood":
            return self.pick("neighborhood", NEIGHBORHOODS_ALL)
        if key == "specialty":
            return self.pick("specialty", SPECIALTIES_ALL)
        if key == "device_type":
            return self.pick("device", list(DEVICES_ALL))
        if key == "issue":
            return self.pick("issue", DEVICES_ALL[ctx["device_type"]])
        if key == "quantity":
            return r.choice([1, 1, 2, 2, 3, 4, 5, 6])
        if key == "provider_id":
            return self.code("provider_id")
        if key == "max_price" and fn == "search_products":
            return self.money(10, 250, (25, 10, 5))
        return super().value(fn, key, ctx, family)


# ----------------------------------------------------------------------------- plans
def pick_line(pool: list[str], allowed: list[str], rng: random.Random) -> str | None:
    cand = [x for x in pool if x in allowed]
    return rng.choice(cand) if cand else None


def pick_context(calls: list[dict], part: Partition4, split: str, rng: random.Random) -> str | None:
    aids = {c["args"].get("mobility_aid", "none") for c in calls if c["function"] == "book_accessible_ride"}
    walk = any(c["function"] == "calculate_commute" and c["args"].get("mode", "driving") in ("walking", "biking")
               for c in calls)
    cand = []
    for text, aid, limits in CONTEXTS:
        if (walk and limits) or (aids and aid is not None and aid not in aids) or ("none" in aids and aid is not None):
            continue
        cand.append(text)
    return pick_line(cand, part.lines(split, "context", [c[0] for c in CONTEXTS]), rng)


def make_plan(idx: int, sk: dict, split: str, rng: random.Random, part: Partition4, g: dict, test_lines: set) -> dict:
    smp = Sampler(rng, part, split)
    calls, used = [], set()
    for ci, c in enumerate(sk["calls"]):
        fn, args = c["function"], {}
        ctx = {"filter_name": c["filter_name"],
               "bills_used": {a["args"]["bill_type"] for a in calls if a["function"] == "modify_autopay"}}
        if fn == "update_identity_doc":
            prev = {a["args"]["doc_type"] for a in calls if a["function"] == fn}
            ctx["doc_type"] = rng.choice([d for d in F.DOC_TYPES if d not in prev])
        if fn == "get_exchange_rate":
            fr, to = rng.sample(list(F.CURRENCIES), 2)
            ctx.update(from_currency=fr, to_currency=to)
        for k in c["keys"]:
            if k in c["dynamic"]:
                args[k] = c["dynamic"][k]
                continue
            link = c["link"].get(k)
            if link:
                if link[0] == "copy":
                    if link[2] not in calls[link[1]]["args"]:
                        continue
                    args[k] = calls[link[1]]["args"][link[2]]
                else:
                    ref = calls[link[1]]["args"]["time"]
                    args[k] = smp.time(after=ref) if link[0] == "after" else smp.time(before=ref)
                continue
            if k in c["force"]:
                args[k] = c["force"][k]
                continue
            for _ in range(60):
                if k in ("doc_type", "from_currency", "to_currency"):
                    v = ctx[k]
                else:
                    v = smp.value(fn, k, dict(ctx, device_type=args.get("device_type")))
                if (fn, k, json.dumps(v)) not in used or vclass(fn, k, args) is None:
                    break
            used.add((fn, k, json.dumps(v)))
            args[k] = v
        if fn == "update_search_filter":
            args = {"filter_name": args["filter_name"], "value": args["value"]}
        calls.append({"function": fn, "args": args})
    original, corrected, rollback = {}, {}, []
    for ci, k in sk["rollback"]:
        fn, cur = calls[ci]["function"], calls[ci]["args"][k]
        a = calls[ci]["args"]
        ctx = {"filter_name": a.get("filter_name"), "doc_type": a.get("doc_type"), "device_type": a.get("device_type"),
               "bills_used": {x["args"]["bill_type"] for x in calls if x["function"] == "modify_autopay"}}
        o = cur
        for _ in range(200):
            if k in ("from_currency", "to_currency"):
                o = rng.choice([x for x in F.CURRENCIES if x not in (a["from_currency"], a["to_currency"])])
            elif k == "doc_type":
                o = rng.choice([d for d in F.DOC_TYPES if d != cur])
            elif k == "visit_type":
                o = "telehealth" if cur == "in_person" else "in_person"
            elif k == "fulfilment":
                o = "delivery" if cur == "pickup" else "pickup"
            elif k == "mobility_aid":
                o = {"wheelchair": "walker", "walker": "wheelchair", "none": "none"}[cur]
            elif k == "service":
                o = rng.choice([s for s in T.SERVICES if s != cur])
            elif k == "source_account":
                o = "savings" if cur == "checking" else "checking"
            elif k == "mode":
                o = rng.choice([m for m in F.MODES if m != cur])
            else:
                o = smp.value(fn, k, ctx)
            if o != cur and not (isinstance(o, str) and o in A.HOMES):
                break
        if o == cur:
            continue                      # e.g. mobility_aid "none" has nothing to correct from
        rollback.append({"call": ci, "arg": k, "original": o, "corrected": cur})
        original[k], corrected[k] = o, cur
    n_vals = sum(1 for c in calls for v in c["args"].values() if not str(v).startswith("$RESULT"))
    feats = list(sk["features"])
    unsupported = None
    if sk["unsupported"]:
        pool = [x for x in UNSUPPORTED[sk["domain"]] if x not in test_lines]
        unsupported = pick_line(pool, part.lines(split, "unsupported", pool), rng)
    context = pick_context(calls, part, split, rng) if rng.random() < g["p_context"] else None
    s = g["style"]
    prefix = SOURCES[split][2]
    return {"idx": idx, "item_id": f"{prefix}-{DSHORT[sk['domain']]}-{idx:05d}", "split": split,
            "tool_set": sk["tool_set"], "domain": sk["domain"],
            "domains": sorted({DOMAIN[c["function"]] for c in calls}),
            "difficulty": difficulty_of(len(calls), bool(rollback), bool(unsupported), feats,
                                        any(str(v).startswith("$RESULT") for c in calls for v in c["args"].values())),
            "features": feats, "self_correction": bool(rollback), "rollback": rollback,
            "state_rollback_details": ({"original_param": original, "corrected_param": corrected} if rollback else None),
            "unsupported": unsupported, "calls": calls, "links": [dict(c["link"]) for c in sk["calls"]],
            "context": context, "signature": sig_str(signature(calls)),
            "opener": rng.choice(OPENERS), "register": rng.choice(REGISTERS),
            "fillers": rng.randint(*s["fillers"]) + (s["feature_extra"] if "FILLER" in feats else 0),
            "pauses": rng.randint(*s["pauses"]) + (s["feature_extra"] if "PAUSE" in feats else 0),
            "words": int((s["words_base"] + s["words_per_value"] * n_vals + s["words_per_feature"] * (
                len(feats) + len(rollback) + bool(unsupported) + bool(context))) * rng.uniform(0.85, 1.2))}


def build_plans(cfg: dict, part: Partition4, block: dict, split: str, tool_set: str, n: int, test_lines: set) -> list:
    out = []
    for i in range(n):
        for t in range(40):
            rng = random.Random(f"{cfg['seed']}-{split}-{tool_set}-{i}-{t}")
            try:
                sk = sample_skeleton(rng, tool_set, cfg["grammar"], block)
                out.append(make_plan(i + (0 if tool_set == "fdb12" else 50000), sk, split, rng, part, cfg["grammar"],
                                     test_lines))
                break
            except (RuntimeError, IndexError):
                continue
        else:
            raise RuntimeError((split, tool_set, i))
    return out


# ----------------------------------------------------------------------------- prompt
def describe_value(fn, k, v, args) -> str:
    if k == "provider_id":
        return f"{v} (say it as {F.spell(v)})"
    return A.describe_value(fn, k, v, args)


def describe_call(c: dict, calls: list, ci: int, link: dict) -> str:
    fn, a = c["function"], c["args"]
    d = lambda k: (A.dyn_phrase(a[k]) if str(a[k]).startswith("$RESULT") else describe_value(fn, k, a[k], a))
    earlier = {x["function"] for x in calls[:ci]}
    if fn == "search_flights":
        return f"search for flights to {d('destination')} on {d('date')}"
    if fn == "book_flight":
        return (f"book that flight for the passenger {d('passenger_name')}" if "search_flights" in earlier else
                f"book the flight they have already chosen, for the passenger {d('passenger_name')}")
    if fn == "update_identity_doc":
        return f"update their {d('doc_type')} number to {d('doc_number')}"
    if fn == "get_card_benefits":
        return f"ask what benefits come with the {d('card_type')} card"
    if fn == "get_exchange_rate":
        return f"ask how much {d('amount')} {d('from_currency')} is in {d('to_currency')}"
    if fn == "modify_autopay":
        return f"set the {d('bill_type')} bill autopay to pull from their {d('source_account')} account"
    if fn == "search_apartments":
        return (f"search for apartments in {d('city')} with {d('bedrooms')} bedroom{'s' if a['bedrooms'] != 1 else ''} "
                f"under {d('max_price')} a month")
    if fn == "calculate_commute":
        how = f"by {d('mode')} " if "mode" in a else ""
        tail = "" if "mode" in a else " (do NOT say how they travel: no walking, biking, bus, train or transit)"
        return f"ask how long the commute is {how}from {d('origin_address')} to {d('destination_address')}{tail}"
    if fn == "update_search_filter":
        f, v = a["filter_name"], a["value"]
        return {"max_price": f"update the apartment search filter so the max price is {F.money_s(v)} a month",
                "min_bedrooms": f"update the search filter so the minimum number of bedrooms is {v}",
                "pets_allowed": "update the search filter so only places that allow pets are shown",
                "neighborhood": f"update the preferred neighborhood in the search filter to {v}"}[f]
    if fn == "track_order":
        return f"track {d('order_id')}" if str(a["order_id"]).startswith("$RESULT") else f"track order {d('order_id')}"
    if fn == "search_products":
        return f"search for {d('query')}" + (f" under {d('max_price')} dollars" if "max_price" in a else
                                              " (do NOT mention a price or budget)")
    if fn == "add_to_cart":
        what = d("product_id") if str(a["product_id"]).startswith("$RESULT") else f"item {d('product_id')}"
        if "quantity" not in a:
            return f"add {what} to the cart (a single one; do NOT say a number of items)"
        return f"add {a['quantity']} of {what} to the cart" + (" (saying the quantity is optional when it is 1)"
                                                                 if a["quantity"] == 1 else "")
    if fn == "find_pharmacy":
        return f"find pharmacies near {d('city')}" if "city" in a else f"find pharmacies near ZIP code {d('zip')}"
    if fn == "refill_prescription":
        ph = d("pharmacy_id") if str(a["pharmacy_id"]).startswith("$RESULT") else \
            f"their usual pharmacy, store number {d('pharmacy_id')}"
        ful = ("; " + d("fulfilment") + (" (saying 'pick up' is optional)" if a["fulfilment"] == "pickup" else "")
               if "fulfilment" in a else " (do NOT say whether it is picked up or delivered)")
        return f"refill prescription number {d('rx_number')} at {ph}{ful}"
    if fn == "find_provider":
        return f"find a {a['specialty']} in {d('city')}"
    if fn == "book_medical_appointment":
        who = d("provider_id") if str(a["provider_id"]).startswith("$RESULT") else f"provider number {d('provider_id')}"
        vt = (", as " + d("visit_type") + (" (saying it is in person is optional)" if a["visit_type"] == "in_person" else "")
              if "visit_type" in a else " (do NOT say whether it is in person or by video)")
        return f"book an appointment with {who} on {d('date')} at {a['time']}{vt}"
    if fn == "check_claim_status":
        return f"check the status of insurance claim {d('claim_number')}"
    if fn == "book_accessible_ride":
        same = " (the same day; repeating the date is optional)" if link.get("date", ("",))[0] == "copy" else ""
        when = f"on {d('date')}{same}, picked up at {a['time']}"
        if link.get("time", ("",))[0] == "before":
            when += " (before the appointment)"
        if link.get("pickup_address"):
            return f"book a return accessible ride from where they were dropped off back to where they started, {when}"
        aid = a.get("mobility_aid")
        aid_s = {"wheelchair": "; the user rides in a wheelchair (mention the wheelchair)",
                 "walker": "; the user uses a walker (mention the walker)",
                 "none": " (do NOT mention a wheelchair or a walker)",
                 None: " (do NOT mention a wheelchair or a walker)"}[aid]
        return f"book an accessible ride from {d('pickup_address')} to {d('dropoff_address')} {when}{aid_s}"
    if fn == "schedule_home_care":
        return f"schedule a home care visit for {d('service')} on {d('date')} at {a['time']}"
    if fn == "request_equipment_repair":
        return (f"request a repair for their {a['device_type']}, serial number {d('serial_number')}; the problem: "
                f"\"{a['issue']}\" (say the problem in these words)")
    raise ValueError(fn)


def user_prompt(plan: dict, n_examples: int) -> str:
    rng = random.Random(f"ex-{plan['item_id']}")
    L = ["Examples of the spoken register (they show the manner of speaking only; do NOT reuse their wording, their "
         "openings, their situations or their values):"]
    L += [f'{i + 1}. "{ex}"' for i, ex in enumerate(rng.sample(EXAMPLES, n_examples))]
    if plan["context"]:
        L += ["", f"User context (background only, said briefly in the speaker's own words): the user "
                  f"{plan['context']}."]
    L += ["", "Write a NEW script. The user asks for these actions, in this order:"]
    L += [f"{i + 1}. {describe_call(c, plan['calls'], i, plan['links'][i])}" for i, c in enumerate(plan["calls"])]
    if plan["unsupported"]:
        L.append(f"Somewhere in the request the user also asks you to {plan['unsupported']} (something the "
                 "assistant cannot do; give it no specific values).")
    for rb in plan["rollback"]:
        c = plan["calls"][rb["call"]]
        o = describe_value(c["function"], rb["arg"], rb["original"], c["args"])
        n = describe_value(c["function"], rb["arg"], rb["corrected"], c["args"])
        L.append(f"SELF-CORRECTION in action {rb['call'] + 1}: the user first says {o} and then corrects themselves "
                 f"(for example 'no wait', 'sorry', 'actually', 'I meant') to {n}. Only the corrected value counts. "
                 "The first value comes first, and the corrected value is never said before it.")
    if plan["features"]:
        L.append("Also include: " + "; ".join(FEATURE_DEF[f] for f in plan["features"]) + ".")
    L.append(f"Manner: {plan['register']}." + (f' Begin with "{plan["opener"]}" or something close to it.'
                                               if plan["opener"] else " Begin directly, without a greeting."))
    L.append(f"Use about {plan['fillers']} filler word{'s' if plan['fillers'] != 1 else ''} and about "
             f"{plan['pauses']} pause{'s' if plan['pauses'] != 1 else ''} written as '...'. Length: about "
             f"{plan['words']} words.")
    L += ["", "Also write \"ai\": the assistant's one-sentence spoken reply saying what it will do now.",
          'Return {"user": "<script>", "ai": "<reply>"}.']
    return "\n".join(L)


# ----------------------------------------------------------------------------- validation
def schema_errors(calls: list) -> list[str]:
    errs = []
    for e in A.schema_errors(calls):
        m = re.match(r"call (\d+): (time|mode) ", e)
        if m:
            a = calls[int(m.group(1))]["args"]
            if (m.group(2) == "time" and a.get("time") in TIMES) or (m.group(2) == "mode" and "mode" not in a):
                continue
        errs.append(e)
    for i, c in enumerate(calls):
        if c["function"] == "search_apartments" and set(c["args"]) != {"city", "bedrooms", "max_price"}:
            errs.append(f"call {i}: search_apartments needs city, bedrooms and max_price")
    return errs


def find(text: str, fn: str, k: str, v) -> list[int]:
    if k == "provider_id":
        return sorted(m.start() for m in re.finditer(
            r"(?<![a-z0-9-])" + re.escape("-".join(F.compact(v))) + r"(?![a-z0-9-])", text.lower()))
    return A.find(text, fn, k, v)


ACTION_WORDS = dict(A.ACTION_WORDS, **{
    "search_flights": r"\bflight|\bfly|\bflying", "book_flight": r"\bbook|\bticket|\breserve|\bseat",
    "update_identity_doc": r"\bupdate|\bchange|\bnew\b|\bnumber|\bset\b|\bswitch|\breplace|\bput\b",
    "get_card_benefits": r"\bbenefit|\bperk|\bcard", "get_exchange_rate": r"\b(in|to|into)\b",
    "modify_autopay": r"\bauto[\s-]?pay|\bautomatic", "search_apartments": r"\bapartment|\bplace|\bflat|\brent|\bunit",
    "calculate_commute": r"\bcommute|\bhow long|\bhow far|\btake to get|\btravel time|\btrip|\bget from|\bride",
    "update_search_filter": r"\bfilter|\bsearch|\bonly\b|\bset\b|\bpreferred|\bupdate|\bchange",
    "track_order": r"\btrack|\bwhere|\bstatus|\border|\bpackage|\bdeliver", "search_products": r".",
    "add_to_cart": r"\bcart|\bbasket",
})
OMIT_FORBID = {
    "mode": r"\b(walk|walking|on foot|bike|biking|bicycle|cycling|bus|train|subway|transit|public transport\w*)\b",
    "fulfilment": A.ENUM_FIND["fulfilment"]["delivery"],
    "visit_type": A.ENUM_FIND["visit_type"]["telehealth"],
}


def script_errors(text: str, plan: dict, phrases: list) -> list[str]:
    errs = []
    if not 25 <= len(text) <= 1400:
        errs.append(f"length {len(text)}")
    if re.search(r"\$RESULT|[{}\[\]<>]|\bUser:|\bAssistant:|\(|\*", text):
        errs.append("markup or stage direction in script")
    low, lt = F.norm(text), text.lower()
    rb_keys = {(rb["call"], rb["arg"]) for rb in plan["rollback"]}
    links = plan["links"]
    bare = lt                                          # the text without the plan's own stated string values
    for c in plan["calls"]:
        for v in c["args"].values():
            if isinstance(v, str) and not v.startswith("$RESULT") and len(v) > 3:
                bare = bare.replace(re.sub(r"^(the|my) ", "", v.lower()), " ")
    money_stated = any(vclass(c["function"], k, c["args"]) == "money" for c in plan["calls"] for k in c["args"])
    for ci, c in enumerate(plan["calls"]):
        fn, a = c["function"], c["args"]
        for k, v in a.items():
            if isinstance(v, str) and v.startswith("$RESULT"):
                continue
            if k in links[ci] and links[ci][k][0] == "copy":
                continue                               # stated in the call it is copied from
            if (fn, k) in OPT_DEFAULT and OPT_DEFAULT[(fn, k)] == v and (ci, k) not in rb_keys:
                continue                               # a default value may stay unsaid
            if not find(text, fn, k, v):
                errs.append(f"{fn}.{k}={v!r} not stated")
        if not re.search(ACTION_WORDS[fn], low):
            errs.append(f"{fn}: the action is not named")
        if fn == "refill_prescription" and not str(a["pharmacy_id"]).startswith("$RESULT") and \
                not re.search(r"\b(pharmacy|store|drugstore)\b", low):
            errs.append("stated pharmacy_id without the word pharmacy/store")
        for k in ("fulfilment", "visit_type"):         # the other closed option must not be said
            if k in a and (ci, k) not in rb_keys:
                if any(re.search(p, lt) for val, p in A.ENUM_FIND[k].items() if val != a[k]):
                    errs.append(f"{fn}.{k}: the other option is mentioned")
        for (tool, k), _d in OPT_DEFAULT.items():      # an omitted optional argument: no non-default value said
            if tool == fn and k not in a and k in OMIT_FORBID and re.search(OMIT_FORBID[k], bare):
                if not (k == "mode" and any(x["args"].get("mode", "driving") != "driving" for x in plan["calls"])):
                    errs.append(f"{fn}.{k} is omitted but a non-default option is mentioned")
        if fn == "search_products" and "max_price" not in a and not money_stated and \
                re.search(r"\$|\bdollars?\b|\bbudget\b|\bunder \d|\bbucks\b", lt):
            errs.append("search_products.max_price is omitted but a price is mentioned")
    rides = [(ci, c) for ci, c in enumerate(plan["calls"]) if c["function"] == "book_accessible_ride"]
    if rides and not any((ci, "mobility_aid") in rb_keys for ci, _ in rides):
        aids = {c["args"].get("mobility_aid", "none") for _, c in rides}
        for aid in ("wheelchair", "walker"):
            if aid not in aids and re.search(A.ENUM_FIND["mobility_aid"][aid], lt):
                errs.append(f"mobility aid {aid} mentioned but the ride is for {sorted(aids)}")
    for rb in plan["rollback"]:
        fn = plan["calls"][rb["call"]]["function"]
        po, pc = find(text, fn, rb["arg"], rb["original"]), find(text, fn, rb["arg"], rb["corrected"])
        if not po:
            errs.append(f"self-correction original {rb['arg']}={rb['original']!r} not stated")
        elif not pc or po[0] > pc[0]:
            errs.append(f"self-correction order wrong for {rb['arg']}")
    if "FALSE_START" in plan.get("features", ()):     # the dropped request comes before every stated value
        fs = FS_RE.search(lt)
        first = min((pos[0] for c in plan["calls"] for k, v in c["args"].items()
                     if not str(v).startswith("$RESULT") and (pos := find(text, c["function"], k, v))), default=None)
        if not fs:
            errs.append("false start: no 'never mind' / 'forget that' / 'scratch that'")
        elif first is not None and fs.start() > first:
            errs.append("false start after a stated value")
    for pat, label in phrases:
        if re.search(pat, low if not pat.startswith("(?<![a-z0-9-])") else lt):
            errs.append(f"blocked value in script: {label}")
    return errs


FS_RE = re.compile(r"never ?mind|forget (that|it|about that)|scratch that|skip that|disregard that|let me start over",
                   re.I)


def plan_values(plan: dict):
    for c in plan["calls"]:
        for k, v in c["args"].items():
            if isinstance(v, str) and v.startswith("$RESULT"):
                continue
            cls = vclass(c["function"], k, c["args"])
            if cls:
                yield cls, v, f"{c['function']}.{k}"
    for rb in plan["rollback"]:
        c = plan["calls"][rb["call"]]
        cls = vclass(c["function"], rb["arg"], c["args"])
        if cls:
            yield cls, rb["original"], f"self-correction original {rb['arg']}"


def value_errors(plan: dict, part: Partition4) -> list[str]:
    errs = F.value_errors(plan, part.block_values)
    for cls, v, where in plan_values(plan):
        if not part.ok(plan["split"], cls, v):
            errs.append(f"{where}={v!r} is not in the {plan['split']} partition of {cls}")
    return errs


def value_phrases(plans: list[dict]) -> list[tuple[str, str]]:
    out = set()
    for p in plans:
        for cls, v, _ in plan_values(p):
            if cls == "code":
                out.add((r"(?<![a-z0-9-])" + re.escape("-".join(F.compact(v))) + r"(?![a-z0-9-])", f"code {v}"))
            elif cls in ("city", "product", "specialty", "device", "name"):
                out.add((r"\b" + re.escape(F.norm(v)) + r"\b", f"{cls} {v}"))
            elif cls == "date":
                m, d = str(v).split()
                out.add((rf"\b{m.lower()} {d}(st|nd|rd|th)?\b", f"date {v}"))
            elif cls == "address" and not A.vkey(cls, v).startswith("closed:"):
                if re.fullmatch(r"(the|my) [a-z' -]+", str(v)):
                    continue        # a generic place ("the pharmacy"): the value stays partitioned, the word stays free
                out.add((r"\b" + re.escape(re.sub(r"^(the|my) ", "", F.norm(v))) + r"\b", f"address {v}"))
    return sorted(out)


def record_plans(recs: list[dict]) -> list[dict]:
    """Manifest records -> minimal plans (calls + self-correction originals) for value_phrases / plan_values."""
    out = []
    for r in recs:
        rb = (r["meta"].get("state_rollback_details") or {}).get("original_param", {})
        rbl = [{"call": next((i for i, c in enumerate(r["reference"]) if k in c["args"]), 0), "arg": k, "original": v,
                "corrected": None} for k, v in rb.items()]
        out.append({"calls": r["reference"], "rollback": rbl})
    return out


def context_free(phrases: list) -> list:
    ctx = " ".join(F.norm(c[0]) for c in CONTEXTS) + " " + " ".join(
        F.norm(x) for v in UNSUPPORTED.values() for x in v)
    return [(p, lab) for p, lab in phrases if not re.search(p, ctx)]


def example_phrases() -> list:
    fake = [{"calls": [{"function": "track_order", "args": {"order_id": c}} for c in EXAMPLE_VALUES["code"]] +
                      [{"function": "find_pharmacy", "args": {"city": c}} for c in EXAMPLE_VALUES["city"]] +
                      [{"function": "book_flight", "args": {"passenger_name": n}} for n in EXAMPLE_VALUES["name"]] +
                      [{"function": "search_flights", "args": {"destination": "x", "date": d}}
                       for d in EXAMPLE_VALUES["date"]] +
                      [{"function": "search_products", "args": {"query": q}} for q in EXAMPLE_VALUES["product"]] +
                      [{"function": "calculate_commute", "args": {"origin_address": "home", "destination_address": x}}
                       for x in EXAMPLE_VALUES["address"]], "rollback": []}]
    return [p for p in value_phrases(fake) if "city x" not in p[1]]


# ----------------------------------------------------------------------------- generation
def load_cfg(path=CFG_PATH) -> dict:
    return yaml.safe_load(open(path))


def setup(cfg: dict) -> dict:
    from hbf.common.schema import read_manifest
    acfg = A.load_cfg()
    bench = F.load_bench(acfg)
    access_test = read_manifest(REPO / cfg["test_manifests"]["fdb_access_test_v2"])
    part = Partition4(A.make_partition(acfg, bench, A.load_v1(acfg)), access_test, cfg["partition_salt"],
                      cfg["dev_frac"])
    block = blocklist(cfg)
    test_lines = {r["meta"]["unsupported_request"] for r in access_test if r["meta"].get("unsupported_request")}
    plans = {}
    for split in ("dev", "train"):
        for ts in ("fdb12", "access20"):
            plans[(split, ts)] = build_plans(cfg, part, block, split, ts, cfg["n_plans"][split][ts], test_lines)
    return {"bench": bench, "access_test": access_test, "part": part, "block": block, "plans": plans}


def to_record(plan, out, gen, sims) -> dict:
    src = SOURCES[plan["split"]][0]
    meta = {
        "example_id": plan["item_id"], "domain": plan["domain"], "difficulty": plan["difficulty"],
        "disfluency_features": plan["features"] + (["SELF_CORRECTION"] if plan["self_correction"] else []),
        "num_expected_calls": len(plan["calls"]), "state_rollback_test": plan["self_correction"],
        "state_rollback_details": plan["state_rollback_details"], "unsupported_request": plan["unsupported"],
        "has_dynamic_args": any(str(v).startswith("$RESULT") for c in plan["calls"] for v in c["args"].values()),
        "expected_intent": out["ai"], "text_is_script": True,
        "skeleton_id": "g2-" + hashlib.sha256(plan["signature"].encode()).hexdigest()[:10],
        "signature": plan["signature"], "domains": plan["domains"], "generator": gen,
        "max_char_similarity_fdb_v3": round(sims["fdb_v3"][0], 4), "most_similar_fdb_v3": sims["fdb_v3"][1],
        "max_char_similarity_access_test": round(sims["access"][0], 4), "most_similar_access_test": sims["access"][1],
        "max_char_similarity_dev": (round(sims["dev"][0], 4) if sims.get("dev") else None),
        "tool_set": plan["tool_set"], "scenario_family": "A" if plan["tool_set"] == "fdb12" else "B",
        "accessibility_context": plan["context"],
        "style": {"opener": plan["opener"], "register": plan["register"], "fillers": plan["fillers"],
                  "pauses": plan["pauses"], "words": plan["words"]},
    }
    return record(plan["item_id"], src, "text", out["user"], plan["calls"], plan["split"], None, meta)


def generate(client, cfg, plans, corpora: dict, phrases: list, work: Path, tag: str) -> tuple[dict, dict]:
    g = cfg["generation"]
    sys_sha = hashlib.sha256(GEN_SYSTEM_PROMPT.encode()).hexdigest()[:16]
    log = work / f"attempts_{tag}.jsonl"
    log.write_text("")

    def one(plan, attempt):
        prompt = user_prompt(plan, cfg["n_style_examples"])
        seed = (cfg["seed"] + 1_000_003 * attempt + 7 * plan["idx"] + (0 if plan["split"] == "train" else 13)) % 2 ** 31
        try:
            r = client.chat.completions.create(
                model=cfg["llm"]["served_name"], seed=seed, temperature=g["temperature"], top_p=g["top_p"],
                max_tokens=g["max_tokens"],
                messages=[{"role": "system", "content": GEN_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                response_format={"type": "json_schema", "json_schema": {"name": "scenario", "schema": F.OUT_SCHEMA}},
                extra_body={"chat_template_kwargs": g.get("chat_template_kwargs", {})})
            out = json.loads(r.choices[0].message.content)
            out = {"user": A.clean_script(out["user"]), "ai": A.clean_script(out["ai"])}
        except Exception as e:  # noqa: BLE001 - logged and retried
            return plan, None, [f"llm error: {type(e).__name__}: {e}"[:300]], prompt, seed, None
        errs = script_errors(out["user"], plan, phrases)
        sims = {}
        for name, (corpus, both) in corpora.items():
            sims[name] = A.max_similarity(out["user"], corpus, both=both)
            if sims[name][0] >= cfg["similarity_drop"]:
                errs.append(f"near-duplicate of {name} {sims[name][1]} (ratio {sims[name][0]:.3f})")
        return plan, out, errs, prompt, seed, sims

    done, pending, stats = {}, list(plans), Counter()
    for attempt in range(cfg["attempts"]):
        if not pending:
            break
        with ThreadPoolExecutor(cfg["concurrency"]) as ex:
            res = list(ex.map(lambda p: one(p, attempt), pending))
        with open(log, "a") as f:
            for plan, out, errs, prompt, seed, sims in res:
                f.write(json.dumps({"item_id": plan["item_id"], "attempt": attempt, "seed": seed, "out": out,
                                    "errors": errs}, ensure_ascii=False) + "\n")
                for e in errs:
                    stats[re.sub(r"[=:].*", "", e)] += 1
                if not errs:
                    gen = {"model": cfg["llm"]["hf_id"], "served_name": cfg["llm"]["served_name"],
                           "prompt_version": PROMPT_VERSION, "system_prompt_sha256_16": sys_sha, "prompt": prompt,
                           "seed": seed, "attempt": attempt, "plan_seed": cfg["seed"],
                           "temperature": g["temperature"], "top_p": g["top_p"], "thinking": False}
                    done[plan["item_id"]] = to_record(plan, out, gen, sims)
        pending = [p for p, out, errs, *_ in res if errs]
        print(f"[fdb_gen_v2:{tag}] attempt {attempt}: valid {len(done)}/{len(plans)}, retrying {len(pending)}",
              flush=True)
    return done, {"plans": len(plans), "valid": len(done), "dropped_plans": len(pending),
                  "error_counts": dict(stats.most_common())}


def select(done: dict, plans: list[dict], target: int | None, seen: set) -> list[dict]:
    out = []
    for p in plans:
        r = done.get(p["item_id"])
        if r is None or F.norm(r["text"]) in seen:
            continue
        seen.add(F.norm(r["text"]))
        out.append(r)
        if target and len(out) >= target:
            break
    return out


def run(cfg: dict, limit: int | None, base_url: str) -> dict:
    from openai import OpenAI
    st = setup(cfg)
    plans = st["plans"]
    for ps in plans.values():
        for p in ps:
            e = schema_errors(p["calls"]) + value_errors(p, st["part"])
            assert not e, (p["item_id"], e)
            assert not is_blocked_structure(p["calls"], st["block"]), p["item_id"]
    if limit:
        q = max(1, limit // 4)
        plans = {k: v[:q] for k, v in plans.items()}
    work = (DATA_DIR / "dryrun" / "fdb_gen_v2") if limit else (DATA_DIR / "data_work" / "fdb_gen_v2")
    work.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=base_url, api_key="local", timeout=600)
    fdb = F.test_scripts(st["bench"])
    access = [(r["item_id"], r["text"].lower()) for r in st["access_test"]]
    base_phr = F.test_blocklist(st["bench"])["phrases"] + context_free(
        value_phrases(record_plans(st["access_test"]))) + example_phrases()
    dev_plans = plans[("dev", "fdb12")] + plans[("dev", "access20")]
    train_plans = plans[("train", "fdb12")] + plans[("train", "access20")]
    summary, tgt = {}, cfg["target"]
    # dev first: its scripts must not state any train value; then train against the kept dev scripts and values
    done, summary["dev"] = generate(client, cfg, dev_plans, {"fdb_v3": (fdb, False), "access": (access, True)},
                                    base_phr + context_free(value_phrases(train_plans)), work, "dev")
    seen = set()
    dev = select(done, plans[("dev", "fdb12")], None if limit else tgt["dev"]["fdb12"], seen) + \
        select(done, plans[("dev", "access20")], None if limit else tgt["dev"]["access20"], seen)
    kept = {r["item_id"] for r in dev}
    dev_corpus = [(r["item_id"], r["text"].lower()) for r in dev]
    done, summary["train"] = generate(
        client, cfg, train_plans, {"fdb_v3": (fdb, False), "access": (access, True), "dev": (dev_corpus, False)},
        base_phr + context_free(value_phrases([p for p in dev_plans if p["item_id"] in kept])), work, "train")
    train = select(done, plans[("train", "fdb12")], None if limit else tgt["train"]["fdb12"], seen) + \
        select(done, plans[("train", "access20")], None if limit else tgt["train"]["access20"], seen)
    if not limit:
        want = {"dev": tgt["dev"]["fdb12"] + tgt["dev"]["access20"], "train": tgt["train"]["fdb12"] + tgt["train"]["access20"]}
        if len(dev) < want["dev"]:
            raise RuntimeError(f"dev short: {len(dev)}")
        if len(train) < want["train"]:
            print(f"[fdb_gen_v2] WARNING train short: {len(train)} < {want['train']}")
    write(output_path(SOURCES["dev"][0], SOURCES["dev"][1], limit), dev, check_files=False)
    write(output_path(SOURCES["train"][0], SOURCES["train"][1], limit), train, check_files=False)
    summary["written"] = {s: dict(Counter(r["meta"]["tool_set"] for r in rs)) for s, rs in (("dev", dev), ("train", train))}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


# ----------------------------------------------------------------------------- statistics (CPU)
def _sim_one(args):
    text, corpus = args
    return A.max_similarity(text, corpus, both=True)


def sim_dist(texts: list[tuple[str, str]], corpus: list[tuple[str, str]], jobs: int) -> dict:
    """Per item of `texts`: max difflib ratio (both directions) against `corpus` -> median / p95 / max + worst pair."""
    from multiprocessing import Pool
    with Pool(jobs) as pool:
        res = pool.map(_sim_one, [(t, corpus) for _, t in texts], chunksize=4)
    rs = sorted((r[0], tid, r[1]) for (tid, _), r in zip(texts, res))
    v = [x[0] for x in rs]
    return {"n": len(v), "median": round(statistics.median(v), 4), "p95": round(v[int(0.95 * (len(v) - 1))], 4),
            "max": round(v[-1], 4), "worst": [{"ratio": round(x[0], 4), "item": x[1], "closest": x[2]} for x in rs[-3:][::-1]]}


def values_of(recs: list[dict]) -> dict:
    out = defaultdict(set)
    for p in record_plans(recs):
        for cls, v, _ in plan_values(p):
            k = A.vkey(cls, v)
            if k.startswith("closed:"):
                continue
            out[cls].add(k)
            if cls == "name":
                out["name_token"].update(F.norm(v).split())
            if cls == "address" and re.match(r"\d+ ", str(v)):
                out["street"].add(F.norm(str(v).split()[1]))
    return out


def set_stats(recs: list[dict]) -> dict:
    meta = [r["meta"] for r in recs]
    c = lambda f: dict(sorted(Counter(f(m) for m in meta).items()))
    multi = Counter(signature(r["reference"]) for r in recs if len(r["reference"]) > 1)
    return {
        "n": len(recs), "tool_set": c(lambda m: m["tool_set"]), "domain": c(lambda m: m["domain"]),
        "cross_domain": sum(len(m["domains"]) > 1 for m in meta),
        "difficulty": c(lambda m: f"{m['tool_set']}/{m['difficulty']}"),
        "calls": c(lambda m: f"{m['tool_set']}/{m['num_expected_calls']}"),
        "features": dict(Counter(f for m in meta for f in m["disfluency_features"])),
        "no_feature": sum(not m["disfluency_features"] for m in meta),
        "self_correction": sum(bool(m["state_rollback_test"]) for m in meta),
        "unsupported": sum(bool(m["unsupported_request"]) for m in meta),
        "dynamic_args": sum(m["has_dynamic_args"] for m in meta),
        "with_context": sum(bool(m["accessibility_context"]) for m in meta),
        "functions": dict(sorted(Counter(c2["function"] for r in recs for c2 in r["reference"]).items())),
        "distinct_signatures": len({signature(r["reference"]) for r in recs}),
        "distinct_multi_call_signatures": len(multi),
        "distinct_multi_call_function_sequences": len({fseq(r["reference"]) for r in recs if len(r["reference"]) > 1}),
        "schema_failures": sum(bool(schema_errors(r["reference"])) for r in recs),
        **{k: v for k, v in F.text_stats([r["text"] for r in recs]).items() if k != "n"},
    }


def stats(cfg: dict, jobs: int, paths: dict | None = None) -> dict:
    from hbf.common.schema import read_manifest
    bench = F.load_bench(A.load_cfg())
    paths = paths or {"train": "manifests/source/fdb_train_v2.jsonl", "dev": "manifests/source/fdb_dev_v1.jsonl"}
    sets = {k: read_manifest(REPO / p if not str(p).startswith("/") else p) for k, p in paths.items()}
    ts = test_structures(cfg["test_manifests"])
    out = {k: set_stats(v) for k, v in sets.items()}
    # structures
    ours = {k: {"sig": Counter(signature(r["reference"]) for r in v), "seq": Counter(fseq(r["reference"]) for r in v)}
            for k, v in sets.items()}
    st = {}
    for tname, items in ts["items"].items():
        for k in sets:
            shared = sorted(set(ts["signatures"][tname]) & set(ours[k]["sig"]))
            seen = [r for r in items.values() if signature(r["reference"]) in ours[k]["sig"]]
            multi = [r for r in items.values() if len(r["reference"]) > 1]
            st[f"{tname} vs {k}"] = {
                "test_items": len(items), "test_items_with_seen_signature": len(seen),
                "of_which_multi_call": sum(len(r["reference"]) > 1 for r in seen),
                "shared_signatures": [sig_str(s) for s in shared],
                "shared_multi_call_signatures": [sig_str(s) for s in shared if len(s) > 1],
                "multi_call_test_items": len(multi),
                "multi_call_test_items_with_seen_function_sequence": sum(fseq(r["reference"]) in ours[k]["seq"]
                                                                         for r in multi),
                "single_call_test_items": len(items) - len(multi),
                "single_call_test_items_with_seen_signature": sum(len(r["reference"]) == 1 for r in seen),
                "unseen_single_call_signatures": sorted({sig_str(signature(r["reference"])) for r in items.values()
                                                         if len(r["reference"]) == 1
                                                         and signature(r["reference"]) not in ours[k]["sig"]}),
            }
    if "dev" in sets and "train" in sets:
        st["dev vs train"] = {"dev_items_with_signature_in_train": sum(signature(r["reference"]) in ours["train"]["sig"]
                                                                      for r in sets["dev"]), "dev_items": len(sets["dev"])}
    out["structures"] = st
    # values
    vals = {"fdb_v3": A.bench_values(bench), "fdb_access_test_v2": values_of(list(ts["items"]["fdb_access_test_v2"].values()))}
    vals.update({k: values_of(v) for k, v in sets.items()})
    dis, names = {}, list(vals)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = {cls: sorted(vals[a][cls] & vals[b][cls])[:5] for cls in set(vals[a]) | set(vals[b])
                      if vals[a][cls] & vals[b][cls]}
            dis[f"{a} & {b}"] = {cls: len(vals[a][cls] & vals[b][cls]) for cls in shared} or "disjoint"
            if shared:
                dis[f"{a} & {b} examples"] = shared
    out["value_disjointness"] = dis
    out["distinct_values"] = {k: {cls: len(s) for cls, s in sorted(v.items())} for k, v in vals.items()}
    lines = {k: ({m["accessibility_context"] for m in (r["meta"] for r in v) if m["accessibility_context"]},
                 {m["unsupported_request"] for m in (r["meta"] for r in v) if m["unsupported_request"]})
             for k, v in sets.items()}
    acc = list(ts["items"]["fdb_access_test_v2"].values())
    tl = ({r["meta"]["accessibility_context"] for r in acc if r["meta"].get("accessibility_context")},
          {r["meta"]["unsupported_request"] for r in acc if r["meta"].get("unsupported_request")})
    out["lines"] = {k: {"contexts": len(v[0]), "side_requests": len(v[1]),
                        "contexts_shared_with_access_test": len(v[0] & tl[0]),
                        "side_requests_shared_with_access_test": len(v[1] & tl[1])} for k, v in lines.items()}
    if "dev" in lines and "train" in lines:
        out["lines"]["dev & train"] = {"contexts": len(lines["dev"][0] & lines["train"][0]),
                                       "side_requests": len(lines["dev"][1] & lines["train"][1])}
    # character similarity (per item: max over the other set, both directions)
    corp = {k: [(r["item_id"], r["text"].lower()) for r in v] for k, v in sets.items()}
    tests = {"fdb_v3": [(i, r["text"].lower()) for i, r in ts["items"]["fdb_v3"].items()],
             "fdb_access_test_v2": [(i, r["text"].lower()) for i, r in ts["items"]["fdb_access_test_v2"].items()]}
    sim = {}
    for tname, tt in tests.items():
        for k in sets:
            sim[f"each {tname} item vs {k}"] = sim_dist(tt, corp[k], jobs)
    if "dev" in sets and "train" in sets:
        sim["each dev item vs train"] = sim_dist(corp["dev"], corp["train"], jobs)
    out["similarity"] = sim
    return out


def skeleton_stats(cfg: dict, n: int = 4000) -> dict:
    block = blocklist(cfg)
    out = {"blocked_multi_call_signatures": len(block["signatures"]),
           "blocked_multi_call_function_sequences": len(block["sequences"]), "level": block["level"]}
    for ts in ("fdb12", "access20"):
        sk = [sample_skeleton(random.Random(f"skstat-{ts}-{i}"), ts, cfg["grammar"], block) for i in range(n)]
        multi = [s for s in sk if len(s["calls"]) > 1]
        out[ts] = {"difficulty": dict(Counter(s["difficulty"] for s in sk)),
                   "calls": dict(sorted(Counter(len(s["calls"]) for s in sk).items())),
                   "domain": dict(Counter(s["domain"] for s in sk)),
                   "with_chain": sum(any(c["dynamic"] for c in s["calls"]) for s in sk),
                   "self_correction": sum(bool(s["rollback"]) for s in sk),
                   "distinct_signatures": len({signature(s["calls"]) for s in sk}),
                   "distinct_multi_call_signatures": len({signature(s["calls"]) for s in multi}),
                   "distinct_multi_call_sequences": len({fseq(s["calls"]) for s in multi}),
                   "functions": dict(sorted(Counter(c["function"] for s in sk for c in s["calls"]).items()))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", type=int, help="print the first N plans and prompts of every split x tool set (no LLM)")
    ap.add_argument("--skeleton-stats", action="store_true")
    ap.add_argument("--stats", action="store_true", help="statistics + separation checks of the written manifests")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--train", help="train manifest for --stats (default: the committed path)")
    ap.add_argument("--dev", help="dev manifest for --stats")
    args = ap.parse_args(argv)
    cfg = load_cfg()
    if args.skeleton_stats:
        print(json.dumps(skeleton_stats(cfg), indent=1))
    if args.plans:
        st = setup(dict(cfg, n_plans={s: {k: args.plans for k in v} for s, v in cfg["n_plans"].items()}))
        for key, ps in st["plans"].items():
            for p in ps:
                print(key, p["item_id"], p["difficulty"], p["signature"], p["rollback"])
                print(user_prompt(p, cfg["n_style_examples"]))
                print("-" * 80)
    if args.stats:
        paths = {"train": args.train, "dev": args.dev} if (args.train or args.dev) else None
        if paths:
            paths = {k: v for k, v in paths.items() if v}
        print(json.dumps(stats(cfg, args.jobs, paths), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
