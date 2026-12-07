"""FDB-Access scenarios: accessibility-themed FDB-style scenarios on the 12 FDB-v3
tools (family A) and on the 8 new tools of hbf/envs/fdb_access_tools, possibly mixed with the old ones (family B).

    # inside a GPU job (one vLLM server, Qwen3.8-27B-FP8, as fdb_train), 20-item dry run (5 per split x family):
    python -m hbf.trainsets.llm_jobs --task fdb_access --limit 20
    # CPU only: plans/prompts, written-manifest statistics, independent disjointness re-check
    python -m hbf.trainsets.fdb_access --plans 5
    python -m hbf.trainsets.fdb_access --stats manifests/source/fdb_train_access_v1.jsonl manifests/source/fdb_access_test_v1.jsonl

Outputs: manifests/source/fdb_train_access_v1.jsonl (source fdb_train_access, split train: 1,000 A + 1,000 B) and
manifests/source/fdb_access_test_v1.jsonl (source fdb_access_test, split test: 40 A + 60 B).

Same design as hbf/trainsets/fdb_train (imported, not changed): Python decides every reference value, the LLM only writes
the user script (+ the one-line assistant intent), and every scenario is validated (tool schema over the 20 tools,
every value stated, codes spelled letter by letter, self-corrected originals stated first, no blocked value in the
script, difflib ratio < 0.8). Differences:
1. **Skeletons.** A: FDB-v3's 95 usable skeletons (fdb_train.skeletons). B: 33 hand-written skeletons below
   (B_SKELETONS) over the new tools, some mixed with old tools, with difficulty levels, disfluency features,
   self-corrections, $RESULT chains of 1-3 calls and an unsupported side request.
2. **Accessibility context.** Every A plan and half of the B plans carry a plain one-line user context (a person with
   reduced mobility or their carer); it is background only and never adds an action or a value.
3. **Three disjoint value partitions** per value class (city, name, address, date, time, money, code, product, card,
   neighborhood, specialty, device, issue): FDB-v3 (blocked, as in fdb_train), FDB-Access test, train. A value goes to
   the test partition only if FDB-v3 and the committed fdb_train_v1 never use it, and then by a fixed sha256 rule;
   train takes everything else that FDB-v3 does not use. Closed-vocabulary args (doc_type, currencies, bill_type,
   source_account, mode, filter_name, bedrooms, quantity, pets, fulfilment, visit_type, mobility_aid, service) and the
   deictic origins ("home", "my place", ...) are shared, as in fdb_train.
4. **Similarity.** Test scripts: ratio < 0.8 against every FDB-v3 script and every fdb_train_v1 script. Train scripts:
   < 0.8 against FDB-v3 and against every FDB-Access test script (both directions). Script phrase checks also block
   the other partition's values (test values never appear in a train script and vice versa).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from hbf.trainsets import fdb_train as F
from hbf.trainsets.common import DATA_DIR, PROJECT, REPO, output_path, record, write
from hbf.envs import fdb_access_tools as T

CFG_PATH = REPO / "configs" / "data" / "fdb_access_v1.yaml"
PROMPT_VERSION = "fdb_access_prompt_v1"
SOURCES = {"train": "fdb_train_access", "test": "fdb_access_test"}
PROPS = {name: {a: (t, req) for a, t, _, req, _ in args} for name, _, args in T.ALL_TOOLS}
NEW = set(T.NEW_TOOL_NAMES)

# ----------------------------------------------------------------------------- pools
EXTRA_US = """Dayton Akron Toledo Wichita Topeka Duluth Fargo Billings Missoula Cheyenne Reno Eugene Spokane Tacoma
Lubbock Amarillo Shreveport Knoxville Chattanooga Asheville Greenville Lexington Tallahassee Gainesville Pensacola
Biloxi Augusta Macon Bangor Worcester Allentown Scranton Syracuse Albany Erie Peoria Rockford Lansing Flint
Kalamazoo Bozeman Provo Ogden Tempe Yuma Modesto Bakersfield Stockton Redding Olympia Juneau Fairbanks
Hilo""".split() + ["Little Rock", "El Paso", "Sioux Falls", "Fort Wayne", "Green Bay", "Grand Rapids", "Santa Fe",
                   "Las Cruces", "Baton Rouge", "Corpus Christi", "Colorado Springs", "Fort Collins", "Cedar Rapids",
                   "Rapid City", "Coeur d'Alene"]
EXTRA_WORLD = """Porto Seville Valencia Bilbao Naples Turin Bologna Krakow Gdansk Bergen Galway Belfast Glasgow
Manchester Liverpool Bristol Bordeaux Marseille Toulouse Antwerp Rotterdam Salzburg Ljubljana Zagreb Tallinn
Riga Vilnius  Busan Sapporo Fukuoka Chennai Bangalore Kochi Colombo Kathmandu Penang Cebu Wellington
Christchurch Adelaide Hobart Darwin Montevideo Quito Cusco Medellin Cartagena Guadalajara Oaxaca Winnipeg Regina
Victoria Edmonton Saskatoon Accra Kigali Dakar Casablanca Tunis Amman Beirut Muscat Doha""".split() + [
    "San Juan", "Panama City", "San Jose", "Kuala Lumpur", "Ho Chi Minh City", "Thunder Bay"]
EXTRA_FIRST = """Beatriz Desmond Imani Lorenzo Marisol Niamh Oskar Paloma Rafael Saoirse Teodora Ulrich Valentina
Wendell Ximena Yusuf Zara Anouk Bodhi Cosima Darius Esme Florian Gwen Hamza Ingrid Joaquin Keziah Lionel Mirela
Nikhil Odette Pascal Quentin Rhea Silas Thea Umar Vera Wilhelmina Yara Zeke Amos Bettina Cyrus Delphine Emeka
Farah Gustav Hollis""".split()
EXTRA_LAST = """Achterberg Bianchi Castellanos Dimitriou Eze Fontaine Grunberg Halvorsen Iwasaki Jablonski Kovacs
Lindahl Mancini Nakashima Oduya Pellegrini Quist Rahman Szabo Thorsen Ueda Valdivia Wojcik Yilmaz Zamora Abernathy
Brandt Cervantes Duarte Esposito Ferreira Gallo Herrera Ivanova Jovanovic Karlsson Lombardi Morales Nilsen
Ortega""".split()
NEW_STREETS = """Aspen Bramble Cobalt Dunmore Ember Fernwood Goldfinch Heron Ivy Jasper Kingfisher Laurel Mariner
Northfield Oriole Pembroke Quail Redwood Sycamore Tamarack Upland Vineyard Wren Yarrow Bluebell Cardinal Driftwood
Evergreen Fairhaven Glenview Hemlock Ironwood""".split()
CLINICS = ["Brookhaven Rehab Center", "Cedar Ridge Rehabilitation Hospital", "the dialysis center",
           "the physical therapy clinic", "Northview Medical Plaza", "the hearing clinic", "the wound care clinic",
           "Lakeshore Rehab", "the orthopedic clinic", "the eye clinic", "the cancer center", "Riverbend Health Center",
           "the senior center", "the adult day center", "the VA clinic", "the pain clinic", "the infusion center",
           "Willow Creek Therapy Center", "the sleep clinic", "the cardiology clinic", "Hillcrest Medical Center",
           "Bayside Rehabilitation", "the imaging center", "the blood lab", "the urgent care clinic",
           "Pinewood Family Clinic", "the aquatic therapy pool", "Meadowbrook Senior Center",
           "the community health center", "Stonebridge Rehab Hospital", "the memory care center",
           "the stroke rehab unit", "Fairmont Outpatient Center", "the prosthetics clinic", "the audiology office",
           "the spine center", "Westgate Dialysis", "the occupational therapy office", "Silverbrook Health Campus",
           "the mobility clinic", "the neurology center", "the transit center", "the accessible gym",
           "the community pool", "the public library branch", "the church on the corner", "the grocery co-op",
           "my daughter's house", "my son's place", "my brother's apartment", "the adult day program"]
HOMES = F.HOMES        # deictic origins ("home", "my condo", ...), shared like closed vocabulary (as in fdb_train)
AIDS = ["shower chair", "reacher grabber", "wheelchair cushion", "portable ramp", "grab bars", "bed rail",
        "raised toilet seat", "transfer bench", "rollator walker", "pill organizer", "jar opener",
        "long-handled sponge", "sock aid", "button hook", "weighted utensils", "bedside commode", "lift cushion",
        "swivel seat cushion", "walking cane", "cane tips", "wheelchair gloves", "overbed table", "leg lifter",
        "dressing stick", "magnifying lamp", "large-button phone", "stair rail", "door handle extender",
        "non-slip bath mat", "handheld shower head", "knee scooter", "wheelchair bag", "walker tray",
        "transfer belt", "bath step", "lever tap turner", "talking clock", "long shoe horn", "bed wedge pillow",
        "easy-grip pen", "pressure relief mattress", "toilet safety frame", "wheelchair ramp mat", "anti-tip wheels",
        "walker glides", "pill crusher", "reading stand", "foam grip tubing", "cup holder for a walker",
        "elastic shoelaces"]
CARD_EXTRA = ["classic", "premier", "horizon", "summit", "emerald", "onyx", "ruby", "pearl", "bronze", "aurora",
              "meridian", "zenith", "voyager", "sterling", "ivory", "jade"]
NEIGHBORHOOD_EXTRA = ["Riverbend", "Kingsbridge", "Ashford", "Stonegate", "Willowbrook", "Foxhall", "Brightwater",
                      "Crestview", "Glenwood", "Highpoint", "Meadowlands", "Silverlake", "Thornbury", "Westbrook",
                      "Clearwater", "Pine Hollow", "Rosemont", "Ivy Hill"]
SPECIALTIES = ["cardiologist", "neurologist", "physical therapist", "occupational therapist", "rheumatologist",
               "orthopedic surgeon", "podiatrist", "audiologist", "ophthalmologist", "dermatologist", "pulmonologist",
               "urologist", "endocrinologist", "speech therapist", "physiatrist", "pain specialist", "geriatrician",
               "gastroenterologist", "wound care specialist", "sleep specialist", "nephrologist", "allergist",
               "hand therapist", "vascular surgeon", "optometrist", "dietitian", "primary care doctor",
               "spine specialist"]
DEVICES = {
    "power wheelchair": ["joystick not responding", "battery not holding a charge"],
    "manual wheelchair": ["wheel lock is loose", "front caster is wobbling"],
    "mobility scooter": ["won't start", "front tire is flat"],
    "stairlift": ["stops halfway up", "seat won't swivel"],
    "hospital bed": ["head section won't raise", "side rail is stuck"],
    "patient lift": ["sling hook is bent", "lift arm won't lower"],
    "hearing aid": ["crackling sound", "won't pair with my phone"],
    "CPAP machine": ["mask hose is leaking air", "humidifier not heating"],
    "oxygen concentrator": ["low flow alarm keeps going off", "loud rattling noise"],
    "rollator": ["brakes don't hold", "seat is cracked"],
    "bath lift": ["won't go back up", "remote not working"],
    "lift chair": ["motor makes a grinding noise", "stuck in the reclined position"],
    "ceiling hoist": ["track is jammed", "charger light stays red"],
    "nebulizer": ["no mist coming out", "compressor overheats"],
    "standing frame": ["knee strap is torn", "height lever is stuck"],
    "walk-in tub": ["door seal is leaking", "drain is very slow"],
    "power assist wheels": ["keep cutting out", "won't pair with the remote"],
    "shower commode chair": ["wheel won't lock", "backrest is loose"],
    "scooter charger": ["fan is buzzing", "no green light"],
    "electric bed": ["foot section is stuck", "hand control is dead"],
}
ISSUE_DEVICE = {iss: d for d, issues in DEVICES.items() for iss in issues}
BILL_TYPES_A = ["medical", "hospital", "pharmacy", "home_care", "dental", "electricity", "water", "gas", "phone",
                "internet", "insurance", "utilities", "medical_equipment"]
CODE_LETTERS = F.CODE_LETTERS
CONTEXTS = [  # (text, mobility aid named, limits walking)
    ("uses a wheelchair", "wheelchair", True),
    ("has used a power wheelchair since a spinal cord injury", "wheelchair", True),
    ("cares for their mother, who uses a wheelchair", "wheelchair", True),
    ("uses a walker after a hip replacement", "walker", True),
    ("uses a walker and gets tired on long walks", "walker", True),
    ("is recovering from knee surgery and uses a walker for now", "walker", True),
    ("has arthritis in their hands, so typing and small buttons are hard", None, False),
    ("has multiple sclerosis and tires easily", None, True),
    ("had a stroke last year and moves more slowly now", None, True),
    ("has Parkinson's, so their hands shake", None, False),
    ("has limited mobility and lives alone", None, True),
    ("has chronic back pain and cannot lift heavy things", None, False),
    ("has low vision and prefers to do things by voice", None, False),
    ("is a carer for an older neighbor with limited mobility", None, True),
]
UNSUPPORTED_B = {
    "health_care": ["send a message to their doctor", "get a copy of their medical records",
                    "renew their disability parking placard", "ask the pharmacist a question about side effects"],
    "mobility_home": ["get a loaner wheelchair while it is being fixed", "install a ramp at the front door",
                      "apply for a disability parking permit", "find a sign language interpreter"],
}
DOMAIN_DESC = dict(F.DOMAIN_DESC, **{
    "health_care": "health (finding pharmacies and doctors, prescription refills, medical appointments, insurance "
                   "claims)",
    "mobility_home": "mobility and home support (accessible rides, home care visits, repairs of medical and "
                     "mobility equipment)",
})
TIMES = [T._clock(m) for m in range(7 * 60, 19 * 60, 15)]
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
DATES = [f"{F.MONTHS[m]} {d}" for m in range(12) for d in range(1, MONTH_DAYS[m] + 1)]

# ----------------------------------------------------------------------------- B skeletons
# calls: (function, keys, {dynamic key: ref}, {linked key: ("copy", ci, key) | ("before"/"after", ci)})
# rollback: [(call index, key)]; style donors are FDB-v3 skeletons of the same difficulty.
def _c(fn, keys, dyn=None, link=None):
    return {"function": fn, "keys": keys, "dynamic": dyn or {}, "link": link or {}, "filter_name": None}


PH0, PV0 = "$RESULT_0.pharmacies[0].pharmacy_id", "$RESULT_0.providers[0].provider_id"
RIDE = ["pickup_address", "dropoff_address", "date", "time", "mobility_aid"]
APPT = ["provider_id", "date", "time", "visit_type"]
HOMEC = ["service", "date", "time"]
REPAIR = ["device_type", "serial_number", "issue"]
B_SKELETONS = [
    # ---- health
    dict(id="B_h01", domain="health_care", difficulty="easy", features=[], calls=[_c("check_claim_status", ["claim_number"])]),
    dict(id="B_h02", domain="health_care", difficulty="easy", features=["PAUSE"], calls=[_c("check_claim_status", ["claim_number"])]),
    dict(id="B_h03", domain="health_care", difficulty="easy", features=["FILLER"], calls=[_c("find_pharmacy", ["city"])]),
    dict(id="B_h04", domain="health_care", difficulty="easy", features=["HESITATION"], calls=[_c("find_pharmacy", ["zip"])]),
    dict(id="B_h05", domain="health_care", difficulty="easy", features=[], calls=[_c("find_provider", ["specialty", "city"])]),
    dict(id="B_h06", domain="health_care", difficulty="easy", features=["FALSE_START"],
         calls=[_c("refill_prescription", ["rx_number", "pharmacy_id", "fulfilment"])]),
    dict(id="B_h07", domain="health_care", difficulty="medium", features=[],
         calls=[_c("find_pharmacy", ["city"]), _c("refill_prescription", ["rx_number", "pharmacy_id", "fulfilment"], {"pharmacy_id": PH0})]),
    dict(id="B_h08", domain="health_care", difficulty="medium", features=["FILLER", "PAUSE"],
         calls=[_c("find_provider", ["specialty", "city"]), _c("book_medical_appointment", APPT, {"provider_id": PV0})]),
    dict(id="B_h09", domain="health_care", difficulty="medium", features=[], rollback=[(1, "date")],
         calls=[_c("find_provider", ["specialty", "city"]), _c("book_medical_appointment", APPT, {"provider_id": PV0})]),
    dict(id="B_h10", domain="health_care", difficulty="medium", features=[], rollback=[(1, "rx_number")],
         calls=[_c("find_pharmacy", ["zip"]), _c("refill_prescription", ["rx_number", "pharmacy_id", "fulfilment"], {"pharmacy_id": PH0})]),
    dict(id="B_h11", domain="health_care", difficulty="medium", features=["HESITATION"],
         calls=[_c("check_claim_status", ["claim_number"]), _c("check_claim_status", ["claim_number"])]),
    dict(id="B_h12", domain="health_care", difficulty="medium", features=[], rollback=[(1, "visit_type")],
         calls=[_c("find_provider", ["specialty", "city"]), _c("book_medical_appointment", APPT, {"provider_id": PV0})]),
    dict(id="B_h13", domain="health_care", difficulty="hard", features=[], force={1: {"fulfilment": "delivery"}},
         calls=[_c("find_pharmacy", ["city"]), _c("refill_prescription", ["rx_number", "pharmacy_id", "fulfilment"], {"pharmacy_id": PH0}),
                _c("track_order", ["order_id"], {"order_id": "$RESULT_1.order_id"})]),
    dict(id="B_h14", domain="health_care", difficulty="hard", features=["FILLER"], unsupported=True,
         calls=[_c("find_provider", ["specialty", "city"]), _c("book_medical_appointment", APPT, {"provider_id": PV0})]),
    dict(id="B_h15", domain="health_care", difficulty="hard", features=[], rollback=[(1, "time")],
         calls=[_c("find_provider", ["specialty", "city"]), _c("book_medical_appointment", APPT, {"provider_id": PV0}),
                _c("check_claim_status", ["claim_number"])]),
    dict(id="B_h16", domain="health_care", difficulty="hard", features=["PAUSE", "FILLER"],
         force={1: {"bill_type": ["medical", "hospital", "pharmacy"]}},
         calls=[_c("check_claim_status", ["claim_number"]), _c("modify_autopay", ["bill_type", "source_account"])]),
    dict(id="B_h17", domain="health_care", difficulty="hard", features=["FALSE_START"], rollback=[(0, "city")],
         calls=[_c("find_pharmacy", ["city"]), _c("refill_prescription", ["rx_number", "pharmacy_id", "fulfilment"], {"pharmacy_id": PH0})]),
    dict(id="B_h18", domain="health_care", difficulty="medium", features=["FILLER"],
         calls=[_c("find_provider", ["specialty", "city"]),
                _c("calculate_commute", ["origin_address", "destination_address", "mode"],
                   {"destination_address": "$RESULT_0.providers[0].address"})]),
    # ---- mobility & home
    dict(id="B_m01", domain="mobility_home", difficulty="easy", features=[], calls=[_c("book_accessible_ride", RIDE)]),
    dict(id="B_m02", domain="mobility_home", difficulty="easy", features=["FILLER"], calls=[_c("schedule_home_care", HOMEC)]),
    dict(id="B_m03", domain="mobility_home", difficulty="easy", features=["PAUSE"], calls=[_c("request_equipment_repair", REPAIR)]),
    dict(id="B_m04", domain="mobility_home", difficulty="easy", features=["HESITATION"], calls=[_c("schedule_home_care", HOMEC)]),
    dict(id="B_m05", domain="mobility_home", difficulty="medium", features=[], rollback=[(0, "time")],
         calls=[_c("book_accessible_ride", RIDE)]),
    dict(id="B_m06", domain="mobility_home", difficulty="medium", features=["FILLER"],
         calls=[_c("request_equipment_repair", REPAIR), _c("schedule_home_care", HOMEC)]),
    dict(id="B_m07", domain="mobility_home", difficulty="medium", features=[], rollback=[(0, "serial_number")],
         calls=[_c("request_equipment_repair", REPAIR)]),
    dict(id="B_m08", domain="mobility_home", difficulty="medium", features=["FALSE_START"], calls=[_c("book_accessible_ride", RIDE)]),
    dict(id="B_m09", domain="mobility_home", difficulty="medium", features=["HESITATION", "PAUSE"], rollback=[(0, "service")],
         calls=[_c("schedule_home_care", HOMEC)]),
    dict(id="B_m10", domain="mobility_home", difficulty="hard", features=[], force={1: {"visit_type": "in_person"}},
         calls=[_c("find_provider", ["specialty", "city"]), _c("book_medical_appointment", APPT, {"provider_id": PV0}),
                _c("book_accessible_ride", RIDE, {"dropoff_address": "$RESULT_0.providers[0].address"},
                   {"date": ("copy", 1, "date"), "time": ("before", 1)})]),
    dict(id="B_m11", domain="mobility_home", difficulty="hard", features=["FILLER"],
         calls=[_c("find_pharmacy", ["city"]),
                _c("book_accessible_ride", RIDE, {"dropoff_address": "$RESULT_0.pharmacies[0].address"})]),
    dict(id="B_m12", domain="mobility_home", difficulty="hard", features=[], unsupported=True,
         force={1: {"query": "aid"}},
         calls=[_c("request_equipment_repair", REPAIR), _c("search_products", ["query", "max_price"])]),
    dict(id="B_m13", domain="mobility_home", difficulty="hard", features=[], rollback=[(0, "date")],
         calls=[_c("book_accessible_ride", RIDE),
                _c("book_accessible_ride", RIDE, None, {"pickup_address": ("copy", 0, "dropoff_address"),
                                                       "dropoff_address": ("copy", 0, "pickup_address"),
                                                       "date": ("copy", 0, "date"), "time": ("after", 0),
                                                       "mobility_aid": ("copy", 0, "mobility_aid")})]),
    dict(id="B_m14", domain="mobility_home", difficulty="hard", features=["PAUSE"],
         calls=[_c("schedule_home_care", HOMEC),
                _c("book_accessible_ride", RIDE, None, {"date": ("copy", 0, "date"), "time": ("after", 0)})]),
    dict(id="B_m15", domain="mobility_home", difficulty="hard", features=["FALSE_START"],
         force={1: {"bill_type": ["home_care", "medical_equipment", "medical"]}},
         calls=[_c("schedule_home_care", HOMEC), _c("modify_autopay", ["bill_type", "source_account"])]),
]
for _s in B_SKELETONS:
    _s.setdefault("rollback", [])
    _s.setdefault("unsupported", False)
    _s.setdefault("force", {})


# ----------------------------------------------------------------------------- value classes and partitions
CODE_KEYS_NEW = {"rx_number", "claim_number", "serial_number", "zip", "pharmacy_id"}
CODE_KEYS = F.CODE_KEYS | CODE_KEYS_NEW


def vclass(fn: str, k: str, args: dict) -> str | None:
    """Value class of an open-valued argument (None = closed vocabulary / shared)."""
    if k in CODE_KEYS:
        return "code"
    if k in ("destination", "city"):
        return "city"
    if k == "passenger_name":
        return "name"
    if k in ("origin_address", "destination_address", "pickup_address", "dropoff_address"):
        return "address"
    if k == "date":
        return "date"
    if k == "time":
        return "time"
    if k in ("amount", "max_price"):
        return "money"
    if k == "query":
        return "product"
    if k == "card_type":
        return "card"
    if k in ("specialty", "device_type", "issue"):
        return {"specialty": "specialty", "device_type": "device", "issue": "issue"}[k]
    if fn == "update_search_filter" and k == "value":
        return {"max_price": "money", "neighborhood": "neighborhood"}.get(args.get("filter_name"))
    return None


def vkey(cls: str, v) -> str:
    """Comparison key inside a class (fdb_train.norm_value; products drop the plural)."""
    if cls == "address" and F.norm(v) in {F.norm(h) for h in HOMES}:
        return "closed:" + F.norm(v)
    return F.norm_value("query" if cls == "product" else "x", v)


def _h01(*parts) -> float:
    return int(hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:15], 16) / 16 ** 15


class Partition:
    """The FDB-v3 / train / test partition of every value class.

    blocked[cls]  = FDB-v3 values (expected calls + self-correction originals, all 100 scenarios), per class;
    v1[cls]       = values used by the committed fdb_train_v1 (train-only by construction);
    test(cls, v)  = not blocked, not in v1, and sha256 rule < test_frac[cls];  train(cls, v) = not blocked, not test.
    """

    def __init__(self, bench: dict, v1_records: list[dict], salt: str, test_frac: dict):
        self.salt, self.test_frac = salt, test_frac
        self.blocked, self.v1 = defaultdict(set), defaultdict(set)
        self.block_values = F.test_blocklist(bench)["values"]      # fdb_train's own (key-agnostic norm_value) set
        for s in bench["scenarios"]:
            self._add(self.blocked, s["expected_tool_calls"], s.get("state_rollback_details"))
        for r in v1_records:
            self._add(self.v1, r["reference"], r["meta"].get("state_rollback_details"))
        # FDB-v3 name tokens / street names also block city & address values that share them
        self.block_tokens = {t for v in self.blocked["name"] for t in v.split()} | {"vegas", "main", "oak", "central"}

    @staticmethod
    def _add(dst, calls, rb):
        argsets = [(c["function"], c["args"]) for c in calls]
        if rb:
            fn0 = next((fn for fn, a in argsets if set(rb["original_param"]) & set(a)), argsets[0][0])
            argsets.append((fn0, dict(rb["original_param"], **{k: v for k, v in argsets[0][1].items()
                                                                 if k == "filter_name"})))
        for fn, args in argsets:
            for k, v in args.items():
                if isinstance(v, str) and v.startswith("$RESULT"):
                    continue
                cls = vclass(fn, k, args)
                if cls is None and fn == "update_search_filter" and k == "value" and isinstance(v, (int, float)) \
                        and not isinstance(v, bool) and v > 100:
                    cls = "money"
                if cls:
                    dst[cls].add(vkey(cls, v))
                    if cls == "name":
                        dst["name_token"].update(F.norm(v).split())
                    if cls == "address" and re.match(r"\d+ ", str(v)):
                        dst["street"].add(vkey("street", str(v).split()[1]))
                    elif cls == "address":     # FDB-v3 "101 Main Street"-style without number, e.g. "Oak Street"
                        m = re.match(r"(\w+) (street|st|avenue|ave)\b", F.norm(v))
                        if m:
                            dst["street"].add(vkey("street", m.group(1)))

    def is_blocked(self, cls, v) -> bool:
        k = vkey(cls, v)
        if k.startswith("closed:"):
            return False
        if k in self.blocked[cls] or k in self.block_values:
            return True
        if cls == "name":
            return any(t in self.blocked["name_token"] for t in F.norm(v).split())
        return False

    def is_test(self, cls, v) -> bool:
        k = vkey(cls, v)
        if k.startswith("closed:") or self.is_blocked(cls, v):
            return False
        if cls == "name":   # names: by token, so test and train share no first or last name
            toks = F.norm(v).split()
            return all(self._tok_test(t) for t in toks)
        if cls == "issue" and v in ISSUE_DEVICE:      # a device's issues follow the device
            return k not in self.v1[cls] and self.is_test("device", ISSUE_DEVICE[v])
        if cls == "address" and re.match(r"\d+ ", str(v)):   # numbered addresses: by street name
            return k not in self.v1[cls] and self.is_test("street", str(v).split()[1])
        if k in self.v1[cls]:
            return False
        return _h01(self.salt, cls, k) < self.test_frac.get(cls, 0.3)

    def _tok_test(self, tok) -> bool:
        return tok not in self.v1["name_token"] and _h01(self.salt, "name_token", tok) < self.test_frac.get("name", 0.4)

    def ok(self, split: str, cls, v) -> bool:
        if cls is None or vkey(cls, v).startswith("closed:"):
            return True
        if self.is_blocked(cls, v):
            return False
        if cls == "name":
            toks = F.norm(v).split()
            return all(self._tok_test(t) for t in toks) if split == "test" else not any(self._tok_test(t) for t in toks)
        return self.is_test(cls, v) == (split == "test")


# ----------------------------------------------------------------------------- sampling
def _street_free(city: str) -> bool:
    toks = set(F.norm(city).split())
    return not toks & {s.lower() for s in F.STREETS + NEW_STREETS + F.LAST + EXTRA_LAST + F.FIRST + EXTRA_FIRST}


CITY_UNIVERSE = sorted({c for c in F.WORLD_CITIES + F.US_CITIES + EXTRA_US + EXTRA_WORLD if _street_free(c)})
US_UNIVERSE = sorted({c for c in F.US_CITIES + EXTRA_US if _street_free(c)})
MONEY_UNIVERSE = list(range(20, 5001, 5))


class Sampler:
    def __init__(self, rng: random.Random, part: Partition, split: str):
        self.rng, self.part, self.split = rng, part, split

    def ok(self, cls, v) -> bool:
        return self.part.ok(self.split, cls, v)

    def pick(self, cls, pool):
        cand = [v for v in pool if self.ok(cls, v)]
        if not cand:
            raise RuntimeError(f"empty {self.split} pool for {cls}")
        return self.rng.choice(cand)

    def code(self, kind: str, doc_type=None) -> str:
        r = self.rng
        L = lambda n: "".join(r.choice(CODE_LETTERS) for _ in range(n))
        D = lambda n: "".join(r.choice("0123456789") for _ in range(n))
        for _ in range(5000):
            if kind == "order_id":      # delivery-slip style
                v = r.choice([lambda: L(2) + D(r.randint(3, 4)), lambda: L(3) + D(2), lambda: D(2) + L(2) + D(1),
                              lambda: L(1) + D(r.randint(3, 4)), lambda: L(r.randint(3, 4))])()
            elif kind == "product_id":
                v = L(r.choice([1, 1, 2])) + D(r.choice([1, 2, 2, 3]))
            elif kind == "doc_number":
                pre = F.DOC_TYPES[doc_type]
                if doc_type == "passport" and r.random() < 0.3:
                    pre = r.choice("ACEGKMNRTX")
                v = pre + D(r.choice([2, 3, 3, 4, 5, 6]))
            elif kind == "rx_number":
                v = r.choice([lambda: D(r.randint(5, 7)), lambda: L(1) + D(r.randint(4, 5)), lambda: "RX" + D(4)])()
            elif kind == "claim_number":
                v = r.choice([lambda: L(2) + D(r.randint(3, 5)), lambda: D(r.randint(5, 6)), lambda: L(1) + D(4) + L(1)])()
            elif kind == "serial_number":
                v = r.choice([lambda: L(2) + D(r.randint(3, 4)), lambda: L(3) + D(3), lambda: L(1) + D(2) + L(2) + D(1)])()
            elif kind == "zip":
                v = r.choice("123456789") + D(4)
            elif kind == "pharmacy_id":
                v = "PH" + D(3)
            else:
                raise KeyError(kind)
            if len(v) >= 2 and v[0] != "0" and self.ok("code", v):
                return v
        raise RuntimeError(kind)

    def name(self) -> str:
        firsts = [f for f in F.FIRST + EXTRA_FIRST if self.ok("name", f)]
        lasts = [x for x in F.LAST + EXTRA_LAST if self.ok("name", x)]
        f = self.rng.choice(firsts)
        return f if self.rng.random() < 0.2 else f"{f} {self.rng.choice(lasts)}"

    def street_address(self) -> str:
        r = self.rng
        for _ in range(1000):
            n = r.choice([r.randint(10, 99), r.randint(100, 999), r.randint(1000, 9999)])
            v = f"{n} {r.choice(F.STREETS + NEW_STREETS)} {r.choice(F.SUFFIXES)}"
            # street names are partitioned too (FDB-v3 / train / test), not only the full address
            st = v.split()[1]
            if self.ok("address", v) and self.ok("street", st):
                return v
        raise RuntimeError("address")

    def place(self, pool) -> str:
        return self.pick("address", pool)

    def money(self, lo, hi, steps=(50, 25, 10, 5)):
        for st in steps:
            cand = [v for v in MONEY_UNIVERSE if lo <= v <= hi and v % st == 0 and self.ok("money", v)]
            if len(cand) >= 3:
                return self.rng.choice(cand)
        raise RuntimeError(f"money {lo}-{hi}")

    def time(self, after=None, before=None) -> str:
        idx = {t: i for i, t in enumerate(TIMES)}
        cand = [t for t in TIMES if self.ok("time", t)
                and (after is None or 2 <= idx[t] - idx[after] <= 16)
                and (before is None or 2 <= idx[before] - idx[t] <= 6)]
        if not cand:
            raise RuntimeError("time")
        return self.rng.choice(cand)

    def value(self, fn: str, key: str, ctx: dict, family: str):
        r = self.rng
        if key in CODE_KEYS:
            return self.code(key, ctx.get("doc_type"))
        if key == "destination":
            return self.pick("city", CITY_UNIVERSE)
        if key == "city":
            return self.pick("city", US_UNIVERSE)
        if key == "date":
            return self.pick("date", DATES)
        if key == "time":
            return self.time()
        if key == "passenger_name":
            return self.name()
        if key == "doc_type":
            return r.choice(list(F.DOC_TYPES))
        if key == "card_type":
            return self.pick("card", F.CARD_TYPES + CARD_EXTRA)
        if key == "amount":
            return self.money(25, 3000)
        if key in ("from_currency", "to_currency"):
            return r.choice(list(F.CURRENCIES))
        if key == "bill_type":
            f = ctx.get("force_bill")
            return r.choice(f) if f else r.choice(BILL_TYPES_A if family == "A" else F.BILL_TYPES)
        if key == "source_account":
            return r.choice(F.ACCOUNTS)
        if key == "bedrooms":
            return r.choice([1, 1, 2, 2, 2, 3, 3, 4])
        if key == "max_price" and fn == "search_apartments":
            return self.money(850, 4800)
        if key == "max_price":
            return self.money(20, 600, (25, 10, 5))
        if key in ("origin_address", "pickup_address"):
            x = r.random()
            if x < 0.45:
                return r.choice(HOMES)
            return self.street_address() if x < 0.8 else self.place(CLINICS)
        if key in ("destination_address", "dropoff_address"):
            return self.place(CLINICS) if r.random() < 0.65 else self.street_address()
        if key == "mode":
            return r.choice(list(F.MODES))
        if key == "query":
            return self.pick("product", AIDS)
        if key == "quantity":
            return r.choice([1, 1, 1, 2, 2, 3, 4])
        if key == "value":
            fname = ctx["filter_name"]
            if fname == "max_price":
                return self.money(850, 4800)
            if fname == "min_bedrooms":
                return r.choice([1, 2, 2, 3, 3, 4])
            if fname == "pets_allowed":
                return True
            return self.pick("neighborhood", F.NEIGHBORHOODS + NEIGHBORHOOD_EXTRA)
        if key == "filter_name":
            return ctx["filter_name"]
        if key == "fulfilment":
            return r.choice(["pickup", "pickup", "delivery"])
        if key == "visit_type":
            return r.choice(["in_person", "in_person", "telehealth"])
        if key == "mobility_aid":
            return r.choice(["wheelchair", "wheelchair", "walker", "none"])
        if key == "service":
            return r.choice(list(T.SERVICES))
        if key == "specialty":
            return self.pick("specialty", SPECIALTIES)
        if key == "device_type":
            return self.pick("device", list(DEVICES))
        if key == "issue":
            return self.pick("issue", DEVICES[ctx["device_type"]])
        raise KeyError((fn, key))


# ----------------------------------------------------------------------------- plans
def b_style(sk: dict, a_skels: list[dict], rng: random.Random) -> dict:
    donors = [s for s in a_skels if s["difficulty"] == sk["difficulty"]
              and min(len(s["calls"]), 3) == min(len(sk["calls"]), 3)] or \
             [s for s in a_skels if s["difficulty"] == sk["difficulty"]]
    d = rng.choice(donors)
    n_vals = sum(len([k for k in c["keys"] if k not in c["dynamic"]]) for c in sk["calls"])
    d_vals = sum(len([k for k in c["keys"] if k not in c["dynamic"]]) for c in d["calls"])
    return {"opener": d["opener"], "fillers": d["fillers"], "pauses": d["pauses"],
            "words": d["words"] + 5 * max(0, n_vals - d_vals), "style_donor": d["id"]}


def pick_context(plan_calls: list[dict], rng: random.Random):
    aids = {c["args"].get("mobility_aid") for c in plan_calls if c["function"] == "book_accessible_ride"}
    walk = any(c["function"] == "calculate_commute" and c["args"].get("mode") in ("walking", "biking")
               for c in plan_calls)
    cand = []
    for text, aid, limits in CONTEXTS:
        if walk and limits:
            continue
        if aids and aid is not None and aid not in aids:
            continue
        if "none" in aids and aid is not None:
            continue
        cand.append((text, aid))
    return rng.choice(cand)[0] if cand else None


def make_plan(idx: int, sk: dict, family: str, split: str, rng: random.Random, part: Partition,
              a_skels: list[dict], sampler_cls=None) -> dict:
    smp = (sampler_cls or Sampler)(rng, part, split)
    calls, used = [], set()
    for ci, c in enumerate(sk["calls"]):
        fn, args = c["function"], {}
        force = sk.get("force", {}).get(ci, {})
        ctx = {"filter_name": c["filter_name"]}
        if isinstance(force.get("bill_type"), list):
            ctx["force_bill"] = force["bill_type"]
        if fn == "update_identity_doc":
            prev = {a["args"]["doc_type"] for a in calls if a["function"] == fn}
            ctx["doc_type"] = rng.choice([d for d in F.DOC_TYPES if d not in prev])
        if fn == "get_exchange_rate":
            other = [x for x in F.CURRENCIES if x != "USD"]
            if rng.random() < 0.7:
                x = rng.choice(other)
                fr, to = ("USD", x) if rng.random() < 0.65 else (x, "USD")
            else:
                fr, to = rng.sample(other, 2)
            ctx.update(from_currency=fr, to_currency=to)
        for k in c["keys"]:
            if k in c["dynamic"]:
                args[k] = c["dynamic"][k]
                continue
            link = c.get("link", {}).get(k)
            if link:
                if link[0] == "copy":
                    v = calls[link[1]]["args"][link[2]]
                else:
                    ref = calls[link[1]]["args"]["time"]
                    v = smp.time(after=ref) if link[0] == "after" else smp.time(before=ref)
                args[k] = v
                continue
            if k in force and not isinstance(force[k], list):
                v = smp.pick("product", AIDS) if force[k] == "aid" else force[k]
                args[k] = v
                continue
            if fn == "search_products" and k == "max_price" and family == "B":
                if rng.random() < 0.5:
                    continue                       # optional budget
            for _ in range(50):
                if k in ("doc_type", "from_currency", "to_currency"):
                    v = ctx[k]
                else:
                    v = smp.value(fn, k, dict(ctx, device_type=args.get("device_type")), family)
                if (fn, k, json.dumps(v)) not in used or vclass(fn, k, args) is None:
                    break
            used.add((fn, k, json.dumps(v)))
            args[k] = v
        if fn == "update_search_filter":
            args = {"filter_name": args["filter_name"], "value": args["value"]}
        calls.append({"function": fn, "args": args})
    # self-corrections: an original value that the user replaces by the reference value
    original, corrected, rollback = {}, {}, []
    for ci, k in sk["rollback"]:
        fn, cur = calls[ci]["function"], calls[ci]["args"][k]
        ctx = {"filter_name": calls[ci]["args"].get("filter_name"), "doc_type": calls[ci]["args"].get("doc_type"),
               "device_type": calls[ci]["args"].get("device_type")}
        o = cur
        for _ in range(200):
            if k in ("from_currency", "to_currency"):
                o = rng.choice([x for x in F.CURRENCIES if x not in (calls[ci]["args"]["from_currency"],
                                                                       calls[ci]["args"]["to_currency"])])
            elif k == "doc_type":
                o = rng.choice([d for d in F.DOC_TYPES if d != cur])
            elif k == "visit_type":
                o = "telehealth" if cur == "in_person" else "in_person"
            elif k == "service":
                o = rng.choice([s for s in T.SERVICES if s != cur])
            else:
                o = smp.value(fn, k, ctx, family)
            if o != cur and not (k in ("origin_address", "destination_address", "pickup_address", "dropoff_address")
                                 and o in HOMES):
                break
        rollback.append({"call": ci, "arg": k, "original": o, "corrected": cur})
        original[k], corrected[k] = o, cur
    style = (b_style(sk, a_skels, rng) if family == "B" else
             {"opener": sk["opener"], "fillers": sk["fillers"], "pauses": sk["pauses"], "words": sk["words"],
              "style_donor": sk["id"]})
    context = pick_context(calls, rng) if (family == "A" or rng.random() < 0.5) else None
    dshort = {"travel_identity": "travel", "finance_billing": "finance", "housing_location": "housing",
              "ecommerce_support": "ecommerce", "health_care": "health", "mobility_home": "mobility"}[sk["domain"]]
    unsupported = None
    if sk["unsupported"]:
        unsupported = rng.choice(UNSUPPORTED_B.get(sk["domain"]) or F.UNSUPPORTED_ASKS[sk["domain"]])
    return {"idx": idx, "item_id": f"{SOURCES[split]}-{family}-{dshort}-{idx:04d}", "skeleton": sk["id"],
            "family": family, "split": split, "tool_set": "fdb12" if family == "A" else "access20",
            "domain": sk["domain"], "difficulty": sk["difficulty"], "features": list(sk["features"]),
            "self_correction": bool(rollback), "rollback": rollback,
            "state_rollback_details": ({"original_param": original, "corrected_param": corrected} if rollback else None),
            "unsupported": unsupported, "calls": calls, "context": context, **style}


def build_plans(bench: dict, part: Partition, split: str, family: str, n: int, seed: int) -> list[dict]:
    a_skels = F.skeletons(bench)
    skels = a_skels if family == "A" else B_SKELETONS
    rng = random.Random(f"{seed}-{split}-{family}")
    order = []
    while len(order) < n:
        r = skels[:]
        rng.shuffle(r)
        order += r
    out = []
    for i, sk in enumerate(order[:n]):
        for t in range(20):        # a skeleton whose constraints cannot be met by this seed is re-drawn
            try:
                out.append(make_plan(i, sk, family, split, random.Random(f"{seed}-{split}-{family}-{i}-{t}"), part,
                                     a_skels))
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError((split, family, sk["id"]))
    return out


# ----------------------------------------------------------------------------- prompt
SPOKEN_ENUM = {
    "fulfilment": {"pickup": "they will pick it up at the pharmacy",
                   "delivery": "they want it delivered to their home"},
    "visit_type": {"in_person": "an in-person visit", "telehealth": "a telehealth (video) visit"},
    "service": {"personal_care": "personal care (say the words 'personal care'; e.g. help with bathing and dressing)",
                "nursing": "a nursing visit", "physiotherapy": "physical therapy (physiotherapy) at home"},
}
ENUM_FIND = {
    "fulfilment": {"pickup": r"\bpick(ing)?[\s-]?(it\s|them\s)?up|\bpickup|\bcollect", "delivery": r"\bdeliver|\bmail(ed)?\b"},
    "visit_type": {"in_person": r"\bin[\s-]person|\bcome in\b|\bat the office", "telehealth": r"\btele\s?health|\bvideo|\bvirtual|\bonline"},
    "service": {"personal_care": r"\bpersonal care", "nursing": r"\bnurs", "physiotherapy": r"\bphysio|\bphysical therap"},
    "mobility_aid": {"wheelchair": r"\bwheel\s?chair", "walker": r"\bwalker\b"},
}


def describe_value(fn, k, v, args) -> str:
    if k in CODE_KEYS:
        return f"{v} (say it as {F.spell(v)})"
    if k == "time":
        return v
    if k in SPOKEN_ENUM:
        return SPOKEN_ENUM[k][v]
    if k == "mobility_aid":
        return {"wheelchair": "a wheelchair", "walker": "a walker", "none": "no mobility aid"}[v]
    return F.describe_value(fn, k, v, args)


def dyn_phrase(v: str) -> str:
    if "pharmacies" in v and v.endswith("pharmacy_id"):
        return "the nearest pharmacy that search finds (no pharmacy name, number or address is said)"
    if "pharmacies" in v:
        return "the nearest pharmacy that search finds (no address is said)"
    if "providers" in v and v.endswith("provider_id"):
        return "the first provider that search finds (no doctor's name is said)"
    if "providers" in v:
        return "that provider's office (no address is said)"
    if v.endswith("order_id"):
        return "the delivery that the refill creates (no order number is said)"
    return F.dyn_phrase(v)


def describe_call(c: dict, calls: list, ci: int, link: dict) -> str:
    fn, a = c["function"], c["args"]
    d = lambda k: (dyn_phrase(a[k]) if str(a[k]).startswith("$RESULT") else describe_value(fn, k, a[k], a))
    same = lambda k: " (the same day; repeating the date is optional)" if link.get(k, ("",))[0] == "copy" else ""
    if fn == "find_pharmacy":
        return (f"find pharmacies near {d('city')}" if "city" in a else f"find pharmacies near ZIP code {d('zip')}")
    if fn == "refill_prescription":
        ph = d("pharmacy_id") if str(a["pharmacy_id"]).startswith("$RESULT") else \
            f"their usual pharmacy, store number {d('pharmacy_id')}"
        return f"refill prescription number {d('rx_number')} at {ph}; {d('fulfilment')}" + \
            (" (saying 'pick up' is optional)" if a["fulfilment"] == "pickup" else "")
    if fn == "find_provider":
        return f"find a {a['specialty']} in {d('city')}"
    if fn == "book_medical_appointment":
        vt = d("visit_type") + (" (saying it is in person is optional)" if a["visit_type"] == "in_person" else "")
        return f"book an appointment with {d('provider_id')} on {d('date')} at {a['time']}, as {vt}"
    if fn == "check_claim_status":
        return f"check the status of insurance claim {d('claim_number')}"
    if fn == "book_accessible_ride":
        pu = "the same place they were dropped off" if link.get("pickup_address") else d("pickup_address")
        do = "back to where the first ride picked them up" if link.get("dropoff_address") else d("dropoff_address")
        aid = a["mobility_aid"]
        aid_s = {"wheelchair": "; the user rides in a wheelchair (mention the wheelchair)",
                 "walker": "; the user uses a walker (mention the walker)",
                 "none": " (do NOT mention a wheelchair or a walker)"}[aid]
        if link.get("mobility_aid"):
            aid_s = ""
        when = f"on {d('date')}{same('date')}, picked up at {a['time']}"
        if link.get("time", ("",))[0] == "before":
            when += " (before the appointment)"
        lead = "book a return accessible ride" if link.get("pickup_address") else "book an accessible ride"
        if link.get("pickup_address"):
            return f"{lead} {pu}, {do}, {when}"
        return f"{lead} from {pu} to {do} {when}{aid_s}"
    if fn == "schedule_home_care":
        return f"schedule a home care visit for {d('service')} on {d('date')} at {a['time']}"
    if fn == "request_equipment_repair":
        return (f"request a repair for their {a['device_type']}, serial number {d('serial_number')}; the problem: "
                f"\"{a['issue']}\" (say the problem in these words)")
    if fn == "track_order" and str(a["order_id"]).startswith("$RESULT"):
        return f"track {d('order_id')}"
    if fn == "calculate_commute" and str(a["destination_address"]).startswith("$RESULT"):
        return f"ask how long the commute is by {d('mode')} from {d('origin_address')} to {d('destination_address')}"
    return F.describe_call(c)


def style_examples(plan: dict, bench: dict, k: int) -> list[str]:
    rng = random.Random(f"style-{plan['split']}-{plan['family']}-{plan['idx']}")
    pool = [s for s in bench["scenarios"] if s["id"] != plan["style_donor"]
            and (plan["family"] == "B" or s["domain"] == plan["domain"])]
    feats = set(plan["features"]) | ({"SELF_CORRECTION"} if plan["self_correction"] else set())
    pool.sort(key=lambda s: (-len(feats & set(s["disfluency_features"])), rng.random()))
    return [s["dialogue"][1]["user"] for s in pool[:k]]


A_THEME = {
    "travel_identity": "Theme: the trip is to visit family (for example a daughter, a brother or the grandchildren); "
                       "do not name anyone except a given passenger.",
    "housing_location": "Theme: in passing, the user mentions needing a step-free home (an elevator or a ground "
                        "floor) close to a clinic or public transit; this is background and adds no search value.",
    "ecommerce_support": "Theme: the user shops for mobility or daily-living aids.",
    "finance_billing": "Theme: the user manages medical and household bills from home.",
}


GEN_SYSTEM_PROMPT = F.SYSTEM_PROMPT.replace(
    "- Say every ID, order number, item number or document number letter by letter with hyphens exactly as given "
    "(e.g. 'Q-7-4-K').\n",
    "- Say every ID, order number, item number, document number, prescription number, claim number, serial number, "
    "store number or ZIP code letter by letter (digit by digit) with hyphens exactly as given (e.g. 'Q-7-4-K').\n"
    "- Write clock times exactly as given, like '9:30 AM' or '2:00 PM'.\n"
    "- When a user context is given (for example a disability or mobility need), mention it at most once, plainly "
    "and respectfully, as the user would say it about themselves; it never adds a request, and it is not given as "
    "the reason for an unrelated request.\n")
assert GEN_SYSTEM_PROMPT != F.SYSTEM_PROMPT


def user_prompt(plan: dict, bench: dict, k: int, skel_links: list[dict]) -> str:
    L = [f"Domain: {DOMAIN_DESC[plan['domain']]}.", "",
         "Style examples from the benchmark (match their tone and disfluency density; do NOT reuse their "
         "wording, situations or values):"]
    L += [f'{i + 1}. "{ex}"' for i, ex in enumerate(style_examples(plan, bench, k))]
    if plan["family"] == "A" and A_THEME.get(plan["domain"]):
        L += ["", A_THEME[plan["domain"]]]
    if plan["context"]:
        L += ["" if plan["family"] == "B" or not A_THEME.get(plan["domain"]) else "", f"User context (background only, mention it briefly in the user's own words): the user "
                  f"{plan['context']}."]
    L += ["", "Write a NEW script. The user asks for these actions, in this order:"]
    L += [f"{i + 1}. {describe_call(c, plan['calls'], i, skel_links[i])}" for i, c in enumerate(plan["calls"])]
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
        L.append("Also include: " + "; ".join(F.FEATURE_DEF[f] for f in plan["features"]) + ".")
    if plan["opener"]:
        L.append(f'Open the script the way a casual speaker would, in the style of "{plan["opener"]}".')
    L.append(f"Use about {max(plan['fillers'], 1)} filler words (um, uh, hmm, like, you know) and about "
             f"{max(plan['pauses'], 1)} pauses written as '...'. Length: about {plan['words']} words.")
    L += ["", "Also write \"ai\": the assistant's one-sentence spoken reply saying what it will do now "
              "(e.g. \"I'll check the status of that order for you right away.\").",
          'Return {"user": "<script>", "ai": "<reply>"}.']
    return "\n".join(L)


def skel_links(plan: dict) -> list[dict]:
    sk = next((s for s in B_SKELETONS if s["id"] == plan["skeleton"]), None)
    return [c.get("link", {}) for c in sk["calls"]] if sk else [{} for _ in plan["calls"]]


# ----------------------------------------------------------------------------- validation
_PAD = {"function": "track_order", "args": {"order_id": "X1"}}
PRODUCERS = {"pharmacy_id": {"find_pharmacy"}, "provider_id": {"find_provider"},
             "order_id": {"refill_prescription"}, "address": {"find_pharmacy", "find_provider", "search_apartments"},
             "product_id": {"search_products"}}


def schema_errors(calls: list) -> list[str]:
    if not isinstance(calls, list) or not calls:
        return ["reference must be a non-empty list"]
    errs = []
    for i, c in enumerate(calls):
        fn, args = c.get("function"), c.get("args")
        if fn not in T.TOOL_NAMES:
            errs.append(f"call {i}: unknown function {fn!r}")
            continue
        if fn not in NEW:          # FDB-v3 tools: fdb_train's checks, unchanged
            errs += [e for e in F.schema_errors([_PAD] * i + [c]) if e.startswith(f"call {i}:")]
        else:
            if set(c) - {"function", "args"} or not isinstance(args, dict):
                errs.append(f"call {i}: bad keys {sorted(c)}")
                continue
            props = PROPS[fn]
            for k, v in args.items():
                if k not in props:
                    errs.append(f"call {i}: {fn} has no argument {k!r}")
                elif isinstance(v, str) and v.startswith("$RESULT"):
                    m = re.fullmatch(r"\$RESULT_(\d+)\.[A-Za-z_][A-Za-z0-9_.\[\]]*", v)
                    if not m or int(m.group(1)) >= i:
                        errs.append(f"call {i}: bad dynamic reference {k}={v!r}")
                elif not (isinstance(v, str) and v.strip()):
                    errs.append(f"call {i}: {fn}.{k}={v!r} is not a valid string")
            miss = [k for k, (_, req) in props.items() if req and k not in args]
            if miss:
                errs.append(f"call {i}: {fn} missing required {miss}")
            if fn == "find_pharmacy" and len(set(args) & {"city", "zip"}) != 1:
                errs.append(f"call {i}: find_pharmacy needs exactly one of city/zip")
            for k, allowed in (("fulfilment", T.FULFILMENTS), ("visit_type", T.VISIT_TYPES),
                               ("mobility_aid", T.MOBILITY_AIDS), ("service", T.SERVICES)):
                if k in args and args[k] not in allowed:
                    errs.append(f"call {i}: {k} {args[k]!r}")
            if "zip" in args and not re.fullmatch(r"[1-9]\d{4}", str(args["zip"])):
                errs.append(f"call {i}: zip {args['zip']!r}")
            if "time" in args and args["time"] not in TIMES:
                errs.append(f"call {i}: time {args['time']!r}")
        # every dynamic reference points to an earlier call that produces that field
        for k, v in (args or {}).items():
            if isinstance(v, str) and v.startswith("$RESULT"):
                m = re.match(r"\$RESULT_(\d+)\.(.*)$", v)
                if not m or int(m.group(1)) >= i:
                    continue
                src = calls[int(m.group(1))]
                leaf = re.split(r"[.\[\]]", m.group(2))[-1]
                want = next((p for f, p in PRODUCERS.items() if leaf.endswith(f)), None)
                if want and src["function"] not in want:
                    errs.append(f"call {i}: {v} does not come from a {sorted(want)} call")
                if leaf == "order_id" and src["args"].get("fulfilment") != "delivery":
                    errs.append(f"call {i}: order_id reference needs a delivery refill")
    return sorted(set(errs), key=errs.index)


def _time_pat(v: str) -> str:
    h, rest = v.split(":")
    mm, ap = rest.split()
    am = r"(a\.?\s?m\.?|in the morning)" if ap == "AM" else r"(p\.?\s?m\.?|in the (afternoon|evening))"
    if mm == "00":
        noon = r"|\bnoon\b" if v == "12:00 PM" else ""
        return rf"\b{h}(:00)?\s?{am}{noon}"
    return rf"\b{h}:{mm}\s?{am}"


def find(text: str, fn: str, k: str, v) -> list[int]:
    low = text.lower()
    if k in CODE_KEYS_NEW:
        pats = [r"(?<![a-z0-9-])" + re.escape("-".join(F.compact(v))) + r"(?![a-z0-9-])"]
    elif k == "time":
        pats = [_time_pat(v)]
    elif k in ENUM_FIND and v in ENUM_FIND[k]:
        pats = [ENUM_FIND[k][v]]
    elif k in ("specialty", "device_type", "issue", "pickup_address", "dropoff_address"):
        s = re.sub(r"^(the|my) ", "", str(v).lower())
        pats = [re.escape(s).replace(r"\ ", r"[\s-]+").replace("'", "['’]?") + r"(s|es)?\b"]
    else:
        return F.find(text, fn, k, v)
    return sorted(m.start() for p in pats for m in re.finditer(p, low))


ACTION_WORDS = {   # each new-tool request must name its action in words (not only its values)
    "find_pharmacy": r"\bpharmac|\bdrug ?store",
    "refill_prescription": r"\brefill|\bprescription|\bmeds\b|\bmedication|\bmedicine|\brx\b",
    "find_provider": r".",                               # the specialty itself names it
    "book_medical_appointment": r"\bappointment|\bvisit|\bbook|\bschedule|\bsee (him|her|them|the doctor)",
    "check_claim_status": r"\bclaim",
    "book_accessible_ride": r"\bride|\bpick me up|\btransport|\bvan\b|\bpickup|\bpick up",
    "schedule_home_care": r"\bvisit|\bcare\b|\bnurs|\baide\b|\bsession|\btherap|\bphysio|\bcome (by|over|in)",
    "request_equipment_repair": r"\brepair|\bfix|\bbroken|\btechnician|\bservice|\blook at",
}


# fdb_train's rule: the original's first mention precedes the corrected value's LAST mention. The v2 test builder sets
# this to True (first mention of the original before the FIRST mention of the corrected value); v1 output unchanged.
STRICT_ROLLBACK = False


def is_default(fn: str, k: str, v) -> bool:
    return fn in NEW and T.DEFAULTS.get(fn, {}).get(k, object()) == v


def script_errors(text: str, plan: dict, phrases: list) -> list[str]:
    errs = []
    if not 40 <= len(text) <= 1400:
        errs.append(f"length {len(text)}")
    if re.search(r"\$RESULT|[{}\[\]<>]|\bUser:|\bAssistant:|\(|\*", text):
        errs.append("markup or stage direction in script")
    low = F.norm(text)
    rb_keys = {(rb["call"], rb["arg"]) for rb in plan["rollback"]}
    links = skel_links(plan)
    for ci, c in enumerate(plan["calls"]):
        fn = c["function"]
        for k, v in c["args"].items():
            if isinstance(v, str) and v.startswith("$RESULT"):
                continue
            if k == "quantity" and v == 1:
                continue
            if k == "mode" and v == "driving" and any(str(x).startswith("$RESULT") for x in c["args"].values()):
                continue
            if k in links[ci]:          # copied / derived from an earlier call: stated there, or "same day"
                if links[ci][k][0] == "copy":
                    continue
            if is_default(fn, k, v) and (ci, k) not in rb_keys:
                continue
            if not find(text, fn, k, v):
                errs.append(f"{fn}.{k}={v!r} not stated")
        if fn == "search_apartments" and "bedrooms" not in c["args"] and re.search(r"bedroom", low) and not any(
                cc["args"].get("filter_name") == "min_bedrooms" or "bedrooms" in cc["args"] for cc in plan["calls"]):
            errs.append("search_apartments: bedrooms mentioned but not in the reference")
        # closed vocabulary of the new tools: the other value must not be said (unless self-corrected)
        for k in ("fulfilment", "visit_type"):
            if k in c["args"] and (ci, k) not in rb_keys:
                other = [p for val, p in ENUM_FIND[k].items() if val != c["args"][k]]
                if any(re.search(p, text.lower()) for p in other):
                    errs.append(f"{fn}.{k}: the other option is mentioned")
        if fn in ACTION_WORDS and not re.search(ACTION_WORDS[fn], low):
            errs.append(f"{fn}: the action is not named")
        if fn == "refill_prescription" and not str(c["args"]["pharmacy_id"]).startswith("$RESULT") and \
                not re.search(r"\b(pharmacy|store|drugstore)\b", low):
            errs.append("stated pharmacy_id without the word pharmacy/store")
    aids = {c["args"]["mobility_aid"] for c in plan["calls"] if c["function"] == "book_accessible_ride"}
    for aid in ("wheelchair", "walker"):
        if aids and aid not in aids and re.search(ENUM_FIND["mobility_aid"][aid], text.lower()):
            errs.append(f"mobility aid {aid} mentioned but the ride is for {sorted(aids)}")
    for rb in plan["rollback"]:
        fn = plan["calls"][rb["call"]]["function"]
        po = find(text, fn, rb["arg"], rb["original"])
        pc = find(text, fn, rb["arg"], rb["corrected"])
        if not po:
            errs.append(f"self-correction original {rb['arg']}={rb['original']!r} not stated")
        elif not pc or po[0] > (pc[0] if STRICT_ROLLBACK else pc[-1]):
            errs.append(f"self-correction order wrong for {rb['arg']}")
    for pat, label in phrases:
        if re.search(pat, low if not pat.startswith("(?<![a-z0-9-])") else text.lower()):
            errs.append(f"blocked value in script: {label}")
    return errs


def plan_values(plan: dict):
    """(class, value, where) of every open value of a plan, self-correction originals included."""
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


def value_errors(plan: dict, part: Partition) -> list[str]:
    errs = F.value_errors(plan, part.block_values)      # fdb_train's own FDB-v3 check (open_keys, norm_value)
    for cls, v, where in plan_values(plan):
        if not part.ok(plan["split"], cls, v):
            errs.append(f"{where}={v!r} is not in the {plan['split']} partition of {cls}")
        if cls == "address" and re.match(r"\d+ ", str(v)) and not part.ok(plan["split"], "street", str(v).split()[1]):
            errs.append(f"{where}={v!r}: street name not in the {plan['split']} partition")
    return errs


def value_phrases(plans: list[dict]) -> list[tuple[str, str]]:
    """Regexes for the open values of `plans` (to keep them out of the other split's scripts)."""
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
            elif cls == "address" and not vkey(cls, v).startswith("closed:"):
                s = re.sub(r"^(the|my) ", "", F.norm(v))
                out.add((r"\b" + re.escape(s) + r"\b", f"address {v}"))
                if re.match(r"\d+ ", str(v)) and str(v).split()[1] in NEW_STREETS:
                    out.add((r"\b" + re.escape(F.norm(str(v).split()[1])) + r"\b", f"street {str(v).split()[1]}"))
    return sorted(out)


def max_similarity(text: str, corpus: list[tuple[str, str]], both: bool = False) -> tuple[float, str | None]:
    best, who = 0.0, None
    a = text.lower()
    for sid, t in corpus:
        for x, y in ((a, t), (t, a)) if both else ((a, t),):
            sm = F.difflib.SequenceMatcher(None, x, y, autojunk=False)
            if sm.real_quick_ratio() <= best or sm.quick_ratio() <= best:
                continue
            r = sm.ratio()
            if r > best:
                best, who = r, sid
    return best, who


# ----------------------------------------------------------------------------- generation
def load_cfg(path=CFG_PATH) -> dict:
    return yaml.safe_load(open(path))


def load_v1(cfg) -> list[dict]:
    from hbf.common.schema import read_manifest
    return read_manifest(REPO / cfg["fdb_train_v1"])


def make_partition(cfg, bench, v1) -> Partition:
    return Partition(bench, v1, cfg["partition_salt"], cfg["test_frac"])


def all_plans(cfg, bench, part) -> dict:
    out = {}
    for split in ("test", "train"):
        for fam in ("A", "B"):
            out[(split, fam)] = build_plans(bench, part, split, fam, cfg["n_plans"][split][fam], cfg["seed"])
    return out


def clean_script(s: str) -> str:
    s = F.clean_script(s)
    return s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')


def to_record(plan, out, gen, sim_fdb, sim_cross) -> dict:
    meta = {
        "example_id": plan["item_id"], "domain": plan["domain"], "difficulty": plan["difficulty"],
        "disfluency_features": plan["features"] + (["SELF_CORRECTION"] if plan["self_correction"] else []),
        "num_expected_calls": len(plan["calls"]), "state_rollback_test": plan["self_correction"],
        "state_rollback_details": plan["state_rollback_details"],
        "unsupported_request": plan["unsupported"],
        "has_dynamic_args": any(str(v).startswith("$RESULT") for c in plan["calls"] for v in c["args"].values()),
        "expected_intent": out["ai"], "text_is_script": True, "skeleton_id": plan["skeleton"],
        "generator": gen, "max_char_similarity_fdb_v3": round(sim_fdb[0], 4), "most_similar_fdb_v3": sim_fdb[1],
        "tool_set": plan["tool_set"], "scenario_family": plan["family"],
        "accessibility_context": plan["context"], "style_donor": plan["style_donor"],
        "max_char_similarity_cross": round(sim_cross[0], 4), "most_similar_cross": sim_cross[1],
    }
    return record(plan["item_id"], SOURCES[plan["split"]], "text", out["user"], plan["calls"], plan["split"], None,
                  meta)


def generate(client, cfg, plans, bench, phrases, cross, both, work: Path, tag: str) -> tuple[list[dict], dict]:
    tests = F.test_scripts(bench)
    g = cfg["generation"]
    sys_sha = hashlib.sha256(GEN_SYSTEM_PROMPT.encode()).hexdigest()[:16]
    log = work / f"attempts_{tag}.jsonl"
    log.write_text("")

    def one(plan, attempt):
        prompt = user_prompt(plan, bench, cfg["n_style_examples"], skel_links(plan))
        seed = cfg["seed"] + 1_000_000 * attempt + plan["idx"] + (500_000 if plan["family"] == "B" else 0)
        try:
            r = client.chat.completions.create(
                model=cfg["llm"]["served_name"], seed=seed, temperature=g["temperature"], top_p=g["top_p"],
                max_tokens=g["max_tokens"],
                messages=[{"role": "system", "content": GEN_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                response_format={"type": "json_schema", "json_schema": {"name": "scenario", "schema": F.OUT_SCHEMA}},
                extra_body={"chat_template_kwargs": g.get("chat_template_kwargs", {})})
            out = json.loads(r.choices[0].message.content)
            out = {"user": clean_script(out["user"]), "ai": clean_script(out["ai"])}
        except Exception as e:  # noqa: BLE001 - logged and retried
            return plan, None, [f"llm error: {type(e).__name__}: {e}"[:300]], prompt, seed, None, None
        errs = script_errors(out["user"], plan, phrases)
        sim = F.max_similarity(out["user"], tests)
        if sim[0] >= cfg["similarity_drop"]:
            errs.append(f"near-duplicate of FDB-v3 {sim[1]} (ratio {sim[0]:.3f})")
        simx = max_similarity(out["user"], cross, both=both) if cross else (0.0, None)
        if simx[0] >= cfg["similarity_drop"]:
            errs.append(f"near-duplicate of {simx[1]} (ratio {simx[0]:.3f})")
        return plan, out, errs, prompt, seed, sim, simx

    done, pending, stats = {}, list(plans), Counter()
    for attempt in range(cfg["attempts"]):
        if not pending:
            break
        with ThreadPoolExecutor(cfg["concurrency"]) as ex:
            res = list(ex.map(lambda p: one(p, attempt), pending))
        with open(log, "a") as f:
            for plan, out, errs, prompt, seed, sim, simx in res:
                f.write(json.dumps({"item_id": plan["item_id"], "attempt": attempt, "seed": seed, "out": out,
                                    "errors": errs}, ensure_ascii=False) + "\n")
                for e in errs:
                    stats[re.sub(r"[=:].*", "", e)] += 1
                if not errs:
                    gen = {"model": cfg["llm"]["hf_id"], "served_name": cfg["llm"]["served_name"],
                           "prompt_version": PROMPT_VERSION, "system_prompt_sha256_16": sys_sha, "prompt": prompt,
                           "seed": seed, "attempt": attempt, "plan_seed": cfg["seed"],
                           "temperature": g["temperature"], "top_p": g["top_p"], "thinking": False}
                    done[(plan["family"], plan["idx"])] = to_record(plan, out, gen, sim, simx)
        pending = [p for p, out, errs, *_ in res if errs]
        print(f"[fdb_access:{tag}] attempt {attempt}: valid {len(done)}/{len(plans)}, retrying {len(pending)}",
              flush=True)
    return done, {"plans": len(plans), "valid": len(done), "dropped_plans": len(pending),
                  "error_counts": dict(stats.most_common())}


def select(done: dict, family: str, target: int | None, seen: set) -> list[dict]:
    out = []
    for key in sorted(k for k in done if k[0] == family):
        r = done[key]
        n = F.norm(r["text"])
        if n in seen:
            continue
        seen.add(n)
        out.append(r)
        if target and len(out) >= target:
            break
    return out


def run(cfg: dict, limit: int | None, base_url: str) -> dict:
    from openai import OpenAI

    bench = F.load_bench(cfg)
    v1 = load_v1(cfg)
    part = make_partition(cfg, bench, v1)
    plans = all_plans(cfg, bench, part)
    for key, ps in plans.items():
        for p in ps:
            e = schema_errors(p["calls"]) + value_errors(p, part)
            assert not e, (p["item_id"], e)
    if limit:
        q = max(1, limit // 4)
        plans = {k: v[:q] for k, v in plans.items()}
    work = (DATA_DIR / "dryrun" / "fdb_access_v1") if limit else (DATA_DIR / "data_work" / "fdb_access_v1")
    work.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=base_url, api_key="local", timeout=600)
    fdb_phrases = F.test_blocklist(bench)["phrases"]
    test_plans = plans[("test", "A")] + plans[("test", "B")]
    train_plans = plans[("train", "A")] + plans[("train", "B")]
    summary = {}

    # 1) test: vs FDB-v3 and fdb_train_v1 scripts; scripts must not state any train value
    v1_corpus = [(r["item_id"], r["text"].lower()) for r in v1]
    done_te, summary["test"] = generate(client, cfg, test_plans, bench, fdb_phrases + value_phrases(train_plans),
                                        v1_corpus, False, work, "test")
    seen = set()
    tgt = cfg["target"]["test"]
    test_recs = select(done_te, "A", None if limit else tgt["A"], seen) + \
        select(done_te, "B", None if limit else tgt["B"], seen)
    if not limit and (sum(r["meta"]["scenario_family"] == "A" for r in test_recs) < tgt["A"]
                      or sum(r["meta"]["scenario_family"] == "B" for r in test_recs) < tgt["B"]):
        raise RuntimeError(f"test short: {Counter(r['meta']['scenario_family'] for r in test_recs)}")
    test_ids = {r["item_id"] for r in test_recs}
    kept_test_plans = [p for p in test_plans if p["item_id"] in test_ids]

    # 2) train: vs FDB-v3 and the kept test scripts (both directions); no test value in a train script
    test_corpus = [(r["item_id"], r["text"].lower()) for r in test_recs]
    done_tr, summary["train"] = generate(client, cfg, train_plans, bench,
                                         fdb_phrases + value_phrases(kept_test_plans), test_corpus, True, work, "train")
    seen = {F.norm(r["text"]) for r in test_recs} | {F.norm(r["text"]) for r in v1}
    tt = cfg["target"]["train"]
    train_recs = select(done_tr, "A", None if limit else tt["A"], seen) + \
        select(done_tr, "B", None if limit else tt["B"], seen)
    if not limit and len(train_recs) < tt["A"] + tt["B"]:
        print(f"[fdb_access] WARNING train short: {Counter(r['meta']['scenario_family'] for r in train_recs)}")
    write(output_path("fdb_access_test", 1, limit), test_recs, check_files=False)
    write(output_path("fdb_train_access", 1, limit), train_recs, check_files=False)
    summary["written"] = {"test": dict(Counter(r["meta"]["scenario_family"] for r in test_recs)),
                          "train": dict(Counter(r["meta"]["scenario_family"] for r in train_recs))}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


# ----------------------------------------------------------------------------- stats / re-check (CPU)
def manifest_values(recs: list[dict]) -> dict:
    out = defaultdict(set)
    for r in recs:
        for c in r["reference"]:
            for k, v in c["args"].items():
                if isinstance(v, str) and v.startswith("$RESULT"):
                    continue
                cls = vclass(c["function"], k, c["args"])
                if cls and not vkey(cls, v).startswith("closed:"):
                    out[cls].add(vkey(cls, v))
                    if cls == "name":
                        out["name_token"].update(F.norm(v).split())
                    if cls == "address" and re.match(r"\d+ ", str(v)):
                        out["street"].add(F.norm(str(v).split()[1]))
        rb = r["meta"].get("state_rollback_details")
        if rb:
            fake = {"meta": {}, "reference": [{"function": next(
                (c["function"] for c in r["reference"] if set(rb["original_param"]) & set(c["args"])),
                r["reference"][0]["function"]), "args": dict(rb["original_param"], filter_name=next(
                    (c["args"].get("filter_name") for c in r["reference"] if c["args"].get("filter_name")), None))}]}
            for k2, s2 in manifest_values([fake]).items():
                out[k2] |= s2
    return out


def bench_values(bench) -> dict:
    recs = [{"reference": s["expected_tool_calls"], "meta": {"state_rollback_details": s.get("state_rollback_details")}}
            for s in bench["scenarios"]]
    return manifest_values(recs)


def stats(paths: list[str]) -> dict:
    from hbf.common.schema import read_manifest
    cfg = load_cfg()
    bench = F.load_bench(cfg)
    v1 = load_v1(cfg)
    sets = {Path(p).stem: read_manifest(p) for p in paths}
    out = {}
    for name, recs in sets.items():
        meta = [r["meta"] for r in recs]
        n = len(recs)
        out[name] = {
            "n": n,
            "family": dict(Counter(m["scenario_family"] for m in meta)),
            "tool_set": dict(Counter(m["tool_set"] for m in meta)),
            "family_domain": dict(sorted(Counter(f"{m['scenario_family']}/{m['domain']}" for m in meta).items())),
            "family_difficulty": dict(sorted(Counter(f"{m['scenario_family']}/{m['difficulty']}" for m in meta).items())),
            "family_calls": dict(sorted(Counter(f"{m['scenario_family']}/{m['num_expected_calls']}" for m in meta).items())),
            "features": dict(Counter(f for m in meta for f in m["disfluency_features"])),
            "self_correction": sum(bool(m["state_rollback_test"]) for m in meta),
            "unsupported": sum(bool(m["unsupported_request"]) for m in meta),
            "dynamic_args": sum(m["has_dynamic_args"] for m in meta),
            "with_context": sum(bool(m["accessibility_context"]) for m in meta),
            "functions": dict(sorted(Counter(c["function"] for r in recs for c in r["reference"]).items())),
            "max_sim_fdb_v3": max(m["max_char_similarity_fdb_v3"] for m in meta),
            "max_sim_cross": max(m["max_char_similarity_cross"] for m in meta),
            "skeletons": len({m["skeleton_id"] for m in meta}),
            "schema_failures": sum(bool(schema_errors(r["reference"])) for r in recs),
            **{k: v for k, v in F.text_stats([r["text"] for r in recs]).items() if k != "n"},
        }
    # independent disjointness re-check from the written files (value classes; closed vocab excluded)
    vals = {"fdb_v3": bench_values(bench), "fdb_train_v1": manifest_values(v1)}
    vals.update({k: manifest_values(v) for k, v in sets.items()})
    dis = {}
    names = list(vals)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if {a, b} == {"fdb_v3", "fdb_train_v1"}:
                continue
            if "test" not in a + b and "fdb_v3" not in (a, b):
                continue            # train vs train may share
            shared = {cls: sorted(vals[a][cls] & vals[b][cls])[:5] for cls in set(vals[a]) | set(vals[b])
                      if vals[a][cls] & vals[b][cls]}
            dis[f"{a} & {b}"] = {cls: len(vals[a][cls] & vals[b][cls]) for cls in shared} or "disjoint"
            if shared:
                dis[f"{a} & {b} examples"] = shared
    out["disjointness"] = dis
    out["distinct_values"] = {k: {cls: len(s) for cls, s in sorted(v.items())} for k, v in vals.items()}
    # test vs train / fdb_train_v1 script similarity, both directions
    te = next((v for k, v in sets.items() if "test" in k), None)
    if te:
        corpus = [(r["item_id"], r["text"].lower()) for k, v in sets.items() if "test" not in k for r in v] + \
                 [(r["item_id"], r["text"].lower()) for r in v1]
        per = sorted((max_similarity(r["text"], corpus, both=True) + (r["item_id"],) for r in te), key=lambda x: x[0])
        rs = [x[0] for x in per]
        q = lambda f: round(rs[min(len(rs) - 1, int(f * len(rs)))], 4)
        out["test_vs_all_train_max_similarity"] = {
            "per_test_item_max": {"median": q(0.5), "p95": q(0.95), "max": round(rs[-1], 4), "n": len(rs)},
            "worst": [{"ratio": round(x[0], 4), "train_item": x[1], "test_item": x[2]} for x in per[-3:][::-1]]}
        per_f = [max_similarity(r["text"], F.test_scripts(bench))[0] for k, v in sets.items() for r in v]
        per_f.sort()
        out["vs_fdb_v3_max_similarity"] = {"median": round(per_f[len(per_f) // 2], 4),
                                           "p95": round(per_f[int(0.95 * len(per_f))], 4), "max": round(per_f[-1], 4)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", nargs="+", help="statistics + disjointness re-check of written manifests")
    ap.add_argument("--plans", type=int, help="print the first N plans and prompts of every split x family (no LLM)")
    args = ap.parse_args(argv)
    if args.stats:
        print(json.dumps(stats(args.stats), indent=1, ensure_ascii=False))
    if args.plans:
        cfg = load_cfg()
        bench = F.load_bench(cfg)
        part = make_partition(cfg, bench, load_v1(cfg))
        for key, ps in all_plans(cfg, bench, part).items():
            for p in ps[: args.plans]:
                print(key, p["item_id"], json.dumps(p["calls"]), p["rollback"])
                print(user_prompt(p, bench, cfg["n_style_examples"], skel_links(p)))
                print("-" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
