"""FDB-Access: FDB-v3's 12 tools plus 8 accessibility tools (Health; Mobility & home), with a deterministic mock
registry.

    from hbf.envs import fdb_access_tools as A
    A.openai_tools(access=True)          # 20 schemas (access=False: the 12 FDB-v3 schemas, unchanged)
    reg = A.AccessMockAPIRegistry(latency_profile="instant")
    reg.call("find_pharmacy", city="Dayton")
    A.coerce_args("book_accessible_ride", raw)   # like hbf.envs.fdb_offline.coerce_args, over the 20 tools
    A.SYSTEM_PROMPT_ACCESS               # FDB-v3 prompt with "20 APIs across 6 domains (...)"

* The 12 FDB-v3 schemas and prompt come from `hbf.envs.fdb_tools` (verbatim copies of the FDB-v3 agent); the 8 new
  schemas use the same (name, description, [(arg, type, description, required, default)]) format and FDB-v3's
  description style ("MANDATORY tool to ..." for the actions).
* `AccessMockAPIRegistry` subclasses FDB-v3's `mock_apis.MockAPIRegistry` (imported from the read-only clone through
  sys.path, never copied) and only extends `FUNCTIONS`; the 12 original mocks are FDB-v3's own functions.
* Mock results are deterministic: IDs, prices, distances and times are derived from sha256 of the (normalised)
  arguments, never from `random` or the clock.
* `$RESULT` chaining, as search_products -> add_to_cart in FDB-v3: `find_pharmacy` returns `pharmacies[*].pharmacy_id`
  (nearest first) and `.address`; `find_provider` returns `providers[*].provider_id` (first = earliest available) and
  `.address`; `refill_prescription` with fulfilment "delivery" returns an `order_id` that `track_order` accepts.
  References in manifests look like "$RESULT_0.pharmacies[0].pharmacy_id", "$RESULT_0.providers[0].address",
  "$RESULT_1.order_id"; hbf.grpo.reward_agentic.dynamic_ok checks such values against the replayed results by leaf key.
* Optional arguments with defaults (like calculate_commute.mode): refill_prescription.fulfilment = "pickup",
  book_medical_appointment.visit_type = "in_person", book_accessible_ride.mobility_aid = "none". find_pharmacy takes
  `city` or `zip` (both optional in the schema; the mock needs one of them).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys

from hbf.envs import fdb_tools
from hbf.common.io_utils import FDB_V3

sys.path.insert(0, str(FDB_V3))
from mock_apis import MockAPIRegistry  # noqa: E402  (read-only FDB-v3 clone)

_OLD_DOMAINS = "You have access to 12 APIs across 4 domains (Travel, Finance, Housing, E-Commerce). "
_NEW_DOMAINS = ("You have access to 20 APIs across 6 domains (Travel, Finance, Housing, E-Commerce, Health, "
                "Mobility & Home). ")
assert _OLD_DOMAINS in fdb_tools.SYSTEM_PROMPT
SYSTEM_PROMPT_ACCESS = fdb_tools.SYSTEM_PROMPT.replace(_OLD_DOMAINS, _NEW_DOMAINS)

FULFILMENTS = ("pickup", "delivery")
VISIT_TYPES = ("in_person", "telehealth")
MOBILITY_AIDS = ("wheelchair", "walker", "none")
SERVICES = ("personal_care", "nursing", "physiotherapy")
DOMAINS = {"find_pharmacy": "Health", "refill_prescription": "Health", "find_provider": "Health",
           "book_medical_appointment": "Health", "check_claim_status": "Health",
           "book_accessible_ride": "Mobility & Home", "schedule_home_care": "Mobility & Home",
           "request_equipment_repair": "Mobility & Home"}

# (name, description, [(arg, json_type, arg_description, required, default)])  -- same format as fdb_tools._TOOLS
ACCESS_TOOLS = [
    ("find_pharmacy", "Find pharmacies near a city or ZIP code. Results are sorted by distance, nearest first.", [
        ("city", "string", "City to search in, e.g. 'Springfield'. Give city or zip", False, None),
        ("zip", "string", "5-digit ZIP code, e.g. '12345'. Give city or zip", False, None),
    ]),
    ("refill_prescription", "MANDATORY tool to refill a prescription at a pharmacy. Execute this tool immediately when the user asks for a refill.", [
        ("rx_number", "string", "The prescription (Rx) number on the label", True, None),
        ("pharmacy_id", "string", "ID of the pharmacy, as returned by find_pharmacy", True, None),
        ("fulfilment", "string", "'pickup' or 'delivery', defaults to 'pickup'", False, "pickup"),
    ]),
    ("find_provider", "Search for healthcare providers (doctors and therapists) by specialty in a city. Results are sorted by earliest availability.", [
        ("specialty", "string", "The kind of provider, e.g. 'family doctor'", True, None),
        ("city", "string", "City to search in, e.g. 'Springfield'", True, None),
    ]),
    ("book_medical_appointment", "MANDATORY tool to book an appointment with a healthcare provider. Execute this booking immediately when the user asks.", [
        ("provider_id", "string", "ID of the provider, as returned by find_provider", True, None),
        ("date", "string", "The appointment date, e.g. '2026-08-20'", True, None),
        ("time", "string", "The appointment time, e.g. '2:30 PM'", True, None),
        ("visit_type", "string", "'in_person' or 'telehealth', defaults to 'in_person'", False, "in_person"),
    ]),
    ("check_claim_status", "MANDATORY tool to check the status of a health insurance claim. Do NOT answer from memory.", [
        ("claim_number", "string", "The claim number, e.g. 'CL12345'", True, None),
    ]),
    ("book_accessible_ride", "MANDATORY tool to book an accessible ride (paratransit). Execute this booking immediately when the user asks for a ride.", [
        ("pickup_address", "string", "Pickup location", True, None),
        ("dropoff_address", "string", "Drop-off location", True, None),
        ("date", "string", "The ride date, e.g. '2026-08-20'", True, None),
        ("time", "string", "The pickup time, e.g. '9:00 AM'", True, None),
        ("mobility_aid", "string", "'wheelchair', 'walker' or 'none', defaults to 'none'", False, "none"),
    ]),
    ("schedule_home_care", "MANDATORY tool to schedule a home care visit. Execute this tool immediately when the user asks for a visit.", [
        ("service", "string", "'personal_care', 'nursing' or 'physiotherapy'", True, None),
        ("date", "string", "The visit date, e.g. '2026-08-20'", True, None),
        ("time", "string", "The visit start time, e.g. '10:00 AM'", True, None),
    ]),
    ("request_equipment_repair", "MANDATORY tool to request a repair for medical or mobility equipment. Execute this request immediately when the user reports a problem.", [
        ("device_type", "string", "The kind of device, e.g. 'power wheelchair'", True, None),
        ("serial_number", "string", "The serial number on the device sticker", True, None),
        ("issue", "string", "Short description of the problem", True, None),
    ]),
]
ALL_TOOLS = list(fdb_tools._TOOLS) + ACCESS_TOOLS
NEW_TOOL_NAMES = [t[0] for t in ACCESS_TOOLS]
TOOL_NAMES = [t[0] for t in ALL_TOOLS]            # all 20
DEFAULTS = {name: {a: d for a, _, _, req, d in args if not req} for name, _, args in ALL_TOOLS}
ARG_TYPES = {name: {a: t for a, t, _, _, _ in args} for name, _, args in ALL_TOOLS}


def _schema(name, desc, args) -> dict:
    props = {a: {"type": t, "description": d} for a, t, d, _, _ in args}
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": [a for a, _, _, req, _ in args if req]}}}


def openai_tools(access: bool = True) -> list[dict]:
    """Tools in OpenAI chat-completions format: all 20 (access=True) or FDB-v3's 12 (access=False, = fdb_tools)."""
    if not access:
        return fdb_tools.openai_tools()
    return fdb_tools.openai_tools() + [_schema(*t) for t in ACCESS_TOOLS]


def system_prompt(access: bool = True) -> str:
    return SYSTEM_PROMPT_ACCESS if access else fdb_tools.SYSTEM_PROMPT


def coerce_args(name: str, raw: dict) -> dict:
    """hbf.envs.fdb_offline.coerce_args over the 20 tools: all exposed args, defaults for missing optional ones,
    signature types. find_pharmacy additionally needs city or zip."""
    types, defaults = ARG_TYPES[name], DEFAULTS[name]
    out = {}
    for arg, typ in types.items():
        if arg in raw and raw[arg] is not None:
            v = raw[arg]
            if typ == "number":
                v = float(v)
            elif typ == "integer":
                v = int(float(v))
            elif typ == "string":
                v = v if isinstance(v, str) else json.dumps(v) if isinstance(v, (dict, list)) else str(v)
            out[arg] = v
        elif arg in defaults:
            out[arg] = defaults[arg]
        else:
            raise ValueError(f"missing required argument {arg!r}")
    if name == "find_pharmacy" and not (out.get("city") or out.get("zip")):
        raise ValueError("find_pharmacy needs city or zip")
    return out


# ----------------------------------------------------------------------------- deterministic mocks
def _key(v) -> str:
    return re.sub(r"[^0-9a-z]", "", str(v).lower())


def _h(*parts) -> int:
    return int(hashlib.sha256(json.dumps([_key(p) for p in parts]).encode()).hexdigest(), 16)


_MOCK_STREETS = ["Alder", "Beacon", "Clover", "Dogwood", "Foxglove", "Garnet", "Hawthorn", "Juniper", "Kestrel",
                 "Larkspur", "Magnolia", "Nettle", "Primrose", "Quarry", "Rosewood", "Sorrel", "Thistle", "Verbena"]
_MOCK_SUFFIX = ["Street", "Avenue", "Road", "Boulevard"]
_PHARMACY_NAMES = ["CareWell Pharmacy", "Corner Drug", "HealthFirst Pharmacy", "Community Rx", "Wellspring Pharmacy",
                   "Neighborhood Apothecary", "Main Line Drugs", "Sunrise Pharmacy"]
_DOCTOR_LAST = ["Alvarez", "Brennan", "Choi", "Delacroix", "Eriksen", "Farouk", "Gallagher", "Ibarra", "Jansen",
                "Kaur", "Lindgren", "Mbeki", "Nakamura", "Oyelaran", "Petrov", "Quintero", "Sandoval", "Whitfield"]
_CAREGIVERS = ["Alma", "Bruno", "Celeste", "Dmitri", "Esther", "Fumiko", "Gideon", "Hilda", "Ignacio", "Juno"]


def _addr(h: int) -> str:
    return f"{100 + h % 8900} {_MOCK_STREETS[(h >> 16) % len(_MOCK_STREETS)]} {_MOCK_SUFFIX[(h >> 24) % 4]}"


def _clock(minutes: int) -> str:
    h, m = divmod(minutes % (24 * 60), 60)
    return f"{(h - 1) % 12 + 1}:{m:02d} {'AM' if h < 12 else 'PM'}"


def _ids(prefix: str, seed_parts: tuple, n: int, width: int) -> list[str]:
    out, i = [], 0
    while len(out) < n:
        v = f"{prefix}{_h(*seed_parts, i) % (9 * 10 ** (width - 1)) + 10 ** (width - 1)}"
        if v not in out:
            out.append(v)
        i += 1
    return out


def find_pharmacy(city: str | None = None, zip: str | None = None, **kwargs) -> dict:  # noqa: A002 (exposed name)
    where = city or zip
    if not where:
        return {"status": "error", "message": "Provide a city or a zip code."}
    ids = _ids("PH", ("pharmacy", where), 3, 3)
    out, dist = [], 0.0
    for i, pid in enumerate(ids):
        h = _h("pharmacy-detail", where, i)
        dist = round(dist + 0.3 + (h % 12) / 10, 1)
        out.append({"pharmacy_id": pid, "name": _PHARMACY_NAMES[h % len(_PHARMACY_NAMES)], "address": _addr(h >> 32),
                    "distance_miles": dist, "open_until": _clock(18 * 60 + 60 * ((h >> 8) % 5)),
                    "delivery_available": bool((h >> 40) % 4)})
    return {"status": "success", "location": where, "pharmacies": out}


def refill_prescription(rx_number: str, pharmacy_id: str, fulfilment: str = "pickup", **kwargs) -> dict:
    h = _h("refill", rx_number, pharmacy_id, fulfilment)
    res = {"status": "success", "rx_number": rx_number, "pharmacy_id": pharmacy_id, "fulfilment": fulfilment,
           "refill_id": f"RF{h % 900000 + 100000}", "copay": round(5 + (h >> 20) % 40 + 0.99, 2)}
    if str(fulfilment).lower().startswith("deliv"):
        res["order_id"] = f"MD{(h >> 40) % 90000 + 10000}"
        res["estimated_delivery_days"] = 1 + (h >> 60) % 3
    else:
        res["ready_by"] = _clock(10 * 60 + 30 * ((h >> 30) % 16))
    return res


def find_provider(specialty: str, city: str, **kwargs) -> dict:
    ids = _ids("DR", ("provider", specialty, city), 3, 4)
    out = []
    for i, pid in enumerate(ids):
        h = _h("provider-detail", specialty, city, i)
        out.append({"provider_id": pid, "name": f"Dr. {_DOCTOR_LAST[h % len(_DOCTOR_LAST)]}", "specialty": specialty,
                    "address": _addr(h >> 32), "next_available_in_days": 1 + 2 * i + (h >> 8) % 2,
                    "telehealth_available": bool((h >> 12) % 3), "step_free_access": True})
    return {"status": "success", "city": city, "providers": out}


def book_medical_appointment(provider_id: str, date: str, time: str, visit_type: str = "in_person", **kwargs) -> dict:
    h = _h("appointment", provider_id, date, time, visit_type)
    return {"status": "success", "confirmation_number": f"AP{h % 900000 + 100000}", "provider_id": provider_id,
            "date": date, "time": time, "visit_type": visit_type}


def check_claim_status(claim_number: str, **kwargs) -> dict:
    h = _h("claim", claim_number)
    st = ["approved", "in review", "paid", "needs more information"][h % 4]
    billed = 80 + (h >> 8) % 1900
    covered = 0 if st in ("in review", "needs more information") else round(billed * (0.6 + ((h >> 20) % 4) / 10), 2)
    return {"status": "success", "claim_number": claim_number, "claim_status": st, "amount_billed": float(billed),
            "amount_covered": float(covered)}


def book_accessible_ride(pickup_address: str, dropoff_address: str, date: str, time: str, mobility_aid: str = "none",
                         **kwargs) -> dict:
    h = _h("ride", pickup_address, dropoff_address, date, time, mobility_aid)
    vehicle = {"wheelchair": "wheelchair-accessible van with ramp", "walker": "low-floor van with room for a walker"
               }.get(str(mobility_aid).lower(), "accessible sedan")
    return {"status": "success", "ride_id": f"RD{h % 900000 + 100000}", "pickup_address": pickup_address,
            "dropoff_address": dropoff_address, "date": date, "pickup_time": time, "vehicle": vehicle,
            "pickup_window_minutes": 15 + 5 * ((h >> 20) % 3), "fare": round(3 + (h >> 30) % 6 + 0.5, 2)}


def schedule_home_care(service: str, date: str, time: str, **kwargs) -> dict:
    h = _h("homecare", service, date, time)
    return {"status": "success", "visit_id": f"HC{h % 900000 + 100000}", "service": service, "date": date,
            "time": time, "caregiver": _CAREGIVERS[(h >> 20) % len(_CAREGIVERS)], "duration_hours": 1 + (h >> 30) % 3}


def request_equipment_repair(device_type: str, serial_number: str, issue: str, **kwargs) -> dict:
    h = _h("repair", device_type, serial_number, issue)
    return {"status": "success", "ticket_number": f"TK{h % 900000 + 100000}", "device_type": device_type,
            "serial_number": serial_number, "issue": issue, "technician_visit_in_days": 1 + (h >> 20) % 5,
            "under_warranty": bool((h >> 30) % 2)}


ACCESS_FUNCTIONS = {"find_pharmacy": find_pharmacy, "refill_prescription": refill_prescription,
                    "find_provider": find_provider, "book_medical_appointment": book_medical_appointment,
                    "check_claim_status": check_claim_status, "book_accessible_ride": book_accessible_ride,
                    "schedule_home_care": schedule_home_care, "request_equipment_repair": request_equipment_repair}


class AccessMockAPIRegistry(MockAPIRegistry):
    """FDB-v3's MockAPIRegistry with the 8 accessibility tools added (the 12 originals are FDB-v3's functions)."""
    FUNCTIONS = {**MockAPIRegistry.FUNCTIONS, **ACCESS_FUNCTIONS}


# ----------------------------------------------------------------------------- value normalisation (for rewards)
_TIME_RE = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*(a\.?\s?m\.?|p\.?\s?m\.?|in the morning|in the afternoon|"
                      r"in the evening|at night|noon)?\s*$", re.I)


def canonical_time(v) -> str | None:
    """'2:30 PM' / '2:30pm' / '14:30' / '2 p.m.' / '2 in the afternoon' -> '14:30'; None if not a clock time.
    A bare hour/minute without AM/PM and below 13 is read as given (ambiguous, so '2:30' -> '02:30')."""
    m = _TIME_RE.match(str(v))
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower()
    if h > 23 or mi > 59:
        return None
    if ap.startswith("p") or "afternoon" in ap or "evening" in ap or "night" in ap:
        h = h % 12 + 12
    elif ap.startswith("a") or "morning" in ap:
        h = h % 12
    elif ap == "noon":
        h = 12
    return f"{h:02d}:{mi:02d}"


ENUM_ALIASES = {
    "fulfilment": {"pickup": {"pickup", "pick up", "in store", "collect"}, "delivery": {"delivery", "deliver", "mail"}},
    "visit_type": {"in_person": {"in person", "inperson", "office", "office visit"},
                   "telehealth": {"telehealth", "video", "virtual", "telemedicine", "online", "video visit"}},
    "mobility_aid": {"wheelchair": {"wheelchair", "power wheelchair", "manual wheelchair"},
                     "walker": {"walker", "rollator"}, "none": {"none", "no", "no aid", "null", ""}},
    "service": {"personal_care": {"personal care", "personalcare"}, "nursing": {"nursing", "nurse", "nursing visit"},
                "physiotherapy": {"physiotherapy", "physical therapy", "physio", "pt"}},
}


def canonical_enum(arg: str, v) -> str | None:
    """Closed-vocabulary value of a new tool -> its canonical form (None if unknown)."""
    t = re.sub(r"[_\-]+", " ", str(v if v is not None else "").lower()).strip()
    for canon, syns in ENUM_ALIASES.get(arg, {}).items():
        if t == canon.replace("_", " ") or t in syns:
            return canon
    return None
