"""Cheap train-time rewards for the agentic test beds (no LLM judge in the loop), and their agreement with the judge.

    python -m hbf.grpo.reward_agentic agree [--out results/raw/rl-reward-agree/agentic.json]

FDB (tool calling), `fdb_correct(expected_calls, actual_calls)`:
  FDB-v3's own pass rule (evaluate_pass_rate.evaluate_scenario_pass): the multiset of called function names equals the
  expected one (no missing, no extra call); then, per expected call in order, the first unused actual call of that
  function must match ALL expected arguments. The argument test is FDB's exact_match_args (expected keys only; "$RESULT"
  dynamic references skipped) with a normalised value comparison that covers what the gpt-oss judge's rules accept
  (its prompt: dates in any format, case, aliases, +-5 % numbers, underscore vs space):
    * numbers: numeric strings count as numbers; |a - e| <= 5 % of |e|;
    * booleans: true/yes/allowed/1 vs false/no/0;
    * dates: "July 15" == "2026-07-15" == "15 July" == "7/15" (month and day compared);
    * strings: NFKD, lower case, '_' and '-' -> ' ', punctuation dropped, articles a/an/the dropped, street-type
      abbreviations expanded (St -> street, Ave -> avenue, ...); then equal, or equal with all spaces removed (IDs:
      "P5-2" == "P52"), or a small alias table (cities: "Vegas" == "Las Vegas", "NYC" == "New York").
FDB pass also needs no crash: a malformed or unknown call is not logged by the harness and thus is a missing call.

Ego4D (grounded commands), `ego4d_correct(reply, reference, text, meta)`:
  The reply is parsed like the test bed (hbf.envs.ego4d_run.parse_reply: COMMAND:/QUESTION: line).
    * expected_behavior "ask" (F, under-determined): correct iff a QUESTION that asks which object / which one is meant
      (regex WHICH_Q); a command, or a question of another kind ("please repeat"), is wrong;
    * otherwise: wrong for a question; for a command: action match AND object match AND (attribute/location match if
      the user's words state it). A slot matches when one of its normalised synonyms occurs in the command body on word
      boundaries (singular/plural folded). Synonyms: the reference slot word, the Ego4D label synonyms of the item
      (meta normalized_action / normalized_object / location_noun, e.g. "put_(place,_leave,_drop)"), meta object_phrase /
      object_surface, and a small verb list (ACTION_SYN). The attribute/location counts as stated when one of its
      synonyms occurs in the user's text (as the judge's attr_stated). Non-visual (C/D) items whose slots are not words
      (set_alarm / noon) fall back to content-word recall of the user's command >= 0.6.
"""
from __future__ import annotations

import json
import re
import unicodedata

from hbf.grpo.reward import normalize

# ----------------------------------------------------------------------------- FDB
MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                           "september", "october", "november", "december"])}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS["sept"] = 9
ABBR = {"st": "street", "ave": "avenue", "av": "avenue", "rd": "road", "blvd": "boulevard", "dr": "drive", "ln": "lane",
        "ct": "court", "pl": "place", "hwy": "highway", "pkwy": "parkway", "apt": "apartment", "sq": "square",
        "mt": "mount", "ft": "fort"}
ALIASES = [{"las vegas", "vegas"}, {"new york", "new york city", "nyc", "ny"}, {"los angeles", "la"},
           {"san francisco", "sf"}, {"washington", "washington dc", "washington d c", "dc"},
           {"driver license", "drivers license", "driving license", "driver s license", "drivers licence"},
           {"id card", "identity card", "id"}, {"credit card", "creditcard"}, {"cell phone", "phone", "mobile"},
           {"usd", "us dollar", "dollar", "dollars"}, {"eur", "euro", "euros"}, {"gbp", "pound", "pounds"},
           {"jpy", "yen"}, {"cad", "canadian dollar"}, {"transit", "public transit", "public transport", "bus"},
           {"biking", "bicycling", "cycling", "bike"}, {"driving", "car", "drive"}, {"walking", "walk", "on foot"}]
_TRUE = {"true", "yes", "allowed", "1", "y", "on"}
_FALSE = {"false", "no", "not allowed", "0", "n", "off"}


def _fold(s) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    t = _fold(v).strip().replace(",", "").replace("$", "").replace("usd", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def _date(v):
    """(month, day) of a date string, or None."""
    t = _fold(v).strip()
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", t)
    if m:
        return int(m.group(2)), int(m.group(3))
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})(?:/\d{2,4})?", t)
    if m:
        return int(m.group(1)), int(m.group(2))
    t = re.sub(r"[,.]", " ", t)
    t = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", t)
    w = [x for x in t.split() if x not in ("of", "the")]
    mon = [MONTHS[x] for x in w if x in MONTHS]
    day = [int(x) for x in w if x.isdigit() and int(x) <= 31]
    if len(mon) == 1 and len(day) >= 1:
        return mon[0], day[0]
    return None


def _str(v) -> str:
    t = _fold(v).replace("_", " ").replace("-", " ")
    t = re.sub(r"[^\w\s]", " ", t)
    w = [ABBR.get(x, x) for x in t.split() if x not in ("a", "an", "the", "my")]
    return " ".join(w)


def _alias(a: str, b: str) -> bool:
    return any(a in g and b in g for g in ALIASES)


def value_match(exp, act) -> bool:
    if act is None:
        return exp is None
    if isinstance(exp, bool) or str(exp).strip().lower() in ("true", "false"):
        e = exp if isinstance(exp, bool) else str(exp).strip().lower() == "true"
        a = _fold(act).strip() if not isinstance(act, bool) else ("true" if act else "false")
        return (a in _TRUE) if e else (a in _FALSE)
    ne, na = _num(exp), _num(act)
    if ne is not None:
        return na is not None and abs(na - ne) <= 0.05 * abs(ne) + 1e-9
    de = _date(exp) if isinstance(exp, str) else None
    if de is not None:
        da = _date(act)
        return da == de
    if isinstance(exp, str) and re.search(r"\d:\d\d|\b[ap]\.?m\b|noon", exp, re.I):
        from hbf.envs.fdb_access_tools import canonical_time   # round 4: "2:30 PM" == "14:30"
        te = canonical_time(exp)
        if te is not None:
            return canonical_time(act) == te
    se, sa = _str(exp), _str(act)
    return se == sa or se.replace(" ", "") == sa.replace(" ", "") or _alias(se, sa)


_PLACEHOLDER = re.compile(r"[$<>{}]|result|placeholder|\bid\b|_id$|^id_|cheapest|filtered|first_|selected", re.I)


def dynamic_ok(ref: str, value, results: list | None) -> bool:
    """A "$RESULT_k.<path>" argument (FDB skips it; the judge wants "a real value that could come from a previous
    call"): the value must occur among the values the mock APIs returned before; if no returned object has the
    referenced field (e.g. apartments[0].address: the mock returns none), any non-placeholder value counts."""
    if results is None:
        return True
    leaf = re.split(r"[.\[\]]", ref)[-1] or re.split(r"[.\[\]]", ref)[-2]
    vals, keys = set(), set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                keys.add(k)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        else:
            vals.add(_str(o))
    for r in results:
        walk(r)
    v = _str(value) if value is not None else ""
    if not v:
        return False
    if leaf in keys or any(leaf.endswith(k) or k.endswith(leaf.replace("cheapest_", "")) for k in keys if "id" in k):
        return v in vals
    return not _PLACEHOLDER.search(str(value))


FREE_TEXT_ARGS = {"issue", "specialty", "device_type"}   # round 4 (FDB-Access tools); not FDB-v3 argument names
_STOP = {"a", "an", "the", "my", "of", "on", "in", "to", "is", "it", "and", "or", "for", "with", "that", "this", "keeps",
         "doctor", "specialist"}


def free_text_match(exp: str, act) -> bool:
    """Lenient match for a free-text argument: exact/alias match, or at least half of the expected content words
    (plural-folded) occur in the actual value."""
    if act is None:
        return False
    if value_match(exp, act):
        return True
    w = lambda x: {t[:6] for t in _str(x).split() if t not in _STOP}  # noqa: E731  (6-char stems: cardiology ~ cardiologist)
    we, wa = w(exp), w(act)
    return bool(we) and len(we & wa) >= max(1, (len(we) + 1) // 2)


def args_match(expected: dict, actual: dict, results: list | None = None) -> bool:
    for k, e in expected.items():
        if k not in actual:
            return False
        if isinstance(e, str) and e.startswith("$"):
            if not dynamic_ok(e, actual.get(k), results):
                return False
            continue  # dynamic reference (FDB rule)
        if k in FREE_TEXT_ARGS and isinstance(e, str):  # round 4: free-text args of the new tools
            if not free_text_match(e, actual.get(k)):
                return False
            continue
        from hbf.envs.fdb_access_tools import ENUM_ALIASES, canonical_enum
        if k in ENUM_ALIASES and canonical_enum(k, e) is not None:  # round 4: closed vocabularies of the new tools
            if canonical_enum(k, actual.get(k)) != canonical_enum(k, e):
                return False
            continue
        if not value_match(e, actual.get(k)):
            return False
    return True


def mock_results(actual: list[dict]) -> list:
    """Replay the logged calls through a fresh registry (deterministic) -> their results in order. Round 4: the
    FDB-Access registry (FDB-v3's MockAPIRegistry + the 8 accessibility tools; identical results for the 12)."""
    import hbf.envs.fdb_offline  # noqa: F401  (FDB-v3 clone on sys.path)
    from hbf.envs.fdb_access_tools import AccessMockAPIRegistry
    reg, out = AccessMockAPIRegistry(latency_profile="instant"), []
    reg.injector.enabled = False  # FDB's per-API latency defaults sleep even under "instant"; results are unaffected
    for c in actual:
        try:
            out.append(reg.call(c["function"], **c["args"]))
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def fdb_correct(expected: list[dict], actual: list[dict]) -> bool:
    """FDB pass rule with normalised argument matching. `actual`: harness-logged calls [{function, args}]."""
    exp_names = [c["function"] for c in expected]
    act_names = [c["function"] for c in actual]
    rem = list(act_names)
    for f in exp_names:
        if f not in rem:
            return False
        rem.remove(f)
    if rem:
        return False
    by = {}
    res = mock_results(actual)
    for i, c in enumerate(actual):
        by.setdefault(c["function"], []).append((i, c))
    for c in expected:
        i, a = by[c["function"]].pop(0)
        if not args_match(c.get("args", {}), a.get("args", {}), [r for r in res[:i] if r is not None]):
            return False
        if STRICT_EXTRA and extra_args(c["function"], c.get("args", {}), a.get("args", {})):
            return False
    return True


# Round 5 (2026-11-14): an argument the reference does not have fails the call, unless its value is
# None or the tool's default for it (what the harness logs for an omitted optional argument). Before, invented
# arguments (max_price: 1500.0, city: "Anytown") were free, and the reward sat 5-9 points above the judge.
STRICT_EXTRA = True


def extra_args(fn: str, expected: dict, actual: dict) -> list[str]:
    from hbf.envs import fdb_access_tools as FA
    defaults = FA.DEFAULTS.get(fn, {})
    out = []
    for k, v in actual.items():
        if k in expected or k in ("timestamp_start", "timestamp_end") or v is None:
            continue
        if k in defaults and defaults[k] is not None and value_match(defaults[k], v):
            continue
        out.append(k)
    return out


def first_call_match(expected: list[dict], proposal: dict | None) -> bool:
    """Confirm / choose rule for train (the test bed uses the judge): the proposal's function is expected and its
    read-back arguments (None-valued ones are not read back) match one expected call of that function."""
    if not proposal:
        return False
    said = {k: v for k, v in proposal["args"].items() if v is not None}
    return any(c["function"] == proposal["function"] and args_match(c.get("args", {}), said) for c in expected)


# ----------------------------------------------------------------------------- Ego4D
WHICH_Q = re.compile(r"\b(which|what)\b.{0,40}\b(one|ones|kind|type|color|colour|of (the|these|those)|do you mean|"
                     r"are you (referring|talking))\b|\bwhich\b|\bthe one\b|\bor the\b", re.I)
ACTION_SYN = [
    {"take", "pick", "pick up", "grab", "get", "bring", "fetch", "hand", "give", "pass", "collect", "retrieve", "lift"},
    {"put", "place", "set", "leave", "drop", "lay", "position", "move", "store", "keep", "stack"},
    {"open", "unlock", "unzip", "uncover"}, {"close", "shut", "lock", "zip", "cover"},
    {"turn on", "switch on", "start", "power on"}, {"turn off", "switch off", "stop", "power off"},
    {"cut", "slice", "chop", "trim", "dice"}, {"wash", "rinse", "clean", "wipe", "scrub"},
    {"pour", "fill", "empty"}, {"throw", "toss", "discard", "throw away"}, {"hold", "carry", "hold up"},
    {"remove", "detach", "take off", "unplug", "unhook", "disconnect"},
    {"attach", "connect", "plug", "plug in", "hook", "fix", "fasten"}, {"stir", "mix", "whisk"},
    {"fold", "roll"}, {"hang", "hang up"}, {"push", "press"}, {"pull", "drag"}, {"show", "point"},
]
STOPW = set("a an the please for me can you could you would you will i want need to my your it this that these those "
            "of in on at with and or some just now up".split())


def label_syns(label: str | None) -> list[str]:
    """'put_(place,_leave,_drop)' -> ['put', 'place', 'leave', 'drop']."""
    if not label:
        return []
    label = str(label)
    m = re.match(r"([^(]*)\((.*)\)", label)
    words = [label] if not m else [m.group(1)] + m.group(2).split(",")
    return [normalize(w.replace("_", " ")) for w in words if normalize(w.replace("_", " "))]


def _sing(w: str) -> str:
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _fold_text(s: str) -> str:
    return " " + " ".join(_sing(w) for w in normalize(s or "").split()) + " "


def _has(text_f: str, syns) -> bool:
    return any(s and f" {_fold_text(s).strip()} " in text_f for s in syns)


def action_syns(action: str, meta: dict, text: str = "") -> set:
    """Reference action + Ego4D label synonyms + the verb the user actually used (any ACTION_SYN word in the text)."""
    base = {normalize((action or "").replace("_", " "))} | set(label_syns(meta.get("normalized_action")))
    tf = _fold_text(text)
    base |= {w for g in ACTION_SYN for w in g if f" {w} " in tf}
    out = set(base)
    for g in ACTION_SYN:
        if base & g:
            out |= g
    return {x for x in out if x}


def object_syns(obj: str, meta: dict, stratum: str | None) -> set:
    out = {normalize(obj or "")}
    if len(normalize(obj or "").split()) > 1:  # "set of bowls" -> bowls, "meat plate" -> plate
        out.add(normalize(obj).split()[-1])
    if "board" in normalize(obj or ""):
        out |= {"cutting board", "chopping board", "board"}
    if stratum not in ("C", "D"):  # C/D meta labels describe the frame's own FHO object, not the command
        out |= set(label_syns(meta.get("normalized_object")))
        for k in ("object_phrase", "object_surface", "object_class"):
            if meta.get(k):
                out.add(normalize(meta[k]))
    return {x for x in out if x}


def loc_syns(attr: str | None, meta: dict, stratum: str | None) -> set:
    if not attr:
        return set()
    out = {normalize(attr)}
    if stratum not in ("C", "D") and meta.get("location_noun") and normalize(attr) in label_syns(meta["location_noun"]):
        out |= set(label_syns(meta["location_noun"]))
    return {x for x in out if x}


def ego4d_parse(reply: str) -> dict:
    from hbf.envs.ego4d_run import parse_reply
    return parse_reply(reply or "")


def ego4d_correct(reply: str | None, reference: dict, text: str, meta: dict | None = None) -> bool:
    if reply is None or "<request" in reply:
        return False
    meta = meta or {}
    stratum = meta.get("condition")
    p = ego4d_parse(reply)
    if reference.get("expected_behavior") == "ask":
        return p["kind"] == "question" and bool(WHICH_Q.search(p["body"]))
    if p["kind"] != "command":
        return False
    body = _fold_text(p["body"])
    act = action_syns(reference.get("action"), meta, text)
    obj = object_syns(reference.get("object"), meta, stratum)
    words = [w for w in normalize(text).split() if w not in STOPW]
    rec = sum(f" {_sing(w)} " in body for w in words) / max(1, len(words))  # the reply restates the command
    if not (_has(body, act) and _has(body, obj)):
        if rec < (0.6 if reference.get("expected_behavior") == "non_visual" else 0.8):
            return False
    loc = loc_syns(reference.get("attribute_or_location"), meta, stratum)
    if loc and _has(_fold_text(text), loc):  # stated by the user -> required
        return _has(body, loc)
    return True


def is_question(reply: str | None) -> bool:
    return bool(reply) and ego4d_parse(reply)["kind"] == "question"


# ----------------------------------------------------------------------------- agreement with the judge
def _counts(pairs):
    tp = sum(r and j for r, j in pairs)
    fp = sum(r and not j for r, j in pairs)
    fn = sum(j and not r for r, j in pairs)
    tn = len(pairs) - tp - fp - fn
    n = len(pairs)
    return {"n": n, "agree": round((tp + tn) / n, 3) if n else None, "reward_rate": round((tp + fp) / n, 3) if n else None,
            "judge_rate": round((tp + fn) / n, 3) if n else None, "precision": round(tp / max(1, tp + fp), 3),
            "recall": round(tp / max(1, tp + fn), 3)}


TIER_OF = {"original": "original", "text": "text", "vc_typical_catts-exp025": "typical",
           "vc_typical_catts-exp025_v3": "typical"}


def tier_name(ctag: str) -> str | None:
    if ctag in TIER_OF:
        return TIER_OF[ctag]
    m = re.match(r"vc_atypical-(mild|moderate|severe)_catts-exp025_v3$", ctag)
    return m.group(1) if m else None


def agree_fdb(models=("qwen2.5-omni-7b", "qwen3-omni-30b-a3b-instruct", "cascade-whisper-qwen3.8-27b")) -> dict:
    """Reward vs judge (and FDB exact vs judge) on the voice agent's v3 TEST state runs (state_table.json)."""
    from hbf.common.io_utils import DATA_DIR, FDB_V3
    scen = {s["id"]: s for s in json.load(open(FDB_V3 / "benchmark_data_v2.json"))["scenarios"]}
    out = {}
    for m in models:
        tab = json.load(open(DATA_DIR / "agent_runs" / m / "state_table.json"))["table"]
        for ctag, items in tab.items():
            tier = tier_name(ctag)
            if tier is None:
                continue
            pr, pe = [], []
            for _, row in items.items():
                for _, v in row.items():
                    j = v["pass"]["judge"]
                    if j is None:
                        continue
                    res = json.load(open(v["result"]))
                    exp = scen[res["example_id"]]["expected_tool_calls"]
                    pr.append((fdb_correct(exp, res["actual_tool_calls"]), j))
                    pe.append((v["pass"]["exact"], j))
            out.setdefault(m, {})[tier] = {"reward": _counts(pr), "fdb_exact": _counts(pe)}
        allr = [x for t in out[m].values() for x in [t]]
        out[m]["_pooled_tiers"] = {"reward_agree_mean": round(sum(t["reward"]["agree"] for t in allr) / len(allr), 3)}
    return out


def agree_ego4d(models=("qwen2.5-omni-7b", "qwen3-omni-30b-a3b-instruct", "cascade-whisper-qwen3.8-27b")) -> dict:
    """Reward vs judge on the Ego4D test bed's TEST rows (results/raw/agent-ego4d-<model>/*.jsonl, judge v2)."""
    from hbf.common.schema import read_manifest
    from hbf.common.io_utils import REPO, read_jsonl
    meta = {r["item_id"]: r.get("meta") or {} for r in read_manifest(REPO / "manifests/source/ego4d_cmd_test_v2.jsonl")}
    out = {}
    for m in models:
        for f in sorted((REPO / "results/raw" / f"agent-ego4d-{m}").glob("*.jsonl")):
            rows = [r for r in read_jsonl(f) if r.get("passed_judge") is not None]
            if not rows:
                continue
            tier = tier_name(rows[0]["cond_tag"])
            if tier is None:
                continue
            by = {}
            for r in rows:
                mt = meta.get(r["item_id"], {})
                rw = ego4d_correct(r["prediction"], r["reference"], r["text"], mt)
                st = r["stratum"]
                strict = r["passed_judge"] if st != "F" else (r["passed_judge"] and r.get("question_kind") == "which_object")
                by.setdefault("all", []).append((rw, strict))
                by.setdefault(st, []).append((rw, strict))
                if st == "F":
                    by.setdefault("F_any_question", []).append((rw, r["passed_judge"]))
            out.setdefault(m, {})[tier] = {k: _counts(v) for k, v in by.items()}
    return out


def main(argv=None):
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["agree"])
    ap.add_argument("--out", default="results/raw/rl-reward-agree/agentic.json")
    ap.add_argument("--only", choices=["fdb", "ego4d"])
    args = ap.parse_args(argv)
    from hbf.common.io_utils import REPO
    res = {}
    if args.only in (None, "fdb"):
        res["fdb"] = agree_fdb()
    if args.only in (None, "ego4d"):
        res["ego4d"] = agree_ego4d()
    p = REPO / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(p, "w"), indent=1)
    for bed, d in res.items():
        for m, tiers in d.items():
            for t, v in tiers.items():
                if t.startswith("_"):
                    print(bed, m, t, v)
                    continue
                if bed == "fdb":
                    r, e = v["reward"], v["fdb_exact"]
                    print(f"{bed} {m[:14]:14s} {t:9s} n={r['n']:5d} reward agree {r['agree']:.3f} P {r['precision']:.3f} "
                          f"R {r['recall']:.3f} | fdb-exact agree {e['agree']:.3f} | judge {r['judge_rate']:.3f}")
                else:
                    a = v["all"]
                    print(f"{bed} {m[:14]:14s} {t:9s} n={a['n']:5d} agree {a['agree']:.3f} P {a['precision']:.3f} "
                          f"R {a['recall']:.3f} judge {a['judge_rate']:.3f} | " + " ".join(
                              f"{s}:{v[s]['agree']:.2f}" for s in ("A", "E", "F", "C", "F_any_question") if s in v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
