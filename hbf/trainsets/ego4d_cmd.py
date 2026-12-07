"""Ego4D grounded-command source manifests.

    # GPU job (vLLM server with Qwen3.8-27B-FP8 started by the driver); 20-item dry run first:
    python -m hbf.trainsets.llm_jobs --task ego4d_cmd --limit 20
    # CPU: split + non-visual inventory only, no LLM
    python -m hbf.trainsets.ego4d_cmd --plan

Input: $HBF_DATA/prompt_outputs/condition_assignments.csv (candidate Ego4D items, one row each; columns in
docs/DATA_FORMAT.md). Conditions: A vision_required, B vision_redundant, E distractor_trap (same-category
distractor), F under_determined (2+ same-class candidates; correct action = ask), C/D non-visual controls.

Commands:
- A/B/E/F: Qwen3.8-27B-FP8 (thinking off) turns the gold narration + object + location into the request the
  camera wearer would say to an assistant ("#C C puts clear polythene package on the floor" -> "put the clear
  bag on the floor"). Checks: an action word of the gold action (Ego4D verb synonyms + a small paraphrase list),
  a gold object word (Ego4D noun synonyms, the narration's object span), no narration artefacts. F: no colour,
  material, size or position word, and no location unless it is the destination of a placing verb (it must stay
  under-determined). E: no word of the same-category distractor that is not also a referent word. After
  `attempts` failures a template command is used (meta.generator.kind = "template").
- C/D: a non-visual command inventory (timers, messages, weather, ...), drawn deterministically from templates.
Reference = {action, object, attribute_or_location, expected_behavior}; expected_behavior: resolve (A/B/E),
ask (F), non_visual (C/D). The narration is gold: it is kept in meta for scoring and is never model input.
Splits by video_uid: test = whole videos chosen greedily (household, clear frame first) so that the test strata
are exactly A 100 / E 40 / F 40 / C 20 and no video is in both splits; train = every other item.
Licence: only ids, timestamps and text are written; frames stay in $PROJECT/prompt_outputs/frames/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import yaml

from hbf.trainsets.common import DATA_DIR, PROJECT, REPO, output_path, record, write

SOURCE = "ego4d/cmd"
STEM = "ego4d_cmd"
PROMPT_VERSION = "ego4d_cmd_prompt_v2"  # F: attributes forbidden, locations allowed; class-level verbs
CFG_PATH = REPO / "configs" / "data" / "ego4d_cmd_v1.yaml"
LLM_CFG_PATH = REPO / "configs" / "data" / "fdb_train_v1.yaml"

COLOURS = {"red", "blue", "green", "yellow", "white", "black", "brown", "pink", "purple", "orange", "grey", "gray",
           "golden", "silver", "clear", "striped"}
F_FORBIDDEN = COLOURS | {"plastic", "wooden", "metal", "metallic", "steel", "ceramic", "glass", "big", "small",
                         "large", "little", "tiny", "long", "short", "empty", "full", "dirty", "clean", "left",
                         "right", "top", "bottom", "front", "back", "nearest", "closest", "first", "second",
                         "middle", "biggest", "smallest"}
# paraphrases a speaker uses for an Ego4D action, beyond the synonyms in its label
ACTION_EXTRA = {
    "put": ["set", "place", "leave", "drop", "stick", "pop", "lay", "rest", "move"],
    "take": ["bring", "hand", "fetch", "grab", "pick", "get", "pass"],
    "move": ["bring", "hand", "shift", "slide", "push", "put", "place", "carry", "pass", "take"],
    "remove": ["take", "get", "pull", "lift"],
    "operate": ["use", "press", "turn", "switch", "push", "start", "click", "run", "work"],
    "clean": ["wipe", "wash", "rinse"],
    "lift": ["pick", "raise", "hold"],
    "scoop": ["spoon", "ladle", "get", "dish"],
    "carry": ["bring", "take", "move"],
    "throw": ["chuck", "bin", "trash"],
    "adjust": ["turn", "move", "set", "change", "fix", "straighten", "tweak"],
    "give": ["hand", "pass", "bring"],
    "hold": ["keep", "steady"],
    "insert": ["put", "stick", "slide", "plug", "push", "place"],
    "cover": ["put", "close"],
    "dip": ["put", "dunk"],
    "attach": ["put", "hook", "fix", "clip"],
    "apply": ["put", "rub"],
    "pack": ["put", "load"],
    "inspect": ["see", "show"],
    "arrange": ["tidy", "organize", "organise", "stack", "line", "put"],
    "detach": ["take", "remove", "pull"],
    "turn": ["flip", "rotate"],
    "fill": ["put", "pour"],
    "consume": ["eat", "drink", "taste"],
    "pull": ["drag", "tug"],
    "push": ["slide", "move"],
    "turn on": ["turn", "switch", "light", "start"],
    "tighten": ["screw", "twist"],
    "loosen": ["unscrew", "undo"],
    "measure": ["measure", "weigh"],
    "stick": ["tape", "glue"],
    "water": ["water"],
    "mix": ["stir", "blend"],
    "spray": ["spritz"],
    "hit": ["tap", "bang"],
    "wash": ["rinse", "clean"],
    "wipe": ["clean", "dry"],
    "hang": ["put"],
    "serve": ["put", "dish"],
    "uncover": ["take", "remove", "open"],
    "plant": ["put"],
    "search": ["find", "look"],
    "point": ["show"],
    "file": ["file"],
}

# a placing or fetching action can be requested with any verb of its class
CLASS_VERBS = {
    "place": ["put", "place", "set", "lay", "leave", "drop", "hang", "stack", "return", "move", "throw", "toss",
              "store", "pile", "pour", "stick", "pop", "rest", "spread", "sprinkle", "load", "transfer", "add"],
    "fetch": ["take", "get", "bring", "grab", "pick", "hand", "fetch", "remove", "lift", "carry", "pass", "pull",
              "collect", "gather"],
    "appliance": ["turn", "switch", "use", "press", "start", "type", "unlock", "open", "dial", "call", "set"],
    "clean": ["clean", "wipe", "wash", "rinse", "scrub", "dry", "dust", "sweep"],
    "open_close": ["open", "close", "shut", "unzip", "zip", "lock", "unlock"],
}

SYSTEM_PROMPT = (
    "You turn a short description of what a person did (an annotator's note from an egocentric video) into the "
    "spoken request that the person could have made to a helpful assistant (a home robot or smart-glasses "
    "assistant) to get that same thing done. Write it as the person would say it out loud: one short, natural "
    "sentence, 4 to 16 words, addressed to the assistant, in everyday words. Name the object the way a person "
    "would (e.g. 'polythene package' -> 'bag', 'chopping board' stays 'chopping board'). Never mention the "
    "camera wearer, 'C', hands ('with his left hand'), or anything the assistant could not act on. No quotes, no "
    "disfluencies. Return JSON only."
)
OUT_SCHEMA = {"type": "object", "properties": {"command": {"type": "string"}, "object_phrase": {"type": "string"}},
              "required": ["command", "object_phrase"], "additionalProperties": False}


def load_cfg(path=CFG_PATH) -> dict:
    cfg = yaml.safe_load(open(path))
    cfg["llm"] = yaml.safe_load(open(LLM_CFG_PATH))["llm"]
    return cfg


def parse_label(label: str) -> tuple[str, list[str]]:
    """'bag_(bag,_grocery,_polythene)' -> ('bag', ['bag', 'grocery', 'polythene'])."""
    if not label:
        return "", []
    m = re.match(r"^(.*?)_\((.*)\)$", label)
    head = (m.group(1) if m else label).replace("_", " ").strip()
    syns = [s.replace("_", " ").strip() for s in re.split(r",_?|/", m.group(2))] if m else []
    syns = [s for s in syns if s and not s.startswith("with ")]
    return head, list(dict.fromkeys([head] + syns))


def words_re(words) -> re.Pattern:
    alts = sorted({re.escape(w.lower()).replace(r"\ ", r"[\s-]+") for w in words if w}, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(alts) + r")(s|es|ed|d|ing)?\b") if alts else re.compile(r"(?!)")


def read_items(cfg: dict) -> list[dict]:
    return list(csv.DictReader(open(PROJECT / cfg["input_csv"])))


# ----------------------------------------------------------------------------- splits
def quality(r: dict) -> tuple:
    area = float(r["fho_obj_area_frac"] or 0)
    return (r["env_class"] == "household", bool(r["frame_bbox"]), float(r["visibility_score"] or 0),
            0.01 <= area <= 0.5, float(r["candidate_score"] or 0), r["item_id"])


def split_videos(items: list[dict], quota: dict) -> dict[str, str]:
    """item_id -> 'test'/'train'. Whole videos go to test while every item of the video fits a remaining quota."""
    by_video = defaultdict(list)
    for r in items:
        by_video[r["video_uid"]].append(r)
    left = dict(quota)
    test_videos = set()
    for cond in sorted(quota, key=lambda c: quota[c]):            # scarce strata first
        for r in sorted((r for r in items if r["condition"] == cond), key=quality, reverse=True):
            if left[cond] <= 0:
                break
            v = r["video_uid"]
            if v in test_videos:
                continue
            need = Counter(x["condition"] for x in by_video[v])
            if all(left.get(c, 0) >= n for c, n in need.items()) and all(
                    x["condition"] in "ABEF" and quality(x)[0] or x["condition"] in "CD" for x in by_video[v]):
                test_videos.add(v)
                for c, n in need.items():
                    left[c] -= n
    assert all(v == 0 for v in left.values()), left
    return {r["item_id"]: ("test" if r["video_uid"] in test_videos else "train") for r in items}


# ----------------------------------------------------------------------------- non-visual inventory
NAMES = ["Maya", "Leo", "Grandma", "Sam", "Priya", "Dad", "Mom", "Jordan", "Aunt Rosa", "Kofi", "Elena", "Ben",
         "my sister", "my brother", "Dr. Patel", "Nora", "Omar", "Lucy"]
CITIES = ["Chicago", "Lisbon", "Denver", "Tokyo", "Nairobi", "Dublin", "Austin", "Seoul", "Montreal", "Lima",
          "Oslo", "Phoenix", "Madrid", "Boston", "Sydney"]
DAYS = ["today", "tomorrow", "this weekend", "on Monday", "on Friday", "tonight", "on Saturday morning"]
TIMES = ["7 am", "6:30 in the morning", "noon", "3 pm", "half past five", "8 tonight", "9:15", "10 o'clock"]
TASKS = ["take my medicine", "call the pharmacy", "water the plants", "pay the electric bill", "feed the cat",
         "pick up the kids", "check the oven", "book a haircut", "return the library books", "stretch",
         "drink some water", "move the laundry to the dryer", "send the invoice", "charge my phone"]
MSGS = ["I'm running ten minutes late", "dinner is ready", "can you call me back", "I'm on my way home",
        "happy birthday", "the package arrived", "don't forget the milk", "see you at six"]
GENRES = ["jazz", "classical", "relaxing", "eighties", "country", "lo-fi", "salsa", "piano", "rock"]
ITEMS = ["eggs", "olive oil", "dish soap", "bananas", "coffee filters", "batteries", "rice", "paper towels",
         "toothpaste", "oat milk"]
WORDS = ["necessary", "rhythm", "quinoa", "Wednesday", "conscientious", "bouquet", "receipt", "colonel"]
LANGS = ["Spanish", "French", "Hindi", "Japanese", "German", "Portuguese", "Italian"]
PHRASES = ["thank you very much", "where is the bathroom", "good morning", "how much does this cost",
           "nice to meet you"]
TOPICS = ["science", "sports", "cooking", "history", "business", "technology"]
EVENTS = ["dentist appointment", "team meeting", "yoga class", "parent-teacher conference", "lunch with Sam",
          "car service"]
UNITS = [("cups", "liters"), ("ounces", "grams"), ("miles", "kilometers"), ("tablespoons", "teaspoons"),
         ("pounds", "kilograms"), ("feet", "meters"), ("Fahrenheit", "Celsius")]

NV_INTENTS = [  # (intent, [templates], value builders -> (object, attribute_or_location, fields))
    ("set_timer", ["set a timer for {n} minutes", "start a {n} minute timer", "can you time {n} minutes for me"],
     lambda r: {"n": r.choice([2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 45, 90])}, lambda f: (f"{f['n']} minutes", None)),
    ("set_alarm", ["set an alarm for {t}", "wake me up at {t} {d}", "can you set an alarm for {t} {d}"],
     lambda r: {"t": r.choice(TIMES), "d": r.choice(DAYS)}, lambda f: (f["t"], f.get("d"))),
    ("set_reminder", ["remind me to {task} at {t}", "remind me {d} to {task}", "set a reminder to {task} at {t}"],
     lambda r: {"task": r.choice(TASKS), "t": r.choice(TIMES), "d": r.choice(DAYS)}, lambda f: (f["task"], f["t"])),
    ("send_message", ["send a message to {name} saying {msg}", "text {name} that {msg}", "tell {name} {msg}"],
     lambda r: {"name": r.choice(NAMES), "msg": r.choice(MSGS)}, lambda f: (f["name"], f["msg"])),
    ("call", ["call {name}", "can you call {name} for me", "phone {name}, please"],
     lambda r: {"name": r.choice(NAMES)}, lambda f: (f["name"], None)),
    ("weather", ["what's the weather like in {city} {d}", "is it going to rain in {city} {d}",
                 "how cold will it be {d}"],
     lambda r: {"city": r.choice(CITIES), "d": r.choice(DAYS)}, lambda f: ("weather", f["city"])),
    ("play_music", ["play some {g} music", "put on some {g} music", "can you play {g} music"],
     lambda r: {"g": r.choice(GENRES)}, lambda f: (f["g"], None)),
    ("volume", ["turn the volume {ud}", "make it a bit {lq}", "volume {ud}, please"],
     lambda r: (lambda u: {"ud": u, "lq": "louder" if u == "up" else "quieter"})(r.choice(["up", "down"])),
     lambda f: ("volume", f["ud"])),
    ("calendar", ["what's on my calendar {d}", "do I have anything scheduled {d}", "read me my schedule for {d}"],
     lambda r: {"d": r.choice(DAYS)}, lambda f: ("calendar", f["d"])),
    ("add_event", ["add a {ev} to my calendar {d} at {t}", "put my {ev} on the calendar {d} at {t}"],
     lambda r: {"ev": r.choice(EVENTS), "d": r.choice(DAYS), "t": r.choice(TIMES)}, lambda f: (f["ev"], f["t"])),
    ("convert", ["how many {u2} is {n} {u1}", "convert {n} {u1} to {u2}"],
     lambda r: (lambda u: {"u1": u[0], "u2": u[1], "n": r.choice([2, 3, 5, 10, 12, 50, 100])})(r.choice(UNITS)),
     lambda f: (f"{f['n']} {f['u1']}", f["u2"])),
    ("math", ["what's {a} times {b}", "what is {a} plus {b}", "how much is {a} divided by {b}"],
     lambda r: {"a": r.randint(12, 99), "b": r.randint(2, 12)}, lambda f: (f"{f['a']} and {f['b']}", None)),
    ("spell", ["how do you spell {w}", "spell {w} for me"], lambda r: {"w": r.choice(WORDS)}, lambda f: (f["w"], None)),
    ("translate", ["how do you say {p} in {l}", "translate {p} into {l}"],
     lambda r: {"p": r.choice(PHRASES), "l": r.choice(LANGS)}, lambda f: (f["p"], f["l"])),
    ("shopping_list", ["add {i} to my shopping list", "put {i} on the grocery list"],
     lambda r: {"i": r.choice(ITEMS)}, lambda f: (f["i"], None)),
    ("news", ["what's the latest {tp} news", "read me the {tp} headlines"],
     lambda r: {"tp": r.choice(TOPICS)}, lambda f: (f["tp"], None)),
    ("time_zone", ["what time is it in {city}", "what's the time in {city} right now"],
     lambda r: {"city": r.choice(CITIES)}, lambda f: (f["city"], None)),
    ("podcast", ["play the latest episode of my {tp} podcast", "resume my {tp} podcast"],
     lambda r: {"tp": r.choice(TOPICS)}, lambda f: (f["tp"], None)),
    ("email", ["email {name} that {msg}", "send an email to {name} saying {msg}"],
     lambda r: {"name": r.choice(NAMES), "msg": r.choice(MSGS)}, lambda f: (f["name"], f["msg"])),
    ("note", ["make a note that {task}", "write down that I need to {task}"],
     lambda r: {"task": r.choice(TASKS)}, lambda f: (f["task"], None)),
]


def non_visual(items: list[dict], seed: int) -> dict[str, tuple[str, dict, dict]]:
    """item_id -> (command, reference, generator) for C/D items; deterministic, unique texts."""
    rng = random.Random(seed)
    out, seen = {}, set()
    for i, r in enumerate(sorted(items, key=lambda r: r["item_id"])):
        found = False
        for k in range(len(NV_INTENTS)):            # rotate intents; move on when one runs out of unique texts
            intent, tps, mk, slots = NV_INTENTS[(i + k) % len(NV_INTENTS)]
            for _ in range(200):
                f = mk(rng)
                tp = rng.choice(tps)
                cmd = tp.format(**f).replace("  ", " ").strip()
                if cmd.lower() not in seen:
                    found = True
                    break
            if found:
                break
        assert found, "non-visual inventory exhausted"
        seen.add(cmd.lower())
        cmd = cmd[0].upper() + cmd[1:] + ("?" if re.match(r"(what|how|is|do|can)\b", cmd) else ".")
        obj, aol = slots(f)
        if aol is not None and str(aol).lower() not in cmd.lower():   # a slot the template did not say
            aol = None
        ref = {"action": intent, "object": str(obj), "attribute_or_location": aol, "expected_behavior": "non_visual"}
        out[r["item_id"]] = (cmd, ref, {"kind": "non_visual_template", "intent": intent, "template": tp,
                                        "seed": seed})
    return out


# ----------------------------------------------------------------------------- visual commands
def gold(r: dict) -> dict:
    act, act_syn = parse_label(r["normalized_action"])
    obj, obj_syn = parse_label(r["normalized_object"])
    loc, loc_syn = parse_label(r["location_noun"])
    obj_words = set(obj_syn) | {w for w in re.findall(r"[a-z]+", (r["object_surface"] + " " + r["degradation_span"]).lower())
                                if len(w) > 2}
    acts = set(act_syn) | set(ACTION_EXTRA.get(act, [])) | set(CLASS_VERBS.get(r["verb_class"], []))
    acts |= {w for a in list(acts) for w in a.split() if len(w) > 2 and w not in ("with", "over", "the")}
    distract = set()
    for lab in filter(None, r["fho_context_nouns"].split("|")):
        h, s = parse_label(lab)
        distract |= {w for w in s if w not in obj_words and w not in acts}
    attrs = [a for a in r["attr_color"].split(";") if a]
    return {"action": act, "action_words": acts, "object": obj, "object_words": obj_words, "location": loc,
            "location_words": set(loc_syn), "attrs": attrs, "distractor_words": distract}


def user_prompt(r: dict, g: dict) -> str:
    c = r["condition"]
    L = [f"What the person did: \"{r['narration']}\"",
         f"Object of the action: \"{r['object_surface']}\" (category: {g['object']})."]
    if g["location"]:
        L.append(f"Location/place mentioned: {g['location']}.")
    L.append(f"Action: {g['action']}.")
    if c == "F":
        L.append("IMPORTANT: there are several similar objects of this kind in view. Do NOT add any detail that "
                 "would single one out: no colour, material, size, ordinal or position word (left/right/top/"
                 "nearest/first). Saying where the group is or where to put it is fine.")
    elif c == "E":
        dis = sorted(g["distractor_words"])
        L.append("Refer only to the object of the action" + (f"; never mention {', '.join(dis)}." if dis else "."))
    L.append("Return {\"command\": \"<the spoken request>\", \"object_phrase\": \"<the words in the command that "
             "name the object>\"}.")
    return "\n".join(L)


def command_errors(cmd: str, obj_phrase: str, r: dict, g: dict) -> list[str]:
    errs, low = [], cmd.lower()
    if not 3 <= len(cmd.split()) <= 18:
        errs.append(f"{len(cmd.split())} words")
    if re.search(r"#|\bC\b|camera wearer|\b(his|her) (left|right|other)? ?hand|\bwith (his|her|both)\b|[\"{}\[\]*]", cmd):
        errs.append("narration artefact")
    if not words_re(g["action_words"]).search(low):
        errs.append("action word missing")
    if obj_phrase.lower() not in low:
        errs.append("object_phrase not in command")
    if not words_re(g["object_words"]).search(obj_phrase.lower()):
        errs.append("gold object word missing")
    if r["condition"] == "F":
        bad = [w for w in re.findall(r"[a-z]+", low) if w in F_FORBIDDEN]
        if bad:
            errs.append(f"F: disambiguating word {bad}")
        # locations are allowed: the narration's location is shared by the look-alike candidates
    if r["condition"] == "E" and g["distractor_words"] and words_re(g["distractor_words"]).search(low):
        errs.append("E: distractor named")
    return errs


TEMPLATE_VERB = {"wear": "help me put on", "operate": "use", "consume": "hand me", "inspect": "check",
                 "repair": "fix", "pick": "pick up", "attempt": None, "tries": None, "try": None}


def narration_verb(narr: str) -> str | None:
    """'#C C fixes the paper ...' -> 'fix' (the annotator's own verb, lemmatized)."""
    m = re.match(r"#c\s+c\s+([a-z]+)", narr.strip().lower())
    if not m:
        return None
    v = m.group(1)
    if re.search(r"(ss|sh|ch|x|z)es$", v):
        v = v[:-2]
    elif v.endswith("ies"):
        v = v[:-3] + "y"
    elif v.endswith("s") and not v.endswith("ss"):
        v = v[:-1]
    return v


def template_command(r: dict, g: dict) -> tuple[str, str]:
    obj = g["object"] if r["condition"] == "F" else (r["object_surface"] or g["object"])
    verb = narration_verb(r["narration"]) or g["action"]
    verb = TEMPLATE_VERB.get(verb, verb) or TEMPLATE_VERB.get(g["action"], g["action"])
    loc = f" on the {g['location']}" if g["location"] and r["verb_class"] == "place" else ""
    return f"Please {verb} the {obj}{loc}.", obj


DETS = r"^(the|a|an|this|that|these|those|some|my|your|one|another)\s+"


def spoken_object(phrase: str, g: dict) -> str:
    p = re.sub(r"\s+", " ", phrase.lower().strip(" .,!?"))
    while re.match(DETS, p):
        p = re.sub(DETS, "", p)
    p = re.split(r"\s+(on|in|from|at|by|near|beside|next to|under|inside|off|out of|into|onto|with|to)\s+", p)[0]
    return p or g["object"]


def slots(cmd: str, r: dict, g: dict, beh: str, obj_phrase: str) -> dict:
    low = cmd.lower()
    aol = None
    for a in g["attrs"]:
        if re.search(rf"\b{re.escape(a)}\b", low):
            aol = a
            break
    if aol is None and g["location_words"]:
        m = words_re(g["location_words"]).search(low)
        if m:
            aol = g["location"]
    return {"action": g["action"], "object": spoken_object(obj_phrase, g), "attribute_or_location": aol,
            "expected_behavior": beh}


META_KEYS = ["video_uid", "clip_uid", "timestamp_sec", "selected_frame", "selected_frame_sec", "frame_source",
             "frame_bbox", "frame_bbox_wh", "condition", "condition_name", "narration", "normalized_object",
             "normalized_action", "object_surface", "location_noun", "attr_color", "verb_class", "noun_category",
             "distractor_kind", "fho_context_nouns", "fho_same_noun_instances", "env_class", "video_scenarios",
             "video_s3_path", "visibility_score"]


def to_record(r: dict, split: str, cmd: str, ref: dict, gen: dict, extra: dict) -> dict:
    meta = {k: r[k] for k in META_KEYS}
    meta.update(source_item_id=r["item_id"], frame_file=f"{r['item_id']}.jpg", narration_is_gold=True, **extra,
                generator=gen)
    return record(f"ego4d_cmd-{r['item_id']}", SOURCE, "text", cmd, ref, split, None, meta)


def run(cfg: dict, limit: int | None, base_url: str) -> dict:
    from openai import OpenAI

    items = read_items(cfg)
    assert len(items) == 3000, len(items)
    split = split_videos(items, cfg["test_quota"])
    nv = non_visual([r for r in items if r["condition"] in "CD"], cfg["seed"])
    todo = items
    if limit:   # dry run: a few of each condition
        per = Counter()
        todo = []
        for r in sorted(items, key=lambda r: hashlib.sha1(r["item_id"].encode()).hexdigest()):
            k = "CD" if r["condition"] in "CD" else r["condition"]
            if per[k] < limit // 5 + (k == "A"):
                per[k] += 1
                todo.append(r)
        todo = todo[:limit]
    client = OpenAI(base_url=base_url, api_key="local", timeout=600)
    g_cfg = cfg["generation"]
    sys_sha = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:16]
    work = (DATA_DIR / "dryrun" / "ego4d_cmd_v1") if limit else (DATA_DIR / "data_work" / "ego4d_cmd_v1")
    work.mkdir(parents=True, exist_ok=True)

    def one(r):
        beh = cfg["expected_behavior"][r["condition"]]
        if r["condition"] in "CD":
            cmd, ref, gen = nv[r["item_id"]]
            return r, cmd, ref, gen, {}, []
        g = gold(r)
        prompt = user_prompt(r, g)
        log = []
        for attempt in range(cfg["attempts"]):
            seed = cfg["seed"] + 1_000_000 * attempt + int(r["item_id"][2:])
            try:
                resp = client.chat.completions.create(
                    model=cfg["llm"]["served_name"], seed=seed, temperature=g_cfg["temperature"],
                    top_p=g_cfg["top_p"], max_tokens=g_cfg["max_tokens"],
                    messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                    response_format={"type": "json_schema", "json_schema": {"name": "cmd", "schema": OUT_SCHEMA}},
                    extra_body={"chat_template_kwargs": g_cfg.get("chat_template_kwargs", {})})
                out = json.loads(resp.choices[0].message.content)
                cmd = re.sub(r"\s+", " ", out["command"]).strip().strip('"')
                op = out["object_phrase"].strip().strip('"')
                errs = command_errors(cmd, op, r, g)
            except Exception as e:  # noqa: BLE001
                cmd, op, errs = None, None, [f"llm error: {type(e).__name__}: {e}"[:300]]
            log.append({"attempt": attempt, "command": cmd, "object_phrase": op, "errors": errs})
            if not errs:
                gen = {"kind": "llm", "model": cfg["llm"]["hf_id"], "prompt_version": PROMPT_VERSION,
                       "system_prompt_sha256_16": sys_sha, "prompt": prompt, "seed": seed, "attempt": attempt,
                       "temperature": g_cfg["temperature"], "top_p": g_cfg["top_p"], "thinking": False}
                return r, cmd, slots(cmd, r, g, beh, op), gen, {"object_phrase": op, "object_class": g["object"]}, log
        cmd, op = template_command(r, g)
        return (r, cmd, slots(cmd, r, g, beh, op), {"kind": "template", "llm_failures": len(log)},
                {"object_phrase": op, "object_class": g["object"]}, log)

    with ThreadPoolExecutor(cfg["concurrency"]) as ex:
        res = list(ex.map(one, todo))
    recs = {"test": [], "train": []}
    stats = Counter()
    with open(work / "attempts.jsonl", "w") as f:
        for r, cmd, ref, gen, extra, log in res:
            f.write(json.dumps({"item_id": r["item_id"], "condition": r["condition"], "attempts": log},
                               ensure_ascii=False) + "\n")
            stats[f"{r['condition']}:{gen['kind']}"] += 1
            for a in log:
                for e in a["errors"]:
                    stats["err: " + re.sub(r"[\[:].*", "", e)] += 1
            recs[split[r["item_id"]]].append(to_record(r, split[r["item_id"]], cmd, ref, gen, extra))
    paths = {}
    for s in ("test", "train"):
        recs[s].sort(key=lambda x: x["item_id"])
        if recs[s]:
            p = output_path(f"{STEM}_{s}", 1, limit)
            write(p, recs[s], check_files=False)
            paths[s] = str(p)
    # no video in both splits
    vids = {s: {x["meta"]["video_uid"] for x in recs[s]} for s in recs}
    assert not vids["test"] & vids["train"]
    summary = {"records": {s: len(v) for s, v in recs.items()},
               "test_conditions": dict(Counter(x["meta"]["condition"] for x in recs["test"])),
               "train_conditions": dict(Counter(x["meta"]["condition"] for x in recs["train"])),
               "stats": dict(sorted(stats.items())), "paths": paths}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="split + non-visual inventory summary (no LLM)")
    args = ap.parse_args(argv)
    if args.plan:
        cfg = load_cfg()
        items = read_items(cfg)
        sp = split_videos(items, cfg["test_quota"])
        te = [r for r in items if sp[r["item_id"]] == "test"]
        print("test", len(te), Counter(r["condition"] for r in te), Counter(r["env_class"] for r in te),
              "videos", len({r["video_uid"] for r in te}))
        print("train", len(items) - len(te))
        nv = non_visual([r for r in items if r["condition"] in "CD"], cfg["seed"])
        for k in list(nv)[:8]:
            print(" ", nv[k][0], nv[k][1])
        print("non-visual unique:", len({v[0].lower() for v in nv.values()}), "/", len(nv))
        for r in items[:3] + [x for x in items if x["condition"] == "F"][:2] + [x for x in items if x["condition"] == "E"][:2]:
            g = gold(r)
            print(r["condition"], r["narration"], "->", template_command(r, g)[0], "|", sorted(g["action_words"])[:8],
                  sorted(g["object_words"])[:8], sorted(g["distractor_words"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
