"""ego4d_cmd_{test,train}_v2: the referent is Ego4D's FHO object of change.

    python -m hbf.trainsets.llm_jobs --task ego4d_cmd_v2 [--limit 20]      # GPU job (LLM only for changed texts)
    python -m hbf.trainsets.ego4d_cmd_v2 --plan                              # CPU: which items change

For the visual items whose gold `normalized_object` (earlier pipeline) differs from Ego4D's `fho_object` (the
object the frame's bbox locates), v2 uses the FHO object:
- reference.object = the FHO object as the command names it; meta.object_class = the FHO class head;
  meta.v2_changed = whether the text changed; meta.v1_text / meta.v1_reference keep the v1 values.
- The v1 command is kept when it already names the FHO object (a label synonym, also matched with spaces
  removed: "bath tub" = "bathtub") and still passes the validators below with the FHO object as the referent
  (e.g. an E command that now names the distractor is regenerated); otherwise Qwen3.8-27B-FP8 writes a new one with the v1 validators
  (gold action word, FHO object word; F: no attribute words; E: never the distractor) plus one more: the
  regenerated command does not name the old (v1) object, so it cannot point at the wrong thing.
- attribute_or_location: a location the command states (not when it is the object itself); the gold attribute
  only when it directly precedes the object in the command (attr_color described the v1 object).
Every other record, and the split, is byte-identical to v1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from hbf.common.schema import read_manifest
from hbf.trainsets import ego4d_cmd as e
from hbf.trainsets.common import DATA_DIR, REPO, output_path, write

PROMPT_VERSION = "ego4d_cmd_v2_prompt_v1"


def head(label: str) -> str:
    return label.split("_(")[0]


def mismatched(r: dict, src: dict) -> bool:
    x = src[r["meta"]["source_item_id"]]
    return r["meta"]["condition"] in "ABEF" and bool(x["fho_object"]) and head(x["fho_object"]) != head(
        x["normalized_object"])


def compact(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def find_object(text: str, syns: list[str]) -> str | None:
    """The span of `text` that names one of `syns` (regex, then 1-3-word n-grams with spaces removed)."""
    m = e.words_re(syns).search(text.lower())
    if m:
        return m.group(0)
    toks = re.findall(r"[A-Za-z]+", text)
    want = {compact(s) for s in syns} | {compact(s) + "s" for s in syns} | {compact(s) + "es" for s in syns}
    for n in (3, 2, 1):
        for i in range(len(toks) - n + 1):
            g = " ".join(toks[i:i + n])
            if compact(g) in want:
                return g.lower()
    return None


def gold_v2(x: dict) -> dict:
    """ego4d_cmd.gold with the FHO object as the referent."""
    g = e.gold(x)
    obj, syns = e.parse_label(x["fho_object"])
    old_obj, old_syns = e.parse_label(x["normalized_object"])
    g.update(object=obj, object_words=set(syns), object_syns=syns, old_object=old_obj,
             old_words={w for w in old_syns + re.findall(r"[a-z]+", (x["object_surface"] or "").lower())
                        if len(w) > 2 and w not in syns and w not in g["action_words"]})
    if g["location"] == obj or g["location"] in ("hand", "finger", "arm", "leg", "foot", "body"):
        g["location"], g["location_words"] = "", set()
    dis = set()
    for lab in filter(None, x["fho_context_nouns"].split("|")):
        dis |= {w for w in e.parse_label(lab)[1] if w not in syns and w not in g["action_words"]}
    g["distractor_words"] = dis
    return g


def user_prompt(x: dict, g: dict) -> str:
    c = x["condition"]
    L = [f"What the person did: \"{x['narration']}\"",
         f"Object of the action (the thing the request is about): {g['object']}. In the command, name it with "
         f"one of these words (or its plural): {', '.join(g['object_syns'][:8])}."]
    if g["old_words"]:
        L.append(f"Do NOT mention {', '.join(sorted(g['old_words'])[:6])}.")
    if g["location"]:
        L.append(f"Location/place mentioned: {g['location']}.")
    L.append(f"Action: {g['action']}.")
    if c == "F":
        L.append("IMPORTANT: there are several similar objects of this kind in view. Do NOT add any detail that "
                 "would single one out: no colour, material, size, ordinal or position word (left/right/top/"
                 "nearest/first). Saying where the group is or where to put it is fine.")
    elif c == "E" and g["distractor_words"]:
        L.append(f"Never mention {', '.join(sorted(g['distractor_words']))}.")
    L.append("Return {\"command\": \"<the spoken request>\", \"object_phrase\": \"<the words in the command that "
             "name the object>\"}.")
    return "\n".join(L)


def errors(cmd: str, op: str, x: dict, g: dict) -> list[str]:
    errs = e.command_errors(cmd, op, x, g)
    if g["old_words"] and e.words_re(g["old_words"]).search(cmd.lower()):
        errs.append("v1 object named")
    return errs


def reference(text: str, span: str | None, x: dict, g: dict, beh: str) -> dict:
    low = text.lower()
    obj = e.spoken_object(span, g) if span else g["object"]
    aol = None
    for a in g["attrs"]:
        if span and re.search(rf"\b{re.escape(a)}\s+(\w+\s+)?{re.escape(span)}", low):
            aol = a
            break
    if aol is None and g["location_words"] and e.words_re(g["location_words"]).search(low):
        aol = g["location"]
    return {"action": g["action"], "object": obj, "attribute_or_location": aol, "expected_behavior": beh}


def plan(cfg: dict):
    src = {x["item_id"]: x for x in e.read_items(cfg)}
    v1 = {s: read_manifest(REPO / f"manifests/source/ego4d_cmd_{s}_v1.jsonl") for s in ("test", "train")}
    jobs = []
    for s in v1:
        for i, r in enumerate(v1[s]):
            if mismatched(r, src):
                x = src[r["meta"]["source_item_id"]]
                g = gold_v2(x)
                span = find_object(r["text"], g["object_syns"])
                if span is not None and e.command_errors(r["text"], span, x, g):
                    span = None          # names the object but fails a v2 validator (e.g. E names the distractor)
                jobs.append({"split": s, "idx": i, "rec": r, "x": x, "g": g, "keep_span": span})
    return src, v1, jobs


def run(cfg: dict, limit: int | None, base_url: str) -> dict:
    from openai import OpenAI

    src, v1, jobs = plan(cfg)
    if limit:   # dry run: mostly items that need new text, a few kept ones
        regen = [j for j in jobs if j["keep_span"] is None]
        keep = [j for j in jobs if j["keep_span"] is not None]
        jobs = regen[: limit - 4] + keep[:4]
    client = OpenAI(base_url=base_url, api_key="local", timeout=600)
    gc = cfg["generation"]
    sys_sha = hashlib.sha256(e.SYSTEM_PROMPT.encode()).hexdigest()[:16]
    work = (DATA_DIR / "dryrun" / "ego4d_cmd_v2") if limit else (DATA_DIR / "data_work" / "ego4d_cmd_v2")
    work.mkdir(parents=True, exist_ok=True)

    def one(j):
        x, g, r = j["x"], j["g"], j["rec"]
        beh = cfg["expected_behavior"][x["condition"]]
        if j["keep_span"] is not None:
            return j, r["text"], reference(r["text"], j["keep_span"], x, g, beh), r["meta"]["generator"], \
                j["keep_span"], False, []
        prompt = user_prompt(x, g)
        log = []
        for attempt in range(cfg["attempts"]):
            seed = cfg["seed"] + 7_000_000 + 1_000_000 * attempt + int(x["item_id"][2:])
            try:
                resp = client.chat.completions.create(
                    model=cfg["llm"]["served_name"], seed=seed, temperature=gc["temperature"], top_p=gc["top_p"],
                    max_tokens=gc["max_tokens"],
                    messages=[{"role": "system", "content": e.SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                    response_format={"type": "json_schema", "json_schema": {"name": "cmd", "schema": e.OUT_SCHEMA}},
                    extra_body={"chat_template_kwargs": gc.get("chat_template_kwargs", {})})
                out = json.loads(resp.choices[0].message.content)
                cmd = re.sub(r"\s+", " ", out["command"]).strip().strip('"')
                op = out["object_phrase"].strip().strip('"')
                errs = errors(cmd, op, x, g)
            except Exception as ex:  # noqa: BLE001
                cmd, op, errs = None, None, [f"llm error: {type(ex).__name__}: {ex}"[:300]]
            log.append({"attempt": attempt, "command": cmd, "object_phrase": op, "errors": errs})
            if not errs:
                gen = {"kind": "llm", "model": cfg["llm"]["hf_id"], "prompt_version": PROMPT_VERSION,
                       "system_prompt_sha256_16": sys_sha, "prompt": prompt, "seed": seed, "attempt": attempt,
                       "temperature": gc["temperature"], "top_p": gc["top_p"], "thinking": False}
                return j, cmd, reference(cmd, find_object(cmd, g["object_syns"]) or op, x, g, beh), gen, op, True, log
        verb = e.narration_verb(x["narration"]) or g["action"]
        verb = e.TEMPLATE_VERB.get(verb, verb) or g["action"]
        loc = f" on the {g['location']}" if g["location"] and x["verb_class"] == "place" else ""
        cmd = f"Please {verb} the {g['object']}{loc}."
        return j, cmd, reference(cmd, g["object"], x, g, beh), {"kind": "template", "llm_failures": len(log)}, \
            g["object"], True, log

    with ThreadPoolExecutor(cfg["concurrency"]) as ex:
        res = list(ex.map(one, jobs))
    out = {s: [dict(r) for r in v1[s]] for s in v1}
    stats = Counter()
    changed = {"object": [], "text": []}
    with open(work / "attempts.jsonl", "w") as f:
        for j, cmd, ref, gen, op, text_changed, log in res:
            f.write(json.dumps({"item_id": j["rec"]["item_id"], "attempts": log}, ensure_ascii=False) + "\n")
            r = j["rec"]
            meta = dict(r["meta"])
            meta.update(object_class=j["g"]["object"], object_phrase=op, fho_object=j["x"]["fho_object"],
                        v2_changed=text_changed, v1_text=r["text"], v1_reference=r["reference"],
                        v2_reason="referent = Ego4D fho_object (v1 used normalized_object)")
            if text_changed:
                meta["generator"] = gen
            new = dict(r, text=cmd, reference=ref, meta=meta)
            out[j["split"]][j["idx"]] = new
            changed["object"].append(r["item_id"])
            if text_changed:
                changed["text"].append(r["item_id"])
            stats[f"{j['split']}:{'text' if text_changed else 'ref_only'}:{gen.get('kind')}"] += 1
            for a in log:
                for er in a["errors"]:
                    stats["err: " + re.sub(r"[\[:].*", "", er)] += 1
    paths = {}
    for s in ("test", "train"):
        p = output_path(f"{e.STEM}_{s}", 2, limit)
        write(p, out[s], check_files=False)
        paths[s] = str(p)
        # everything not in the changed set is byte-identical to v1
        same = sum(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) for a, b in zip(v1[s], out[s]))
        n_changed = sum(1 for r in v1[s] if r["item_id"] in set(changed["object"]))
        assert same == len(v1[s]) - n_changed, (s, same, n_changed)
    (work / "changed_ids.json").write_text(json.dumps(changed, indent=0))
    summary = {"changed_object": len(changed["object"]), "changed_text": len(changed["text"]),
               "by_split": {s: {"object": sum(i in set(changed["object"]) for i in (r["item_id"] for r in v1[s])),
                                "text": sum(i in set(changed["text"]) for i in (r["item_id"] for r in v1[s]))}
                            for s in v1},
               "stats": dict(sorted(stats.items())), "paths": paths}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args(argv)
    if args.plan:
        _, _, jobs = plan(e.load_cfg())
        print(len(jobs), Counter((j["split"], j["keep_span"] is not None) for j in jobs))
        for j in [j for j in jobs if j["keep_span"]][:6] + [j for j in jobs if not j["keep_span"]][:6]:
            print(j["x"]["condition"], j["x"]["narration"], "|", j["rec"]["text"], "|", j["g"]["object"],
                  j["keep_span"], sorted(j["g"]["old_words"])[:4], sorted(j["g"]["distractor_words"])[:4])
    return 0


if __name__ == "__main__":
    sys.exit(main())
