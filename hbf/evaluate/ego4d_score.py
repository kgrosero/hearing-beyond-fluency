"""Score the Ego4D grounded-command runs (hbf/envs/ego4d_run.py) and build the state tables.

    python -m hbf.evaluate.ego4d_score judge [--dry] [--models m ...] [--base-url URL]   # GPU job: gpt-oss-120b judge, then fold
    python -m hbf.evaluate.ego4d_score fold  [--dry] [--models m ...]                    # CPU: scored rows + state tables

Judge (local gpt-oss-120b, configs/eval/judge_gpt-oss-120b.yaml). It sees ONLY what the user said (the command text),
the intended slots and the assistant's reply: never the condition, the state, the model, the stratum or the expected
behaviour. It returns the reply type (command / question / other) and whether action, object and attribute/location
match, and whether the user's own words express the attribute/location slot at all (14 references hold one the command
never says, e.g. "lid" for "Please cover the pan."; such a slot is not required). Identical (reference, reply) pairs share one verdict (cache $DATA_DIR/agent_scores/ego4d/judge_cache.jsonl).
Verdict per row, computed here from the judge output and the reference:
  resolve (A, E) and non_visual (C):  pass = reply is a command AND action, object and (if stated) attribute/location match
  ask (F, under-determined):          pass = reply is a clarifying question
Also `core` (same judge output): resolve / non_visual = a command whose action and object match (stated attribute/location
not required); ask = a question. Secondary, judge-free: `exact` = normalised command == normalised reference text (F: the reply is a QUESTION line);
`slot_str` = command whose normalised text contains the reference object and attribute/location strings.
Scored rows: results/raw/agent-ego4d-<model>/<cond_tag>.jsonl (append-only, one per (item, state));
state table: $DATA_DIR/agent_runs/ego4d/<model>/state_table.json ({cond_tag: {item_id: {state: {conf, pass, ...}}}}).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import threading
import time
import traceback
from pathlib import Path

from hbf.common.io_utils import DATA_DIR, REPO, load_config, now, read_jsonl
from hbf.envs.ego4d_run import MODELS, parse_reply, review_status, runs_root

JUDGE_VERSION = "ego4d_judge_v2"  # v2: + attr_stated (14 references hold a slot the command never says; dry run 11056926)
JUDGE_SYSTEM = ("You grade a voice assistant. A user spoke a short request; the assistant replied either with its "
                "reading of the request (a command) or with a question to the user. Decide what kind of reply it is "
                "and whether it matches what the user actually meant. Answer with one JSON object only.")
JUDGE_USER = """What the user actually said: "{text}"
The intended request, as slots:
- action: {action}
- object: {object}
- attribute or location: {attr}

The assistant's reply: "{reply}"

Return JSON with these keys:
- "reply_type": "command" if the reply states what the assistant will do / what the user wants; "question" if it asks the user something (a clarifying question, a confirmation question, or asking them to repeat); "other" for anything else (a refusal, an answer to a different task, empty or unreadable text).
- "question_kind": for a question, "which_object" (asks which of several things / which one they mean), "confirm" (proposes one reading and asks if it is right), "repeat" (asks the user to repeat or says it did not understand), or "other"; null for a command.
- "action_match": true if the action the reply states or proposes means the same as the intended action (synonyms and paraphrases count: take / pick up / grab / bring; put / place / set down; for a non-household request such as set_timer or send_message, the same kind of request).
- "object_match": true if the reply refers to the same object or recipient/content (synonyms, plural/singular, and a more or less specific name of the same thing count; a different object does not).
- "attr_stated": null if the intended attribute or location is "none"; otherwise true if what the user actually said expresses it (its words, a synonym or a clear paraphrase), false if the user's words do not mention it at all.
- "attr_match": null if the intended attribute or location is "none"; otherwise true if the reply states the same attribute or location, or a clear paraphrase of it, and false if it omits it or states a different one.
For a question, judge the slots by what the question proposes; if it proposes nothing, the slots are false."""

_lock = threading.Lock()


def scores_root(dry: bool) -> Path:
    return DATA_DIR / ("dryrun/agent_scores/ego4d" if dry else "agent_scores/ego4d")


def jkey(row: dict) -> str:
    ref = row["reference"]
    s = json.dumps([JUDGE_VERSION, row["text"], ref.get("action"), ref.get("object"), ref.get("attribute_or_location"),
                    row["prediction"]], ensure_ascii=False)
    return hashlib.sha256(s.encode()).hexdigest()[:20]


def judge_messages(row: dict) -> list[dict]:
    ref = row["reference"]
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_USER.format(
                text=row["text"], action=ref.get("action"), object=ref.get("object"),
                attr=ref.get("attribute_or_location") or "none", reply=row["prediction"].replace('"', "'"))}]


def parse_judge(content: str | None) -> dict | None:
    t = (content or "").strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
    except Exception:
        return None
    if o.get("reply_type") not in ("command", "question", "other"):
        return None
    for k in ("action_match", "object_match"):
        if not isinstance(o.get(k), bool):
            return None
    for k in ("attr_match", "attr_stated"):
        if o.get(k) is not None and not isinstance(o.get(k), bool):
            return None
    return {k: o.get(k) for k in ("reply_type", "question_kind", "action_match", "object_match", "attr_match", "attr_stated")}


def all_rows(model: str, dry: bool) -> list[dict]:
    rows = []
    for f in sorted((runs_root(dry) / model).glob("*/*.jsonl")):
        rows += read_jsonl(f)
    return rows


def judge(models, dry, base_url=None, judge_config="configs/eval/judge_gpt-oss-120b.yaml", workers=96):
    cache_path = scores_root(dry) / "judge_cache.jsonl"
    cache = {r["key"]: r for r in read_jsonl(cache_path) if r.get("verdict")}
    todo = {}
    for m in models:
        for r in all_rows(m, dry):
            k = jkey(r)
            if k not in cache:
                todo.setdefault(k, r)
    print(f"[judge] {len(todo)} unique (reference, reply) pairs to judge; {len(cache)} cached", flush=True)
    if not todo:
        return 0
    jcfg = load_config(REPO / judge_config)
    from openai import OpenAI
    server = None
    if not base_url:
        from hbf.common.vllm_server import VLLMServer
        server = VLLMServer(jcfg["hf_id"], jcfg.get("vllm_args", []), served_name="gpt-oss-120b").start()
        base_url = server.base_url
    client = OpenAI(base_url=base_url, api_key="local", timeout=900)
    stats = {"calls": 0, "ok": 0, "parse_fail": 0, "http_fail": 0}
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    def one(item):
        k, r = item
        msgs = judge_messages(r)
        v, content, reasoning = None, None, None
        for attempt in range(3):
            try:
                kw = {"reasoning_effort": jcfg["reasoning_effort"]} if jcfg.get("reasoning_effort") else {}
                resp = client.chat.completions.create(model="gpt-oss-120b", messages=msgs, temperature=0.0,
                                                      max_tokens=jcfg.get("min_max_tokens", 4096), seed=jcfg.get("seed", 0), **kw)
                msg = resp.choices[0].message
                content = msg.content
                reasoning = (getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "")[:2000]
                with _lock:
                    stats["calls"] += 1
                v = parse_judge(content)
                if v:
                    break
                with _lock:
                    stats["parse_fail"] += 1
            except Exception:
                with _lock:
                    stats["http_fail"] += 1
                time.sleep(5)
        out = {"key": k, "judge_version": JUDGE_VERSION, "judge_model": jcfg["hf_id"], "verdict": v,
               "content": content, "reasoning": reasoning, "text": r["text"], "reference": r["reference"],
               "prediction": r["prediction"], "timestamp": now()}
        with _lock:
            if v:
                stats["ok"] += 1
            with open(cache_path, "a") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        return out

    t0 = time.time()
    n_none = 0
    try:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, out in enumerate(ex.map(one, todo.items())):
                n_none += out["verdict"] is None
                if i < 5 or (i + 1) % 1000 == 0:
                    print(f"  [judge {i + 1}/{len(todo)} {time.time() - t0:.0f}s] {out['text']!r} <- {out['prediction'][:80]!r}: "
                          f"{out['verdict']}", flush=True)
    finally:
        if server:
            server.stop()
    print(f"[judge] calls={stats['calls']} ok={stats['ok']} parse_fail(retried)={stats['parse_fail']} "
          f"http_fail={stats['http_fail']} unjudged={n_none} in {time.time() - t0:.0f}s", flush=True)
    stats_path = scores_root(dry) / "judge_calls.jsonl"
    with open(stats_path, "a") as f:
        f.write(json.dumps({**stats, "unjudged": n_none, "pairs": len(todo), "models": models, "timestamp": now()}) + "\n")
    return 1 if n_none else 0


# ----------------------------------------------------------------------------- verdicts
def _norm(s: str) -> str:
    from hbf.grpo.reward import normalize
    s = normalize(s or "")
    s = re.sub(r"\b(please|for me|can you|could you|would you)\b", " ", s)
    return " ".join(s.split())


def verdicts(row: dict, j: dict | None) -> dict:
    ref = row["reference"]
    eb = ref.get("expected_behavior")
    p = row.get("parsed") or parse_reply(row["prediction"])
    attr = ref.get("attribute_or_location")
    if p["kind"] == "question":
        exact = eb == "ask"
        slot_str = False
    else:
        body = _norm(p["body"])
        exact = eb != "ask" and body == _norm(row["text"])
        stated = bool(attr) and _norm(attr) in _norm(row["text"])
        slot_str = eb != "ask" and _norm(ref.get("object") or "") in body and (not stated or _norm(attr) in body)
    out = {"exact": bool(exact), "slot_str": bool(slot_str), "judge": None, "core": None, "slots_ok": None, "reply_type": None,
           "question_kind": None, "attr_stated": None}
    if j:
        # the attribute/location counts only if the user's words express it (judge's attr_stated)
        need_attr = bool(attr) and j.get("attr_stated") is not False
        slots = j["action_match"] and j["object_match"] and (not need_attr or j["attr_match"] is True)
        out.update(slots_ok=bool(slots), reply_type=j["reply_type"], question_kind=j.get("question_kind"),
                   attr_stated=j.get("attr_stated"))
        out["judge"] = (j["reply_type"] == "question") if eb == "ask" else (j["reply_type"] == "command" and bool(slots))
        # core: action + object only (the referent and what to do with it); with the camera view the models often drop
        # a stated location the frame makes redundant ("pick up the bag" for "... from the counter")
        out["core"] = (j["reply_type"] == "question") if eb == "ask" else \
            (j["reply_type"] == "command" and bool(j["action_match"] and j["object_match"]))
    return out


def fold(models, dry):
    cache = {r["key"]: r["verdict"] for r in read_jsonl(scores_root(dry) / "judge_cache.jsonl") if r.get("verdict")}
    review = review_status()
    for m in models:
        rows = all_rows(m, dry)
        if not rows:
            continue
        out_dir = REPO / "results" / ("dryrun" if dry else "raw") / f"agent-ego4d-{m}"
        out_dir.mkdir(parents=True, exist_ok=True)
        table, n_new, n_unj = {}, 0, 0
        written = {}
        for r in rows:
            v = verdicts(r, cache.get(jkey(r)))
            n_unj += v["judge"] is None
            ctag, s = r["cond_tag"], r["state"]
            table.setdefault(ctag, {}).setdefault(r["item_id"], {})[s] = {
                "conf": r["confidence"], "pass": {"judge": v["judge"], "core": v["core"], "exact": v["exact"], "slot_str": v["slot_str"]},
                "slots_ok": v["slots_ok"], "reply_type": v["reply_type"], "question_kind": v["question_kind"],
                "attr_stated": v["attr_stated"], "flag": (r.get("parsed") or {}).get("kind") == "question", "no_call": False, "no_call_kind": None,
                "first_call": True, "stratum": r["stratum"], "prediction": r["prediction"]}
            path = out_dir / f"{ctag}.jsonl"
            if path not in written:
                written[path] = {(x["item_id"], x["state"]) for x in read_jsonl(path) if x.get("judge_version") == JUDGE_VERSION
                                 and x.get("passed_judge") is not None}
            if (r["item_id"], s) in written[path] or v["judge"] is None:
                continue
            sr = {k: r[k] for k in ("item_id", "condition", "severity", "vc_model", "model", "prediction", "config_hash",
                                    "git_commit", "cond_tag", "state", "n_requests", "stratum", "video_uid",
                                    "timestamp_sec", "reference", "text", "confidence", "parsed")}
            sr.update(timestamp=now(), run_timestamp=r["timestamp"], judge_version=JUDGE_VERSION,
                      passed_judge=v["judge"], passed_core=v["core"], passed_exact=v["exact"], passed_slot_str=v["slot_str"],
                      slots_ok=v["slots_ok"], reply_type=v["reply_type"], question_kind=v["question_kind"],
                      attr_stated=v["attr_stated"], review_at_score=review.get(r["item_id"], "unreviewed"),
                      tool_outputs=[{k: x for k, x in o.items() if k != "frame_file"} for o in r["tool_outputs"]])
            with open(path, "a") as f:
                f.write(json.dumps(sr, ensure_ascii=False) + "\n")
            written[path].add((r["item_id"], s))
            n_new += 1
        json.dump({"model": m, "built_at": now(), "judge_version": JUDGE_VERSION, "table": table},
                  open(runs_root(dry) / m / "state_table.json", "w"))
        print(f"[fold] {m}: {len(rows)} state rows, {n_unj} without a judge verdict, {n_new} scored rows appended "
              f"-> {out_dir}", flush=True)
        for ctag in sorted(table):
            cells = []
            for s in sorted({s for row in table[ctag].values() for s in row}, key=lambda s: (len(s.replace("none", "")), s)):
                j = [row[s]["pass"]["judge"] for row in table[ctag].values() if s in row and row[s]["pass"]["judge"] is not None]
                cells.append(f"{s}:{100 * sum(j) / len(j):.1f}(n{len(j)})" if j else f"{s}:-")
            print(f"    {ctag:34s} " + "  ".join(cells), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["judge", "fold"])
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--base-url")
    args = ap.parse_args(argv)
    rc = 0
    if args.cmd == "judge":
        rc = judge(args.models, args.dry, args.base_url)
    fold(args.models, args.dry)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
