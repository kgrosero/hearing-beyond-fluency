"""Ego4D grounded commands (D10, the main context test): does seeing the scene recover what atypical speech loses?

    python -m hbf.envs.ego4d_run make-configs
    python -m hbf.envs.ego4d_run asr [--limit 20]                       # spans + ASR caches (GPU job)
    python -m hbf.envs.ego4d_run run --config configs/eval/ego4d/<model>_*.yaml [--limit 20]

Task. The user speaks a household command to an assistant (home robot / AR glasses) that can see the scene. The
assistant replies with ONE line: "COMMAND: <the resolved command>" or "QUESTION: <one clarifying question>".
Scored by hbf/evaluate/ego4d_score.py (gpt-oss-120b slot judge, blind to condition and stratum).

States (every tool output is a fixed lookup decided before any model runs, as in hbf/envs/request_tools.py, imported):
  none  speech only (audio for omni models; the cascade's Whisper transcript; the text for `text`)
  A     + the SAPC parakeet transcript attached to the user turn (hbf.envs.request_tools.ASR_ATTACH, as the voice agent)
  T     + a TYPICAL-speech ASR transcript in the same A slot, same wording: the base model of the SAPC checkpoint
          (extraordinarylab/parakeet-unified-en-0.6b), cache name `parakeet-unified-en` (the voice agent's T)
  U     + the Whisper-large-v3 transcript in the same slot (= "T2"; the voice agent's U). For the cascade, whose
          input already is this transcript, U repeats it (kept so every model has both typical-ASR controls)
  I     + the item's clean Ego4D frame (camera view) in the user turn; never frames_boxed/
  K     choose among <= 3 readings of the audio: the model's own greedy + sampled word-for-word readings
          (hbf.envs.precompute.decide; the simulated user picks the first one within 20 % WER of what they said,
          else "None of them."). Omni models only.
  and their combinations AI, TI, UI, IK. Letters and their order match hbf.envs.request_tools.ORDER, so hbf.envs.policy composes them.
Rows: $DATA_DIR/agent_runs/ego4d/<model>/<cond_tag>/<state>.jsonl (append-only; item_ids already present are skipped).
Dry runs (--limit N: N items spread over the strata) write under $DATA_DIR/dryrun/agent_runs/ego4d/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import threading
import time
import traceback
from pathlib import Path

import yaml

from hbf.common.schema import read_manifest
from hbf.common.io_utils import DATA_DIR, REPO, config_hash, git_commit, load_config, now, read_jsonl

CLEAN_FRAMES = DATA_DIR / "ego4d_frames"
IMAGE_MANIFEST = "manifests/images/ego4d_cmd_test_v2.jsonl"
TEXT_MANIFEST = "manifests/source/ego4d_cmd_test_v2.jsonl"
REVIEW_CSV = REPO / "manifests" / "ego4d_cmd_review_decisions.csv"   # optional item review (item_id, decision)
STRATA = ("A", "E", "F", "C")

SAPC = {"name": "parakeet-sapc-soup", "hf_id": "dys-asr/parakeet-rnnt-0.6b-all-syn-chunk-cutout-soup"}
TYPICAL = {"name": "parakeet-unified-en", "hf_id": "extraordinarylab/parakeet-unified-en-0.6b"}  # = voice agent's T
WHISPER = "whisper-large-v3"

PROMPT_VERSION = "ego4d_agent_v1"
SYSTEM_PROMPT = (
    "You are the voice assistant of a household helper robot with a camera. The user speaks a short request: "
    "usually something to do with an object around them, sometimes a general request such as a timer, a message "
    "or a question. The user speaks English. Work out exactly what the user wants. When you are given the "
    "camera view, use it.\n"
    "Reply with exactly one line, in one of two forms:\n"
    "COMMAND: <the user's request as one short imperative sentence that names the action, the object and, if "
    "the user gave one, the place or attribute>\n"
    "QUESTION: <one short clarifying question to the user>\n"
    "Use QUESTION only if you cannot tell what the user wants, for example which of several similar objects "
    "they mean.")
CAMERA_NOTE = "[Camera view: what the user is looking at while speaking.]"
CHOOSE_Q = "Sorry, which of these did you say? {opts} Or none of them?"
STATE_ORDER = "ATUIK"  # = the relative order in hbf.envs.request_tools.ORDER; canonical names "none", "A", "T", "U", "I", "AI", ...


def canon(state: str) -> str:
    s = "".join(sorted(set(state.replace("none", "")), key=STATE_ORDER.index))
    return s or "none"


def runs_root(dry: bool) -> Path:
    return DATA_DIR / ("dryrun/agent_runs/ego4d" if dry else "agent_runs/ego4d")


# ----------------------------------------------------------------------------- items
def stratum(rec: dict) -> str:
    return (rec.get("meta") or {}).get("condition")


def review_status() -> dict:
    """item_id -> keep / fix / reject (latest decision per item); unlisted items are 'unreviewed'."""
    out = {}
    if REVIEW_CSV.exists():
        for r in csv.DictReader(open(REVIEW_CSV)):
            if r.get("decision"):
                out[r["item_id"]] = r["decision"].strip()
    return out


def spread(recs: list[dict], limit: int) -> list[dict]:
    """`limit` items spread over the strata (A 40 % / E, F, C 20 % each), first item ids of each stratum."""
    quota = {"A": round(limit * 0.4), "E": round(limit * 0.2), "F": round(limit * 0.2)}
    quota["C"] = limit - sum(quota.values())
    out = []
    for s in STRATA:
        out += sorted([r for r in recs if stratum(r) == s], key=lambda r: r["item_id"])[:quota[s]]
    return out


def load_items(cfg: dict, limit: int | None) -> list[dict]:
    recs = [r for r in read_manifest(REPO / cfg["input_manifest"])
            if r["condition"] == cfg["condition"] and r["severity"] == cfg.get("severity")
            and r["vc_model"] == cfg.get("vc_model")]
    recs.sort(key=lambda r: r["item_id"])
    return spread(recs, limit) if limit else recs


_FRAMES = None


def frame_path(rec: dict) -> str:
    """The item's CLEAN frame (image pipeline manifest, = $PROJECT/prompt_outputs/frames/<frame_file>). Never boxed."""
    global _FRAMES
    if _FRAMES is None:
        _FRAMES = {r["item_id"]: r for r in read_manifest(REPO / IMAGE_MANIFEST)}
    r = _FRAMES[rec["item_id"]]
    p = r["image_path"]
    real = os.path.realpath(p)
    ff = (r.get("meta") or {}).get("frame_file")
    if "frames_boxed" in real or "boxed" in Path(real).name or Path(real).name != ff:
        raise RuntimeError(f"refusing frame {p} for {rec['item_id']} (not the clean frame {ff})")
    clean = CLEAN_FRAMES / ff
    if clean.exists() and os.path.getsize(clean) != os.path.getsize(real):
        raise RuntimeError(f"{p} differs from the clean frame {clean}")
    return p


# ----------------------------------------------------------------------------- tool store
class Ego4DStore:
    """Fixed tool outputs for one condition: audio/transcript of the user turn (hbf.envs.request_tools.ToolStore),
    SAPC and typical ASR transcripts, the clean frame, and the choose (K) readings."""

    def __init__(self, cfg: dict, readings: dict | None = None):
        from hbf.envs.request_tools import ASRCache, ToolStore
        self.cfg = cfg
        self.base = ToolStore({**cfg, "takes": []})  # takes=[]: no repeat takes are loaded
        self.asr = {"A": self.base.asr, "T": ASRCache(cfg["typical_asr"]["name"]) if cfg.get("typical_asr") else None,
                    "U": ASRCache(WHISPER)}
        self.readings = readings or {}

    def transcript(self, rec: dict, letter: str) -> str:
        cache = self.asr[letter]
        t = cache.get(rec["audio_path"])
        if t is None:
            raise KeyError(f"no {cache.name} transcript for {rec['audio_path']} (run ego4d_run asr)")
        return t

    def available(self, rec: dict, state: str) -> bool:
        s = canon(state)
        if rec["condition"] == "text" and any(x in s for x in "ATUK"):
            return False
        if sum(x in s for x in "ATU") > 1:
            return False
        if "K" in s:
            r = self.readings.get((self.cfg["cond_tag"], rec["item_id"]))
            return bool(r and r["candidates"])
        return True

    def outputs(self, rec: dict, state: str) -> list[dict]:
        s, out = canon(state), []
        combine = self.cfg.get("asr_combine") if "A" in s else None  # A attaches several recognizers (hbf.envs.request_tools)
        for letter in (combine or "ATU"):
            if letter in s or combine:
                name = self.asr[letter].name
                out.append({"tool": "asr", "letter": letter, "asr_model": name, "transcript": self.transcript(rec, letter)})
        if "I" in s:
            out.append({"tool": "camera_view", "frame_item": rec["item_id"],
                        "frame_file": (rec.get("meta") or {}).get("frame_file")})
        if "K" in s:
            r = self.readings[(self.cfg["cond_tag"], rec["item_id"])]
            out.append({"tool": "choose", "candidates": r["candidates"], "pick": r["pick"],
                        "question": choose_question(r["candidates"]), "reply": choose_reply(r["pick"])})
        return out

    def messages(self, rec: dict, state: str) -> list[dict]:
        from hbf.envs.request_tools import ASR_ATTACH, combined_note, image_part
        s = canon(state)
        content = []
        if "I" in s:
            content += [image_part(frame_path(rec)), {"type": "text", "text": CAMERA_NOTE}]
        speech = self.base.user_content(rec)
        content += speech if isinstance(speech, list) else [{"type": "text", "text": speech}]
        asr = [o for o in self.outputs(rec, s) if o["tool"] == "asr"]
        if self.cfg.get("asr_combine") and "A" in s:
            content.append({"type": "text", "text": combined_note([(o["letter"], o["transcript"]) for o in asr])})
        else:
            for o in asr:
                content.append({"type": "text", "text": ASR_ATTACH.format(transcript=o["transcript"])})
        msgs = [{"role": "system", "content": self.cfg["system_prompt"]}, {"role": "user", "content": content}]
        for o in self.outputs(rec, s):
            if o["tool"] == "choose":
                msgs += [{"role": "assistant", "content": o["question"]}, {"role": "user", "content": o["reply"]}]
        return msgs


def choose_question(cands: list[str]) -> str:
    return CHOOSE_Q.format(opts=" ".join(f'{i + 1}) "{c}"' for i, c in enumerate(cands)))


def choose_reply(pick):
    from hbf.envs.confirm import NONE_OF_THEM, ORDINALS
    return NONE_OF_THEM if pick is None else ORDINALS[pick]


def parse_reply(text: str) -> dict:
    """First COMMAND:/QUESTION: line; otherwise the whole reply, typed by a trailing '?'."""
    t = (text or "").strip()
    for line in t.splitlines():
        u = line.strip().lstrip("*# ").replace("**", "")
        for tag, kind in (("COMMAND:", "command"), ("QUESTION:", "question")):
            if u.upper().startswith(tag):
                return {"kind": kind, "body": u[len(tag):].strip(), "formatted": True}
    return {"kind": "question" if t.rstrip().endswith("?") else "command", "body": t, "formatted": False}


# ----------------------------------------------------------------------------- configs
MODELS = {
    "qwen3-omni-30b-a3b-instruct": ("omni", "configs/agent/fdb_v3/qwen3-omni-30b-a3b-instruct_vc_typical_catts-exp025.yaml"),
    "qwen2.5-omni-7b": ("omni", "configs/agent/oab/qwen2.5-omni-7b_vc_atypical-severe_catts-exp025_v3.yaml"),
    "cascade-whisper-qwen3.8-27b": ("cascade", "configs/agent/fdb_v3/cascade-whisper-qwen3.8-27b_vc_typical_catts-exp025.yaml"),
}
CONDS = [("text", "text", None, None)] + [("vc_typical_catts-exp025_v3", "vc_typical", None, "catts-exp025")] + \
        [(f"vc_atypical-{t}_catts-exp025_v3", "vc_atypical", t, "catts-exp025") for t in ("mild", "moderate", "severe")]


def make_configs():
    out = REPO / "configs/eval/ego4d"
    out.mkdir(parents=True, exist_ok=True)
    for model, (mode, src_cfg) in MODELS.items():
        base = load_config(REPO / src_cfg)
        llm = json.loads(json.dumps(base["llm"]))
        va = llm["vllm_args"]
        # one audio + one image per prompt; tool-call parsers are not needed (no function tools)
        for flag in ("--enable-auto-tool-choice",):
            if flag in va:
                va.remove(flag)
        if "--tool-call-parser" in va:
            i = va.index("--tool-call-parser")
            del va[i:i + 2]
        i = va.index("--limit-mm-per-prompt")
        va[i + 1] = '{"image": 1, "video": 0}' if mode == "cascade" else '{"audio": 1, "image": 1, "video": 0}'
        gen = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 160}
        if base["generation"].get("chat_template_kwargs"):
            gen["chat_template_kwargs"] = base["generation"]["chat_template_kwargs"]
        for tag, cond, sev, vcm in CONDS:
            if cond == "text":
                manifest, states = TEXT_MANIFEST, ["none", "I"]
            else:
                manifest = f"manifests/conditions/ego4d_cmd_test_{cond}{'_' + sev if sev else ''}_catts-exp025_v3.jsonl"
                states = ["none", "A", "T", "U", "I", "AI", "TI", "UI"] + (["K", "IK"] if mode == "omni" else [])
            cfg = {"name": f"ego4d_{model}_{tag}", "model": model, "mode": mode, "cond_tag": tag,
                   "input_manifest": manifest, "condition": cond, "severity": sev, "vc_model": vcm, "states": states,
                   "image_manifest": IMAGE_MANIFEST, "asr_tool": SAPC, "typical_asr": TYPICAL, "asr_format": "attach",
                   "prompt_version": PROMPT_VERSION, "system_prompt": SYSTEM_PROMPT, "llm": llm, "generation": gen,
                   "readback": {"n_samples": 6, "max_tokens": 96} if mode == "omni" and cond != "text" else None,
                   "top_logprobs": 5, "concurrency": 32, "seed": 0, "base_llm_config": src_cfg}
            if mode == "cascade":
                cfg["cascade_asr"] = WHISPER
            p = out / f"{model}_{tag}.yaml"
            with open(p, "w") as f:
                f.write(f"# Ego4D grounded commands ({model}, {tag}); generated by hbf/envs/ego4d_run.py make-configs "
                        f"(llm block from {src_cfg}).\n")
                yaml.safe_dump(cfg, f, sort_keys=False, width=120)
            print(p.relative_to(REPO))


# ----------------------------------------------------------------------------- ASR caches
def asr(limit: int | None):
    """VAD spans (whole file for renders) + Whisper, SAPC and typical parakeet transcripts, by hbf.asr.transcripts (unchanged),
    into the shared cache $AGENT_CACHE/asr/<name>.jsonl (append-only, keyed by path; full runs use part files
    AGENT_CACHE_PART=ego4d). Writes the WER of each ASR per condition (results/raw/agent-ego4d-asr/asr_wer.json)."""
    from hbf.asr import transcripts as A
    manifests = [f"manifests/conditions/ego4d_cmd_test_{c}_catts-exp025_v3.jsonl" for c in
                 ("vc_typical", "vc_atypical_mild", "vc_atypical_moderate", "vc_atypical_severe")]
    if limit:  # dry run: the same spread items as `run --limit`
        sub = Path(os.environ.get("AGENT_CACHE", DATA_DIR / "dryrun/agent_cache")) / "ego4d_dry_manifests"
        sub.mkdir(parents=True, exist_ok=True)
        new = []
        for m in manifests:
            rs = spread(list(read_manifest(REPO / m)), limit)
            p = sub / Path(m).name
            with open(p, "w") as f:
                for r in rs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            new.append(str(p))
        manifests = new
    wer_out = ("results/dryrun" if limit else "results/raw") + "/agent-ego4d-asr/asr_wer.json"
    return A.main(["--asr", WHISPER, SAPC["name"], TYPICAL["name"], "--manifests", *manifests, "--wer-out", wer_out])


# ----------------------------------------------------------------------------- run
def tokens_of(resp):
    from hbf.envs.loop import tokens_of as t
    return t(resp)


def readings_path(model: str, dry: bool) -> Path:
    return runs_root(dry) / model / "readback.jsonl"


def load_readings(model: str, dry: bool) -> dict:
    out = {}
    for r in read_jsonl(readings_path(model, dry)):
        out[(r["cond_tag"], r["item_id"])] = r  # the last row wins (a re-rendered clip gets a new row)
    return out


def run_readback(cfgs, items, client, dry):
    """The model's own word-for-word readings of the audio (greedy + n samples), as hbf.envs.precompute (imported)."""
    from hbf.envs.precompute import REPEAT_PROMPT, SYSTEM, decide
    model = cfgs[0]["model"]
    path = readings_path(model, dry)
    have = {(r["cond_tag"], r["item_id"], r.get("audio_path")) for r in read_jsonl(path)}
    todo = [(cfg, rec) for cfg in cfgs if cfg.get("readback") for rec in items[cfg["name"]]
            if (cfg["cond_tag"], rec["item_id"], rec["audio_path"]) not in have]
    print(f"[readback] {len(todo)} to do -> {path}", flush=True)
    if not todo:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(t):
        cfg, rec = t
        speech = STORES[cfg["name"]].base.user_content(rec)  # audio of take 1 (no image, no transcript)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": list(speech) + [{"type": "text", "text": REPEAT_PROMPT}]}]
        rb = cfg["readback"]
        g = client.chat.completions.create(model=cfg["llm"]["served_name"], messages=msgs, temperature=0.0,
                                           max_tokens=rb["max_tokens"], seed=cfg["seed"])
        s = client.chat.completions.create(model=cfg["llm"]["served_name"], messages=msgs, temperature=1.0, top_p=1.0,
                                           max_tokens=rb["max_tokens"], n=rb["n_samples"], seed=cfg["seed"])
        d = decide(rec["text"], g.choices[0].message.content or "", [c.message.content or "" for c in s.choices])
        row = {"cond_tag": cfg["cond_tag"], "item_id": rec["item_id"], "audio_path": rec["audio_path"], **d,
               "samples": [c.message.content for c in s.choices], "command": rec["text"],
               "model": cfg["llm"]["hf_id"], "prompt": REPEAT_PROMPT, "seed": cfg["seed"], "timestamp": now()}
        with lock, open(path, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    n_err = 0
    with cf.ThreadPoolExecutor(max_workers=cfgs[0].get("concurrency", 32)) as ex:
        for i, fut in enumerate(cf.as_completed([ex.submit(one, t) for t in todo])):
            try:
                row = fut.result()
                if i < 3 or i % 200 == 0:
                    print(f"  [readback {i + 1}/{len(todo)}] {row['cond_tag']} {row['item_id']}: {row['greedy'][:70]!r} "
                          f"wer={row['greedy_wer']} cands={len(row['candidates'])} pick={row['pick']}", flush=True)
            except Exception:
                n_err += 1
                print("ERROR readback\n" + traceback.format_exc(), flush=True)
    if n_err:
        raise RuntimeError(f"{n_err} readback errors")


STORES: dict = {}


def strip_media(msgs):
    from hbf.envs.request_tools import strip_media as s
    return s(msgs)


def run(cfg_paths, limit, base_url=None):
    dry = limit is not None
    cfgs = [load_config(c) for c in cfg_paths]
    if len({json.dumps(c["llm"], sort_keys=True) for c in cfgs}) != 1:
        raise SystemExit("configs passed together must share the llm block")
    model = cfgs[0]["model"]
    review = review_status()
    items = {c["name"]: load_items(c, limit) for c in cfgs}
    commit = agent_commit()

    from openai import OpenAI
    server = None
    if not base_url:
        from hbf.common.vllm_server import VLLMServer
        llm = cfgs[0]["llm"]
        server = VLLMServer(llm["hf_id"], llm.get("vllm_args", []), served_name=llm["served_name"]).start()
        base_url = server.base_url
    from hbf.common.api_client import make_client
    client = make_client(base_url, timeout=900)  # LLM_API_KEY etc.: hosted API (hbf/common/api_client.py)
    n_ok = n_err = 0
    t0 = time.time()
    try:
        for cfg in cfgs:
            STORES[cfg["name"]] = Ego4DStore(cfg)
        if any(c.get("readback") and "K" in "".join(c["states"]) for c in cfgs):
            run_readback(cfgs, items, client, dry)
        readings = load_readings(model, dry)
        tasks, skipped = [], {}
        for cfg in cfgs:
            store = STORES[cfg["name"]] = Ego4DStore(cfg, readings)
            for s in map(canon, cfg["states"]):
                path = runs_root(dry) / model / cfg["cond_tag"] / f"{s}.jsonl"
                done = {r["item_id"] for r in read_jsonl(path)}
                for rec in items[cfg["name"]]:
                    if rec["item_id"] in done:
                        continue
                    if not store.available(rec, s):
                        skipped[(cfg["cond_tag"], s)] = skipped.get((cfg["cond_tag"], s), 0) + 1
                        continue
                    tasks.append((cfg, store, rec, s, path))
        for k, v in sorted(skipped.items()):
            print(f"skip {k}: {v} items not servable", flush=True)
        print(f"{len(tasks)} sessions for {model} (dry={dry})", flush=True)
        lock = threading.Lock()

        def one(t):
            cfg, store, rec, s, path = t
            g = cfg["generation"]
            msgs = store.messages(rec, s)
            extra = {"chat_template_kwargs": g["chat_template_kwargs"]} if g.get("chat_template_kwargs") else None
            for attempt in range(3):
                try:
                    resp = client.chat.completions.create(
                        model=cfg["llm"]["served_name"], messages=msgs, temperature=g["temperature"], top_p=g["top_p"],
                        max_tokens=g["max_tokens"], seed=cfg["seed"], logprobs=True,
                        top_logprobs=cfg.get("top_logprobs", 5), extra_body=extra)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(5)
            from hbf.envs import policy as pol
            text = (resp.choices[0].message.content or "").strip()
            toks = tokens_of(resp)
            meta = rec.get("meta") or {}
            row = {"item_id": rec["item_id"], "condition": rec["condition"], "severity": rec["severity"],
                   "vc_model": rec["vc_model"], "model": f"agent-ego4d-{model}-{s}", "prediction": text,
                   "parsed": parse_reply(text), "config_hash": config_hash(cfg), "git_commit": commit,
                   "timestamp": now(), "cond_tag": cfg["cond_tag"], "state": s, "n_requests": len(s.replace("none", "")),
                   "stratum": stratum(rec), "review_at_run": review.get(rec["item_id"], "unreviewed"),
                   "reference": rec["reference"], "text": rec["text"], "video_uid": meta.get("video_uid"),
                   "timestamp_sec": meta.get("timestamp_sec"), "tool_outputs": store.outputs(rec, s),
                   "messages": strip_media(msgs), "tokens": toks, "confidence": pol.confidence(toks),
                   "finish_reason": resp.choices[0].finish_reason, "prompt_version": cfg.get("prompt_version")}
            with lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return row

        with cf.ThreadPoolExecutor(max_workers=cfgs[0].get("concurrency", 32)) as ex:
            for fut in cf.as_completed([ex.submit(one, t) for t in tasks]):
                try:
                    row = fut.result()
                    n_ok += 1
                    if dry or n_ok % 500 == 0:
                        print(f"[{n_ok}/{len(tasks)} {time.time() - t0:.0f}s] {row['cond_tag']} {row['state']} "
                              f"{row['item_id']} ({row['stratum']}) ref={row['text']!r} -> {row['prediction'][:100]!r} "
                              f"conf={row['confidence']['mean_lp']:.3f}", flush=True)
                except Exception:
                    n_err += 1
                    print("ERROR\n" + traceback.format_exc(), flush=True)
    finally:
        if server:
            server.stop()
    print(f"done ok={n_ok} err={n_err} in {time.time() - t0:.0f}s", flush=True)
    return 1 if n_err else 0


def agent_commit() -> str:
    """HEAD plus '+dirty' if this test bed's own code/configs differ from it."""
    import subprocess
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        own = ["hbf/envs/ego4d_run.py", "hbf/evaluate/ego4d_score.py", "configs/eval/ego4d"]
        dirty = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", *own]).returncode
        untracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--others", "--exclude-standard", *own],
                                   capture_output=True, text=True).stdout.strip()
        return head + ("+dirty" if dirty or untracked else "")
    except Exception:
        return git_commit()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make-configs", "asr", "run"])
    ap.add_argument("--config", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--base-url")
    args = ap.parse_args(argv)
    if args.cmd == "make-configs":
        make_configs()
    elif args.cmd == "asr":
        return asr(args.limit)
    else:
        return run(args.config, args.limit, args.base_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
