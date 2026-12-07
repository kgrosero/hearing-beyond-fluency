"""Fixed-state (oracle) runs on the agentic TRAIN tasks, the train-side C/K tool outputs, and the SFT set.

    export AGENT_CACHE=$DATA_DIR/rl_cache/agent_cache
    python -m hbf.labels.oracle_agentic fdb-base     --config configs/rl/agentic_train.yaml [--limit 20]   # GPU, Qwen2.5
    python -m hbf.labels.oracle_agentic fdb-ck       --config ... [--limit 20]                            # GPU, Qwen2.5
    python -m hbf.labels.oracle_agentic ego4d-states --config ... [--limit 20]                            # GPU, Qwen2.5
    python -m hbf.labels.oracle_agentic qwen3        --config ... [--limit 20]                            # GPU x2, TP=2
    python -m hbf.labels.oracle_agentic build-sft    --config ... [--limit 20]                            # CPU
    python -m hbf.labels.oracle_agentic counts       --config ...                                         # CPU
  round 3 (configs/rl/agentic_train_v3.yaml, AGENT_CACHE=$DATA_DIR/rl_cache/agent_cache_v3):
    python -m hbf.labels.oracle_agentic fdb-v3-seed  --config ...      # CPU: image-free states / candidates / C/K from v1
    python -m hbf.labels.oracle_agentic fdb-v3       --config ...      # GPU: states in price order, picture bases' C/K
    python -m hbf.labels.oracle_agentic qwen3 --beds fdb --config ...  # GPU x2;  then build-sft (cheapest = lowest price)

FDB state runs = the voice agent's test-time loop on the train items (hbf.envs.loop.run_state, imported: plain FDB
system prompt + 12 tools, ASR attached to the user turn, image as an ask-for-picture exchange, C/K as read-back / options
exchanges; Session runs the tool loop against MockAPIRegistry), with the voice agent's own model blocks (Qwen2.5-Omni:
tools template + hermes parser + lenient parse + bare-JSON wrap; Qwen3-Omni: TP=2). Pass = hbf.grpo.reward_agentic.fdb_correct.
  fdb-base: states none / A / I / AI for EVERY task (they are the bases of confirm / choose, which the policy may request in
            any state), then the choose candidates of each base state (greedy proposal + distinct first calls of 6 samples
            at T=1, as hbf.envs.loop.gen_candidates), then the C/K decisions with the train RULE
            (hbf.grpo.reward_agentic.first_call_match; the test bed uses the judge) into the ToolStore caches
            $AGENT_CACHE/{confirm/<model>.jsonl, choose/<model>.decisions.jsonl} (train cond_tags only).
  fdb-ck:   staged C / K states for the tasks with no passing cheaper state: level 1 C, K; level 2 AC, AK, IC, IK; level 3
            AIC, AIK (a level runs only for tasks with no pass at a lower level, which is exact for the cheapest state).
Ego4D state runs = the Ego4D test bed's rendering (hbf.envs.ego4d_run: SYSTEM_PROMPT, frame + CAMERA_NOTE before the audio,
ASR attached, K as a choose exchange), its model blocks; readings (K) = the base model's greedy + 6 sampled word-for-word
readings, decided by hbf.envs.precompute.decide (as hbf.envs.ego4d_run.run_readback). Staged none; A, I, K; AI, AK, IK; AIK.
F items (under-determined, correct = ask) are not run: their target is synthetic (build-sft).
qwen3: Qwen3-Omni on the tasks Qwen2.5-Omni never passed: FDB none / A / I / AI, Ego4D none; A, I, K; AI, AK, IK; AIK (staged).
Rows: $DATA_DIR/rl_oracle/<cfg>/<bed>/<llm>/states.jsonl (append-only, resumable; dry runs under $DATA_DIR/dryrun/rl/).

build-sft: per task the cheapest passing state (fewest requests, then ORDER) of Qwen2.5-Omni ("own"), else of Qwen3-Omni
("qwen3"), else for SEVERE only a passing trajectory of the same item in vc_typical / mild (own first, then Qwen3; "cross")
with the requests of the cheapest severe state whose tool outputs support it (FDB: I with an image that shows the stated
arguments (image pipeline readability check: all gold values read), or A with every expected string argument in the
transcript; Ego4D: I (the frame shows the referent), A with the object word in the transcript, or K with a right reading).
Ego4D F items: state I + a which-object question ("QUESTION: Which <object> do you mean?"). Every trajectory is replayed in the
RL env (hbf.envs.env_agentic: request turns, then the target assistant turns with the env's own tool responses) and kept only
if the train reward passes it. Output: $DATA_DIR/rl_sft/<cfg>.jsonl (+ .counts.json).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import concurrent.futures as cf
import hashlib
import json
import threading
import time
import traceback
from pathlib import Path

from hbf.envs import request_tools as T
from hbf.common.io_utils import DATA_DIR, REPO, load_config, now, read_jsonl
from hbf.envs import env_agentic as EA
from hbf.grpo.reward_agentic import ego4d_correct, fdb_correct, first_call_match

FDB_BASE = ["none", "A", "I", "AI"]
FDB_CK_LEVELS = [["C", "K"], ["AC", "AK", "IC", "IK"], ["AIC", "AIK"]]
EGO_LEVELS = [["none"], ["A", "I", "K"], ["AI", "AK", "IK"], ["AIK"]]
FDB_Q3_LEVELS = [["none"], ["A", "I"], ["AI"]]
_lock = threading.Lock()


def out_path(cfg, bed: str, llm: str, dry: bool) -> Path:
    return DATA_DIR / ("dryrun/rl" if dry else "") / "rl_oracle" / cfg["name"] / bed / llm / "states.jsonl"


def tier(rec) -> str:
    return rec["severity"] or rec["condition"]


def load_rows(path: Path, tasks: list) -> list[dict]:
    """Rows made from the task's CURRENT audio only , re-scored with the CURRENT train reward
    (the stored `correct` is the reward at run time)."""
    cur = {t["task_id"]: t for t in tasks}
    out = []
    for r in read_jsonl(path):
        t = cur.get(r["task_id"])
        if t is None or r.get("audio_path") != t["rec"]["audio_path"]:
            continue
        rec = t["rec"]
        if "actual_tool_calls" in r:
            r["correct"] = fdb_correct(rec["reference"], r["actual_tool_calls"])
            if r.get("extra_requests") or r.get("error"):  # round-4 (fdb-r4) rows: requests beyond the forced state
                r["correct"] = False
        elif "answer" in r:
            r["correct"] = ego4d_correct(r["answer"], rec["reference"], rec["text"], rec.get("meta") or {})
        out.append(r)
    return out


def oracle_cfg(cfg: dict, key: str) -> dict:
    return load_config(REPO / cfg["oracle_llm"][key])


def start_server(llm: dict):
    from hbf.common.vllm_server import VLLMServer
    return VLLMServer(llm["hf_id"], llm.get("vllm_args", []), served_name=llm["served_name"]).start()


# ----------------------------------------------------------------------------- FDB
def fdb_run_cfg(cfg: dict, env, llm_cfg: dict, cond_tag: str) -> dict:
    """A voice-agent-style config for hbf.envs.loop.run_state over the env's ToolStore."""
    keep = ("llm", "generation", "max_tool_rounds", "top_logprobs", "lenient_tool_parse", "wrap_bare_json", "provider",
            "asr_format", "seed")
    rc = {k: llm_cfg[k] for k in keep if k in llm_cfg}
    rc.update(model=cfg["model"], mode="omni", cond_tag=cond_tag, input_manifest=env.store.cfg["input_manifests"][0],
              condition=env.store.cfg["condition"], severity=env.store.cfg["severity"], name=f"rl_{cond_tag}")
    return rc


def slim_fdb(res: dict) -> dict:
    tr = [{"round": s["round"], "text": s["text"], "tool_calls": s["tool_calls"]} for s in res["trace"]]
    return {"actual_tool_calls": [{"function": c["function"], "args": c["args"]} for c in res["actual_tool_calls"]],
            "transcript": res["transcript"], "trace": tr, "confidence": res["confidence"],
            "first_tool_calls": (res.get("first_message") or {}).get("tool_calls"),
            "n_bare_json_wrapped": res.get("n_bare_json_wrapped")}


def fdb_states(cfg, tasks, envs, llm_key: str, levels: list[list[str]], out: Path, only: set | None, staged: bool,
               client, llm_cfg: dict, concurrency: int = 48):
    import hbf.envs.loop as L
    from hbf.common.io_utils import git_commit
    _c = git_commit()
    L.agent_commit = lambda: _c  # run_state stamps every row; one git call instead of three per session
    run_state = L.run_state
    rows = load_rows(out, tasks)
    done = {(r["task_id"], r["state"]) for r in rows}
    passed = {r["task_id"] for r in rows if r["correct"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    rcfgs = {}
    for k, states in enumerate(levels):
        jobs = []
        for t in tasks:
            if only is not None and t["task_id"] not in only:
                continue
            if staged and t["task_id"] in passed:
                continue
            env = EA.env_of(envs, t)
            for s in states:
                if (t["task_id"], s) in done or not env.store.available(t["rec"], s):
                    continue
                jobs.append((t, s))
        t0 = time.time()
        print(f"[fdb {llm_key}] level {k} {states}: {len(jobs)} state runs", flush=True)

        def one(job):
            t, s = job
            env = EA.env_of(envs, t)
            rc = rcfgs.setdefault(t["cond_tag"], fdb_run_cfg(cfg, env, llm_cfg, t["cond_tag"]))
            res = run_state(rc, env.store, t["rec"], s, client)
            ok = fdb_correct(t["rec"]["reference"], res["actual_tool_calls"])
            row = {"task_id": t["task_id"], "item_id": t["rec"]["item_id"], "cond_tag": t["cond_tag"],
                   "audio_path": t["rec"]["audio_path"], "severity": t["rec"]["severity"], "state": s,
                   "n_requests": T.n_requests(s), "correct": ok, "llm": llm_cfg["llm"]["hf_id"], "timestamp": now(),
                   **slim_fdb(res)}
            with _lock, open(out, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return row
        n_err = 0
        with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
            for i, fut in enumerate(cf.as_completed([ex.submit(one, j) for j in jobs])):
                try:
                    r = fut.result()
                    if r["correct"]:
                        passed.add(r["task_id"])
                    if i < 3 or (i + 1) % 1000 == 0:
                        print(f"  [{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {r['task_id']} {r['state']} "
                              f"calls={[c['function'] for c in r['actual_tool_calls']]} ok={r['correct']}", flush=True)
                except Exception:
                    n_err += 1
                    if n_err <= 5:
                        print("ERROR\n" + traceback.format_exc(), flush=True)
        print(f"[fdb {llm_key}] level {k} done in {time.time() - t0:.0f}s, errors {n_err}, passed {len(passed)}/"
              f"{len(tasks if only is None else only)}", flush=True)


def candidates_path(cfg, dry) -> Path:
    return DATA_DIR / ("dryrun/rl" if dry else "") / "rl_oracle" / cfg["name"] / "fdb" / "qwen2.5" / "candidates.jsonl"


def fdb_candidates(cfg, tasks, envs, rows: list, client, llm_cfg: dict, out: Path, n: int = 6, k: int = 3,
                   concurrency: int = 48):
    """Choose candidates per (task, base state): the stored greedy proposal, then distinct first calls among n samples."""
    from hbf.envs.loop import cand_key, wrap_bare_json
    from hbf.envs import fdb_tools
    from hbf.envs.fdb_offline import coerce_args, lenient_tool_calls
    have = {(r["task_id"], r["state"]) for r in read_jsonl(out)}
    by = {(r["task_id"], r["state"]): r for r in rows if r["state"] in FDB_BASE}
    tmap = {t["task_id"]: t for t in tasks}
    jobs = [key for key in by if key not in have and key[0] in tmap]
    print(f"[candidates] {len(jobs)} sets to sample -> {out}", flush=True)
    g = llm_cfg.get("generation", {})

    def proposal_of(tcs):
        for tc in tcs:
            try:
                raw = json.loads(tc["arguments"] or "{}")
                if not isinstance(raw, dict):
                    continue
                try:
                    args = coerce_args(tc["name"], raw)
                except Exception:
                    args = raw
                return {"function": tc["name"], "args": args}
            except Exception:
                continue
        return None

    def one(key):
        tid, s = key
        t = tmap[tid]
        store = EA.env_of(envs, t).store
        greedy = proposal_of(by[key].get("first_tool_calls") or [])
        msgs = [{"role": "system", "content": fdb_tools.SYSTEM_PROMPT},
                {"role": "user", "content": store.first_turn(t["rec"], s)}] + store.prefix(t["rec"], s)
        resp = client.chat.completions.create(model=llm_cfg["llm"]["served_name"], messages=msgs,
                                              tools=fdb_tools.openai_tools(), tool_choice="auto", temperature=1.0,
                                              top_p=1.0, n=n, max_tokens=min(512, g.get("max_tokens", 1024)),
                                              seed=cfg["seed"])
        cands = [greedy] if greedy else []
        seen = {cand_key(greedy)} if greedy else set()
        for ch in resp.choices:
            tcs = ch.message.tool_calls or []
            if not tcs and llm_cfg.get("lenient_tool_parse"):
                text = wrap_bare_json(ch.message.content or "") or (ch.message.content or "")
                tcs, _ = lenient_tool_calls(text, 0, 0)
            for tc in tcs[:1]:
                try:
                    raw = json.loads(tc.function.arguments or "{}")
                    args = coerce_args(tc.function.name, raw) if tc.function.name in fdb_tools.TOOL_NAMES else raw
                except Exception:
                    continue
                c = {"function": tc.function.name, "args": args}
                if cand_key(c) not in seen and len(cands) < k:
                    seen.add(cand_key(c))
                    cands.append(c)
        row = {"task_id": tid, "cond_tag": t["cond_tag"], "state": s, "item_id": t["rec"]["item_id"],
               "greedy": greedy, "candidates": cands, "n_samples": n, "timestamp": now()}
        with _lock, open(out, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row
    out.parent.mkdir(parents=True, exist_ok=True)
    n_err = 0
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for i, fut in enumerate(cf.as_completed([ex.submit(one, j) for j in jobs])):
            try:
                r = fut.result()
                if i < 2 or (i + 1) % 2000 == 0:
                    print(f"  [cand {i + 1}/{len(jobs)}] {r['task_id']} {r['state']}: {len(r['candidates'])} candidates",
                          flush=True)
            except Exception:
                n_err += 1
                if n_err <= 5:
                    print("ERROR candidates\n" + traceback.format_exc(), flush=True)
    print(f"[candidates] done, errors {n_err}", flush=True)


def fdb_decide(cfg, tasks, cand_rows: list):
    """Train C/K decisions by rule, written in the voice agent's cache formats (hbf.envs.confirm)."""
    from hbf.envs.confirm import NONE_OF_THEM, ORDINALS, choose_path, choose_question, cache_path, readback
    tmap = {t["task_id"]: t for t in tasks}
    model = cfg["model"]
    have_c = {(r["cond_tag"], r["state"], r["item_id"]) for r in read_jsonl(cache_path(model))}
    have_k = {(r["cond_tag"], r["state"], r["item_id"]) for r in read_jsonl(choose_path(model))}
    cp, kp = cache_path(model), choose_path(model)
    cp.parent.mkdir(parents=True, exist_ok=True)
    kp.parent.mkdir(parents=True, exist_ok=True)
    n_c = n_k = yes = picked = 0
    with open(cp, "a") as fc, open(kp, "a") as fk:
        for r in cand_rows:
            t = tmap.get(r["task_id"])
            if t is None:
                continue
            key = (r["cond_tag"], r["state"], r["item_id"])
            exp = t["rec"]["reference"]
            ex_id = (t["rec"].get("meta") or {}).get("example_id")
            if key not in have_c:
                p = r["greedy"]
                ok = first_call_match(exp, p)
                fc.write(json.dumps({"cond_tag": key[0], "state": key[1], "item_id": key[2], "example_id": ex_id,
                                     "proposal": p, "reply": "yes" if ok else "no", "reply_exact": "yes" if ok else "no",
                                     "judged": [], "decided_by": "rule:first_call_match", "readback": readback(p),
                                     "decided_at": now()}, ensure_ascii=False) + "\n")
                have_c.add(key)
                n_c += 1
                yes += ok
            if key not in have_k:
                pick = next((i for i, c in enumerate(r["candidates"]) if first_call_match(exp, c)), None)
                fk.write(json.dumps({"cond_tag": key[0], "state": key[1], "item_id": key[2], "example_id": ex_id,
                                     "candidates": r["candidates"], "n_samples": r["n_samples"], "pick": pick,
                                     "reply": NONE_OF_THEM if pick is None else ORDINALS[pick],
                                     "question": choose_question(r["candidates"]), "judged": [],
                                     "decided_by": "rule:first_call_match", "decided_at": now()},
                                    ensure_ascii=False) + "\n")
                have_k.add(key)
                n_k += 1
                picked += pick is not None
    print(f"[decide] confirm {n_c} new (yes {yes}), choose {n_k} new (a right option {picked}) -> {cp}, {kp}", flush=True)


def cmd_fdb_base(cfg, limit):
    dry = limit is not None
    tasks, envs = EA.build(cfg, limit=limit, beds=["fdb"])
    llm_cfg = oracle_cfg(cfg, "qwen2.5")
    from openai import OpenAI
    srv = start_server(llm_cfg["llm"])
    try:
        client = OpenAI(base_url=srv.base_url, api_key="local", timeout=900)
        out = out_path(cfg, "fdb", "qwen2.5", dry)
        fdb_states(cfg, tasks, envs, "qwen2.5", [FDB_BASE], out, None, False, client, llm_cfg)
        rows = load_rows(out, tasks)
        cp = candidates_path(cfg, dry)
        fdb_candidates(cfg, tasks, envs, rows, client, llm_cfg, cp)
    finally:
        srv.stop()
    fdb_decide(cfg, tasks, read_jsonl(candidates_path(cfg, dry)))
    return 0


def cmd_fdb_ck(cfg, limit):
    dry = limit is not None
    tasks, envs = EA.build(cfg, limit=limit, beds=["fdb"])
    llm_cfg = oracle_cfg(cfg, "qwen2.5")
    out = out_path(cfg, "fdb", "qwen2.5", dry)
    rows = load_rows(out, tasks)
    best = collections.defaultdict(lambda: 99)
    for r in rows:
        if r["correct"]:
            best[r["task_id"]] = min(best[r["task_id"]], r["n_requests"])
    from openai import OpenAI
    srv = start_server(llm_cfg["llm"])
    try:
        client = OpenAI(base_url=srv.base_url, api_key="local", timeout=900)
        # level L of C/K runs only for tasks with no passing state of fewer than L+1 requests (base states included)
        for lv, states in enumerate(FDB_CK_LEVELS, start=1):
            rows = load_rows(out, tasks)
            for r in rows:
                if r["correct"]:
                    best[r["task_id"]] = min(best[r["task_id"]], r["n_requests"])
            only = {t["task_id"] for t in tasks if best[t["task_id"]] > lv}
            fdb_states(cfg, tasks, envs, "qwen2.5", [states], out, only, False, client, llm_cfg)
    finally:
        srv.stop()
    return 0


# ----------------------------------------------------------------------------- FDB round 3 (photos v2 + prices)
def no_image(state: str) -> bool:
    return "I" not in T.canon(state)


def cmd_fdb_v3_seed(cfg, limit):
    """Round 3 (2026-11-08): reuse every image-free result of `cfg['oracle_seed']` (states, choose candidates, train C/K
    decisions of the bases none / A). Only states with a picture change with the new photos; they are run by fdb-v3."""
    import shutil
    dry = limit is not None
    seed = dict(cfg, name=cfg["oracle_seed"])
    for llm in ("qwen2.5", "qwen3"):
        src, dst = out_path(seed, "fdb", llm, False), out_path(cfg, "fdb", llm, dry)
        if dst.exists():
            print(f"[seed] {dst} exists, kept", flush=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        rows = [r for r in read_jsonl(src) if no_image(r["state"])]
        with open(dst, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[seed] {llm}: {len(rows)} image-free state rows -> {dst}", flush=True)
    src, dst = candidates_path(seed, False), candidates_path(cfg, dry)
    if not dst.exists():
        rows = [r for r in read_jsonl(src) if no_image(r["state"])]
        with open(dst, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[seed] {len(rows)} choose-candidate sets (bases none / A) -> {dst}", flush=True)
    old = Path(EA._resolve(cfg["agent_cache_seed"]))
    new = Path(T.CACHE)
    if new.resolve() == old.resolve():
        raise SystemExit("set AGENT_CACHE to the round-3 cache (not the seed cache)")
    new.mkdir(parents=True, exist_ok=True)
    if not (new / "asr").exists():
        shutil.copytree(old / "asr", new / "asr")
    if not (new / "vad_spans.jsonl").exists():
        shutil.copyfile(old / "vad_spans.jsonl", new / "vad_spans.jsonl")
    for sub in ("confirm", "choose"):
        (new / sub).mkdir(parents=True, exist_ok=True)
        for fp in sorted((old / sub).glob("*.jsonl")):
            if (new / sub / fp.name).exists():
                continue
            rows = [r for r in read_jsonl(fp) if no_image(r["state"])]
            with open(new / sub / fp.name, "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[seed] {sub}/{fp.name}: {len(rows)} image-free decisions -> {new / sub}", flush=True)
    return 0


def cmd_fdb_v3(cfg, limit):
    """Round-3 FDB oracle with the new photos and per-request prices: the states in price order; a state runs only for
    the tasks with no passing state of a lower price (exact for the cheapest state). Before the first C/K state on a
    picture base (IC, IK, AIC, AIK), the choose candidates and train C/K decisions of the bases I / AI are made."""
    dry = limit is not None
    prices = cfg["beds"]["fdb"]["prices"]
    tasks, envs = EA.build(cfg, limit=limit, beds=["fdb"])
    llm_cfg = oracle_cfg(cfg, "qwen2.5")
    out = out_path(cfg, "fdb", "qwen2.5", dry)
    order = sorted(FDB_BASE + [s for L in FDB_CK_LEVELS for s in L], key=lambda s: state_key(s, prices))
    print(f"[fdb-v3] state order by price: {[(s, round(price(s, prices), 2)) for s in order]}", flush=True)
    from openai import OpenAI
    srv = start_server(llm_cfg["llm"])
    try:
        client = OpenAI(base_url=srv.base_url, api_key="local", timeout=900)
        decided = set()
        for s in order:
            # C/K options of the base states run so far: before the first C/K state (bases none / A; seeded in the full
            # run, made here in dry runs) and again before the first C/K state on a picture base (bases I / AI)
            grp = None if not ("C" in s or "K" in s) else ("picture" if not no_image(s) else "plain")
            if grp and grp not in decided:
                cp = candidates_path(cfg, dry)
                fdb_candidates(cfg, tasks, envs, load_rows(out, tasks), client, llm_cfg, cp)
                fdb_decide(cfg, tasks, read_jsonl(cp))
                for e in envs.values():  # the ToolStores may have cached the C/K decisions before these bases existed
                    e.store._confirm = e.store._choose = None
                decided.add(grp)
            best = collections.defaultdict(lambda: 99.0)
            for r in load_rows(out, tasks):
                if r["correct"]:
                    best[r["task_id"]] = min(best[r["task_id"]], price(r["state"], prices))
            only = {t["task_id"] for t in tasks if best[t["task_id"]] > price(s, prices)}
            fdb_states(cfg, tasks, envs, "qwen2.5", [[s]], out, only, False, client, llm_cfg)
    finally:
        srv.stop()
    return 0


# ----------------------------------------------------------------------------- round 4 FDB oracle (inside FDBEnv)
R4_STATES = ["none", "A", "C", "AC", "K", "AK", "I", "AI", "IC", "AIC", "IK", "AIK"]


def r4_row(t, state, ep, llm, stage, sample, temperature) -> dict:
    pre = len(T.canon(state).replace("none", ""))
    texts = [x["text"] for x in ep.turns[pre:]]
    ok = bool(ep.correct and not ep.error and ep.n_requests == pre)  # no request beyond the forced state
    return {"task_id": t["task_id"], "item_id": t["rec"]["item_id"], "cond_tag": t["cond_tag"],
            "audio_path": t["rec"]["audio_path"], "severity": t["rec"]["severity"], "state": state,
            "n_requests": pre, "correct": ok, "extra_requests": ep.n_requests - pre, "error": ep.error,
            "env_turns": texts, "actual_tool_calls": [{"function": c["function"], "args": c["args"]}
                                                      for c in ep.actual_calls],
            "stage": stage, "sample": sample, "temperature": temperature, "llm": llm, "timestamp": now()}


def cmd_fdb_r4(cfg, limit, teachers=("qwen2.5", "qwen3")):
    """Round-4 FDB oracle , run INSIDE FDBEnv (hbf.grpo.rollout.run_episode with
    the state's requests forced), so the new K ("did you say...?", choose_asr) and the 20-tool FDB-Access scenarios
    are what the oracle sees. Stages, per teacher model (Qwen2.5-Omni = the policy's base model, then Qwen3-Omni on
    what is still unsolved):
      greedy   T 0, the states in price order; a state runs only for tasks with no passing state of a lower price;
      robust   (Qwen2.5 only) for each task whose cheapest greedy pass is not "none": 3 samples at T 0.7 of every
               cheaper servable state; a passing sample replaces the target (removes one-run luck, §3d);
      search   (Qwen2.5 only) tasks with no pass: 4 samples at T 0.7 per state in price order, kept only if
               fdb_supports (spoken-form matching) licenses the state (item 4).
    A run passes only if it is correct and made no request beyond the forced ones. Rows -> rl_oracle/<name>/fdb/<llm>/
    states.jsonl (fields env_turns, stage, sample)."""
    global SPOKEN_MATCH
    SPOKEN_MATCH = True
    from openai import AsyncOpenAI

    from hbf.grpo.rollout import run_episode
    dry = limit is not None
    prices = cfg["beds"]["fdb"]["prices"]
    tasks, envs = EA.build(cfg, limit=limit, beds=["fdb"])
    acts = cfg["beds"]["fdb"].get("actions", "AICK")
    order = sorted([x for x in R4_STATES if set(x.replace("none", "")) <= set(acts)], key=lambda x: state_key(x, prices))
    print(f"[fdb-r4] {len(tasks)} tasks; states by price: {[(x, round(price(x, prices), 2)) for x in order]}", flush=True)
    rk = cfg.get("oracle_r4", {})
    n_robust, n_search, t_samp = rk.get("robust_samples", 3), rk.get("search_samples", 4), rk.get("temperature", 0.7)

    def servable(t, x):
        return EA.env_of(envs, t).state_servable(t, x)

    async def run_jobs(base_url, model, jobs, out, llm, stage, temperature, conc=96):
        client = AsyncOpenAI(base_url=base_url, api_key="local", timeout=900)
        sem = asyncio.Semaphore(conc)
        gen = {"temperature": temperature, "top_p": 1.0, "max_tokens": 512}
        out.parent.mkdir(parents=True, exist_ok=True)
        n, t0 = 0, time.time()

        async def one(t, x, k):
            nonlocal n
            env = EA.env_of(envs, t)
            seed = cfg["seed"] if k is None else int(hashlib.sha256(f"{t['task_id']}|{x}|{k}".encode()).hexdigest()[:8], 16)
            ep = await run_episode(client, model, env, t, gen, seed, sem, 0.0, prefix_state=x if x != "none" else None)
            row = r4_row(t, x, ep, llm, stage, k, temperature)
            with _lock, open(out, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if n <= 2 or n % 2000 == 0:
                print(f"  [{stage} {n}/{len(jobs)} {time.time() - t0:.0f}s] {t['task_id']} {x} s={k} ok={row['correct']}",
                      flush=True)
            return row
        res = await asyncio.gather(*[one(t, x, k) for t, x, k in jobs])
        await client.close()
        return res

    for llm in teachers:
        out = out_path(cfg, "fdb", llm, dry)
        if llm == "qwen2.5":
            llm_block = cfg["llm"]
        else:
            llm_block = dict(oracle_cfg(cfg, "qwen3")["llm"])
        srv = start_server(llm_block)
        try:
            model = llm_block["served_name"]
            # greedy, price order
            for x in order:
                rows = load_rows(out, tasks)
                best = collections.defaultdict(lambda: 99.0)
                for r in rows:
                    if r["correct"]:
                        best[r["task_id"]] = min(best[r["task_id"]], price(r["state"], prices))
                if llm == "qwen3":  # the teacher only for tasks Qwen2.5 never passed
                    q25 = {r["task_id"] for r in load_rows(out_path(cfg, "fdb", "qwen2.5", dry), tasks) if r["correct"]}
                else:
                    q25 = set()
                have = {(r["task_id"], r["state"]) for r in rows if r.get("sample") is None}
                jobs = [(t, x, None) for t in tasks if t["task_id"] not in q25 and best[t["task_id"]] > price(x, prices)
                        and (t["task_id"], x) not in have and servable(t, x)]
                print(f"[fdb-r4 {llm}] greedy {x}: {len(jobs)} runs", flush=True)
                if jobs:
                    asyncio.run(run_jobs(srv.base_url, model, jobs, out, llm, "greedy", 0.0))
            if llm != "qwen2.5":
                continue
            # robust: cheaper states sampled for tasks whose cheapest greedy pass needs requests
            rows = load_rows(out, tasks)
            done_s = {(r["task_id"], r["state"], r.get("sample")) for r in rows}
            by = collections.defaultdict(list)
            for r in rows:
                by[r["task_id"]].append(r)
            jobs = []
            for t in tasks:
                b = cheapest(by.get(t["task_id"], []), prices)
                if b is None or b["state"] == "none":
                    continue
                for x in order:
                    if price(x, prices) >= price(b["state"], prices) or not servable(t, x):
                        continue
                    jobs += [(t, x, k) for k in range(n_robust) if (t["task_id"], x, k) not in done_s]
            print(f"[fdb-r4 {llm}] robust: {len(jobs)} sampled runs of cheaper states", flush=True)
            if jobs:
                asyncio.run(run_jobs(srv.base_url, model, jobs, out, llm, "robust", t_samp))
            # search: unsolved tasks, sampled, licensed by fdb_supports
            for x in order:
                rows = load_rows(out, tasks)
                ok_t = {r["task_id"] for r in rows if r["correct"]}  # search runs only licensed states (below)
                done_s = {(r["task_id"], r["state"], r.get("sample")) for r in rows}
                jobs = [(t, x, k) for t in tasks if t["task_id"] not in ok_t and servable(t, x)
                        and (x == "none" or fdb_supports(EA.env_of(envs, t), t["rec"], x))
                        for k in range(n_search) if (t["task_id"], x, k) not in done_s]
                print(f"[fdb-r4 {llm}] search {x}: {len(jobs)} sampled runs", flush=True)
                if jobs:
                    asyncio.run(run_jobs(srv.base_url, model, jobs, out, llm, "search", t_samp))
        finally:
            srv.stop()
    return 0


def cmd_test_ck(cfg, limit):
    """Round-3 FDB TEST with photos v2 (configs/rl/agentic_test_photo_v2*.yaml, cond_tags <v3 tag>_ph2), run WITHOUT
    AGENT_CACHE: (1) the judge-decided confirm / choose decisions of the image-free bases (none, A) of the v3 test cond_tags
    are copied under the _ph2 tags; (2) the base model's I / AI states on the new photos, their choose candidates, and
    rule-decided C/K decisions (first_call_match, as on train) for the _ph2 tags. Only new keys are written."""
    import os
    import hbf.envs.confirm as C
    if os.environ.get("AGENT_CACHE") and limit is None:
        raise SystemExit("test-ck writes the test beds' real cache: run it without AGENT_CACHE")
    dry = limit is not None
    model = cfg["model"]
    tags = {c["cond_tag"]: c["cond_tag"][:-len("_ph2")] for c in cfg["beds"]["fdb"]["conditions"]}
    for path in (C.cache_path(model), C.choose_path(model)):
        have = {(r["cond_tag"], r["state"], r["item_id"]) for r in read_jsonl(path)}
        rows = [r for r in read_jsonl(path) if r["cond_tag"] in tags.values() and no_image(r["state"])]
        inv = {v: k for k, v in tags.items()}
        n = 0
        with open(path, "a") as f:
            for r in rows:
                nr = dict(r, cond_tag=inv[r["cond_tag"]], copied_from=r["cond_tag"])
                if (nr["cond_tag"], nr["state"], nr["item_id"]) in have:
                    continue
                f.write(json.dumps(nr, ensure_ascii=False) + "\n")
                n += 1
        print(f"[test-ck] {path.name}: {n} image-free decisions copied under the _ph2 tags", flush=True)
    tasks, envs = EA.build(cfg, limit=limit, beds=["fdb"])
    llm_cfg = oracle_cfg(cfg, "qwen2.5")
    out = out_path(cfg, "fdb", "qwen2.5", dry)
    from openai import OpenAI
    srv = start_server(llm_cfg["llm"])
    try:
        client = OpenAI(base_url=srv.base_url, api_key="local", timeout=900)
        fdb_states(cfg, tasks, envs, "qwen2.5", [["I", "AI"]], out, None, False, client, llm_cfg)
        cp = candidates_path(cfg, dry)
        fdb_candidates(cfg, tasks, envs, [r for r in load_rows(out, tasks) if not no_image(r["state"])], client,
                       llm_cfg, cp)
    finally:
        srv.stop()
    fdb_decide(cfg, tasks, read_jsonl(candidates_path(cfg, dry)))
    return 0


def cmd_sft_corrected(cfg, limit):
    """Round-3 variant 2: the SFT set of `cfg['sft_base_set']` with a CORRECTED line (the reference text) written before
    the first tool call of every FDB trajectory; each trajectory is replayed in this config's env (CORRECTED prompt) and
    kept only if the train reward still passes it. -> $DATA_DIR/rl_sft/<cfg name>.jsonl"""
    dry = limit is not None
    base = DATA_DIR / ("dryrun/rl" if dry else "") / "rl_sft" / f"{cfg['sft_base_set']}.jsonl"
    tasks, envs = EA.build(cfg, limit=limit, beds=["fdb"])
    tmap = {t["task_id"]: t for t in tasks}
    out, n_fail = [], 0
    for r in read_jsonl(base):
        t = tmap.get(r["task_id"])
        if t is None or r["bed"] != "fdb":
            continue
        rec = t["rec"]
        ref = (rec.get("meta") or {}).get("gen_text") or rec["text"]
        turns = list(r["target_turns"])
        turns[0] = f"CORRECTED: {' '.join(ref.split())}\n" + turns[0]
        env = EA.env_of(envs, t)
        ep = replay(env, t, r["state"], turns)
        if not (ep.done and env.correct(ep, t)) or ep.corrected_wer is None or ep.corrected_wer > 0.0:
            n_fail += 1
            continue
        out.append(dict(r, target_turns=turns))
    p = DATA_DIR / ("dryrun/rl" if dry else "") / "rl_sft" / f"{cfg['name']}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} SFT trajectories with a CORRECTED line ({n_fail} failed the replay) -> {p}")
    return 0


def cmd_sft_norequest(cfg, limit):
    """Round 5 baseline B2: the SFT set of `cfg['sft_base_set']` with NO request turns.
    Same items and the same target tool-call turns; every trajectory starts from state none (the user's audio only).
    Each one is replayed in this config's env (FDB bed with actions "": no request menu in the prompt) and kept when
    it replays to its end; `reward_pass` records whether the current train reward passes it (the base set was built
    under the reward of its round). -> $DATA_DIR/rl_sft/<cfg name>.jsonl (+ .counts.json)"""
    dry = limit is not None
    base = DATA_DIR / ("dryrun/rl" if dry else "") / "rl_sft" / f"{cfg['sft_base_set']}.jsonl"
    tasks, envs = EA.build(cfg, limit=limit, beds=["fdb"])
    tmap = {t["task_id"]: t for t in tasks}
    out, counts = [], collections.Counter()
    for r in read_jsonl(base):
        t = tmap.get(r["task_id"])
        if t is None or r["bed"] != "fdb":
            counts["not_in_config"] += 1
            continue
        env = EA.env_of(envs, t)
        assert not env.actions, "sft-norequest needs an FDB bed with actions \"\""
        ep = replay(env, t, "none", list(r["target_turns"]))
        if not ep.done or ep.n_requests:
            counts["replay_fail"] += 1
            continue
        ok = bool(env.correct(ep, t))
        counts["kept"] += 1
        counts["reward_pass"] += ok
        counts[f"from_state_{r['state']}"] += 1
        out.append(dict(r, state="none", base_state=r["state"], reward_pass=ok))
    p = DATA_DIR / ("dryrun/rl" if dry else "") / "rl_sft" / f"{cfg['name']}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(dict(counts), open(p.with_suffix(".counts.json"), "w"), indent=1)
    print(json.dumps(dict(counts)))
    print(f"{len(out)} no-request SFT trajectories -> {p}")
    return 0


# ----------------------------------------------------------------------------- Ego4D
def ego4d_messages(env, rec: dict, state: str, system: str) -> list:
    """The Ego4D test bed's rendering (hbf.envs.ego4d_run.Ego4DStore.messages) with this env's frames / readings."""
    from hbf.envs.ego4d_run import CAMERA_NOTE, choose_question, choose_reply
    s = T.canon(state)
    content = []
    if "I" in s:
        content += [T.image_part(env.frames[rec["item_id"]]), {"type": "text", "text": CAMERA_NOTE}]
    speech = env.store.user_content(rec)
    content += speech if isinstance(speech, list) else [{"type": "text", "text": speech}]
    if "A" in s:
        content.append({"type": "text", "text": T.ASR_ATTACH.format(transcript=env.store.asr_text(rec))})
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    if "K" in s:
        r = env.reading(env_cond(env, rec), rec["item_id"])
        msgs += [{"role": "assistant", "content": choose_question(r["candidates"])},
                 {"role": "user", "content": choose_reply(r["pick"])}]
    return msgs


def env_cond(env, rec):
    return env.store.cfg["cond_tag"]


def ego4d_servable(env, rec, state: str) -> bool:
    s = T.canon(state)
    if "I" in s and rec["item_id"] not in env.frames:
        return False
    if "A" in s and (env.store.asr is None or env.store.asr.get(rec["audio_path"]) is None):
        return False
    if "K" in s and env.reading(env_cond(env, rec), rec["item_id"]) is None:
        return False
    return True


async def ego4d_readings(cfg, tasks, envs, base_url, served, out: Path, concurrency=64):
    from openai import AsyncOpenAI

    from hbf.envs.env import to_openai
    from hbf.envs.precompute import REPEAT_PROMPT, SYSTEM, decide
    have = {(r["cond_tag"], r["item_id"], r.get("audio_path")) for r in read_jsonl(out)}
    todo = [t for t in tasks if (t["cond_tag"], t["rec"]["item_id"], t["rec"]["audio_path"]) not in have]
    print(f"[readings] {len(todo)} to do -> {out}", flush=True)
    client = AsyncOpenAI(base_url=base_url, api_key="local", timeout=900)
    sem = asyncio.Semaphore(concurrency)
    out.parent.mkdir(parents=True, exist_ok=True)
    f = open(out, "a")
    n = 0

    async def one(t):
        nonlocal n
        env, rec = EA.env_of(envs, t), t["rec"]
        msgs = to_openai([{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": env.user_speech(rec) + [{"type": "text", "text": REPEAT_PROMPT}]}])
        async with sem:
            g = await client.chat.completions.create(model=served, messages=msgs, temperature=0.0, max_tokens=96,
                                                     seed=cfg["seed"])
            s = await client.chat.completions.create(model=served, messages=msgs, temperature=1.0, top_p=1.0,
                                                     max_tokens=96, n=6, seed=cfg["seed"])
        d = decide(rec["text"], g.choices[0].message.content or "", [c.message.content or "" for c in s.choices])
        f.write(json.dumps({"cond_tag": t["cond_tag"], "item_id": rec["item_id"], "audio_path": rec["audio_path"], **d,
                            "samples": [c.message.content for c in s.choices], "command": rec["text"],
                            "model": cfg["llm"]["hf_id"], "prompt": REPEAT_PROMPT, "seed": cfg["seed"],
                            "timestamp": now()}, ensure_ascii=False) + "\n")
        n += 1
        if n <= 3 or n % 2000 == 0:
            print(f"  [readings {n}/{len(todo)}] {t['task_id']}: {d['greedy'][:60]!r} pick={d['pick']}", flush=True)
    res = await asyncio.gather(*[one(t) for t in todo], return_exceptions=True)
    f.close()
    await client.close()
    errs = [x for x in res if isinstance(x, Exception)]
    print(f"[readings] done, errors {len(errs)}" + (f"; first: {errs[0]!r}" if errs else ""), flush=True)


def ego4d_states(cfg, tasks, envs, llm_key: str, levels, out: Path, only: set | None, base_url: str, gen_cfg: dict,
                 concurrency=64, skip_passed: bool = True):
    from openai import OpenAI

    from hbf.envs.loop import tokens_of
    from hbf.envs.policy import confidence
    from hbf.envs.ego4d_run import parse_reply
    client = OpenAI(base_url=base_url, api_key="local", timeout=900)
    rows = load_rows(out, tasks)
    done = {(r["task_id"], r["state"]) for r in rows}
    passed = {r["task_id"] for r in rows if r["correct"]} if skip_passed else set()
    g = gen_cfg["generation"]
    extra = {"chat_template_kwargs": g["chat_template_kwargs"]} if g.get("chat_template_kwargs") else None
    out.parent.mkdir(parents=True, exist_ok=True)
    for k, states in enumerate(levels):
        jobs = [(t, s) for t in tasks if t["task_id"] not in passed and (only is None or t["task_id"] in only)
                and t["rec"]["reference"].get("expected_behavior") != "ask"
                for s in states if (t["task_id"], s) not in done and ego4d_servable(EA.env_of(envs, t), t["rec"], s)]
        t0 = time.time()
        print(f"[ego4d {llm_key}] level {k} {states}: {len(jobs)} state runs", flush=True)

        def one(job):
            t, s = job
            env, rec = EA.env_of(envs, t), t["rec"]
            msgs = ego4d_messages(env, rec, s, gen_cfg["system_prompt"])
            resp = client.chat.completions.create(model=gen_cfg["llm"]["served_name"], messages=msgs,
                                                  temperature=g["temperature"], top_p=g["top_p"],
                                                  max_tokens=g["max_tokens"], seed=cfg["seed"], logprobs=True,
                                                  top_logprobs=1, extra_body=extra)
            text = (resp.choices[0].message.content or "").strip()
            ok = ego4d_correct(text, rec["reference"], rec["text"], env.meta.get(rec["item_id"]) or rec.get("meta"))
            row = {"task_id": t["task_id"], "item_id": rec["item_id"], "cond_tag": t["cond_tag"],
                   "audio_path": rec["audio_path"], "severity": rec["severity"], "stratum": (rec.get("meta") or {}).get(
                       "condition"), "state": s, "n_requests": T.n_requests(s), "answer": text,
                   "parsed": parse_reply(text), "correct": ok, "confidence": confidence(tokens_of(resp)),
                   "llm": gen_cfg["llm"]["hf_id"], "timestamp": now()}
            with _lock, open(out, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return row
        n_err = 0
        with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
            for i, fut in enumerate(cf.as_completed([ex.submit(one, j) for j in jobs])):
                try:
                    r = fut.result()
                    if r["correct"]:
                        passed.add(r["task_id"])
                    if i < 3 or (i + 1) % 2000 == 0:
                        print(f"  [{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {r['task_id']} {r['state']} "
                              f"{r['answer'][:80]!r} ok={r['correct']}", flush=True)
                except Exception:
                    n_err += 1
                    if n_err <= 5:
                        print("ERROR\n" + traceback.format_exc(), flush=True)
        print(f"[ego4d {llm_key}] level {k} done in {time.time() - t0:.0f}s, errors {n_err}, passed {len(passed)}",
              flush=True)


def readings_out(cfg, dry) -> Path:
    p = Path(EA._resolve(cfg["beds"]["ego4d"]["readings"]))
    return (DATA_DIR / "dryrun/rl" / p.name) if dry else p


def cmd_ego4d(cfg, limit):
    dry = limit is not None
    if dry:
        cfg["beds"]["ego4d"]["readings"] = str(readings_out(cfg, True))
    tasks, envs = EA.build(cfg, limit=limit, beds=["ego4d"])
    gen_cfg = oracle_cfg(cfg, "ego4d_qwen2.5")
    srv = start_server(gen_cfg["llm"])
    try:
        asyncio.run(ego4d_readings(cfg, tasks, envs, srv.base_url, gen_cfg["llm"]["served_name"], readings_out(cfg, dry)))
        tasks, envs = EA.build(cfg, limit=limit, beds=["ego4d"])  # reload the readings
        ego4d_states(cfg, tasks, envs, "qwen2.5", EGO_LEVELS, out_path(cfg, "ego4d", "qwen2.5", dry), None,
                     srv.base_url, gen_cfg)
    finally:
        srv.stop()
    return 0


def cmd_ego4d_seed(cfg, limit):
    """Round 4 (2026-11-10): copy the round-2 Ego4D oracle states of `cfg['oracle_seed']` (run in levels by request
    count) under this config's name, so ego4d-fill can add the states that are cheaper by price."""
    import shutil
    seed = dict(cfg, name=cfg["oracle_seed"])
    for llm in ("qwen2.5", "qwen3"):
        src, dst = out_path(seed, "ego4d", llm, False), out_path(cfg, "ego4d", llm, limit is not None)
        if dst.exists():
            print(f"[ego4d-seed] {dst} exists, kept", flush=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        print(f"[ego4d-seed] {src} -> {dst}", flush=True)
    return 0


def ego4d_missing(cfg, rows) -> dict:
    """task_id -> the states cheaper (by price) than its cheapest passing state that were never run. The round-2 Ego4D
    oracle ran states in levels by request count, so e.g. AK (0.06) never ran where I (0.15) passed."""
    prices = cfg["beds"]["ego4d"]["prices"]
    allst = [s for L in EGO_LEVELS for s in L]
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["task_id"]][r["state"]] = r["correct"]
    out = {}
    for t, S in by.items():
        ok = [x for x in S if S[x]]
        if not ok:
            continue
        b = min(price(x, prices) for x in ok)
        miss = [x for x in allst if price(x, prices) < b and x not in S]
        if miss:
            out[t] = sorted(miss, key=lambda x: state_key(x, prices))
    return out


def cmd_ego4d_fill(cfg, limit):
    """Round 4: run the missing cheaper states (ego4d_missing) for Qwen2.5 and Qwen3 (each only on its own tasks), in
    price order; a task stops at its first passing state."""
    dry = limit is not None
    tasks, envs = EA.build(cfg, limit=limit, beds=["ego4d"])
    from openai import OpenAI  # noqa: F401
    for llm in ("qwen2.5", "qwen3"):
        out = out_path(cfg, "ego4d", llm, dry)
        miss = ego4d_missing(cfg, load_rows(out, tasks))
        states = sorted({x for v in miss.values() for x in v}, key=lambda x: state_key(x, cfg["beds"]["ego4d"]["prices"]))
        print(f"[ego4d-fill] {llm}: {len(miss)} tasks with cheaper states never run: {states}", flush=True)
        if not miss:
            continue
        if llm == "qwen2.5":
            gen_cfg = oracle_cfg(cfg, "ego4d_qwen2.5")
            srv = start_server(gen_cfg["llm"])
        else:
            fdb_llm = oracle_cfg(cfg, "qwen3")
            gen_cfg = dict(oracle_cfg(cfg, "ego4d_qwen3"), llm=fdb_llm["llm"])
            srv = start_server(fdb_llm["llm"])
        try:
            for s in states:
                cur = ego4d_missing(cfg, load_rows(out, tasks))  # refreshed: a pass at a cheaper state ends the task
                only = {t for t, v in cur.items() if s in v}
                ego4d_states(cfg, tasks, envs, llm, [[s]], out, only, srv.base_url, gen_cfg, skip_passed=False)
        finally:
            srv.stop()
    return 0


def cmd_qwen3(cfg, limit, beds):
    dry = limit is not None
    beds = [b for b in beds if b in cfg["beds"]]  # round 3 configs are FDB only
    if dry and "ego4d" in beds:
        cfg["beds"]["ego4d"]["readings"] = str(readings_out(cfg, True))
    tasks, envs = EA.build(cfg, limit=limit, beds=beds)
    fdb_llm = oracle_cfg(cfg, "qwen3")
    ego_llm = oracle_cfg(cfg, "ego4d_qwen3") if "ego4d" in beds else None
    # one server for both beds: the FDB block (tools template + hermes) also serves plain chat requests
    srv = start_server(fdb_llm["llm"])
    try:
        from openai import OpenAI
        client = OpenAI(base_url=srv.base_url, api_key="local", timeout=900)
        for bed in beds:
            bt = [t for t in tasks if t["bed"] == bed]
            own = load_rows(out_path(cfg, bed, "qwen2.5", dry), bt)
            seen = {r["task_id"] for r in own}
            ok = {r["task_id"] for r in own if r["correct"]}
            only = seen - ok
            print(f"[qwen3] {bed}: {len(only)} of {len(bt)} tasks Qwen2.5 never passed", flush=True)
            if bed == "fdb":
                fdb_states(cfg, bt, envs, "qwen3", FDB_Q3_LEVELS, out_path(cfg, "fdb", "qwen3", dry), only, True,
                           client, fdb_llm, concurrency=32)
            else:
                g = dict(ego_llm, llm=fdb_llm["llm"])
                ego4d_states(cfg, bt, envs, "qwen3", EGO_LEVELS, out_path(cfg, "ego4d", "qwen3", dry), only,
                             srv.base_url, g, concurrency=48)
    finally:
        srv.stop()
    return 0


# ----------------------------------------------------------------------------- SFT set
def price(state: str, prices: dict | None) -> float:
    """Cost of a state: its number of requests, or (round 3) the sum of its requests' prices."""
    s = T.canon(state).replace("none", "")
    return sum(prices[c] for c in s) if prices else T.n_requests(state)


def state_key(state: str, prices: dict | None = None):
    return (price(state, prices), [T.ORDER.index(c) for c in T.canon(state).replace("none", "")])


def cheapest(rows: list, prices: dict | None = None) -> dict | None:
    """Lowest-price passing row; among rows of that state, the greedy run (sample None) first, then the lowest sample."""
    ok = [r for r in rows if r["correct"]]
    return min(ok, key=lambda r: (state_key(r["state"], prices), r.get("sample") is not None, r.get("sample") or 0)) \
        if ok else None


def fdb_turns(row: dict) -> list[str] | None:
    """Assistant turns of a passing FDB state run, in the env's raw-text format (canonical <tool_call> blocks)."""
    if "env_turns" in row:  # round 4 (fdb-r4): the run happened inside FDBEnv; its turns after the forced requests
        return row["env_turns"] or None
    turns = []
    tr = row["trace"]
    for i, s in enumerate(tr):
        calls = s.get("tool_calls") or []
        if calls and i == len(tr) - 1:
            return None  # stopped at the round limit with calls pending: not a clean trajectory
        parts = ([s["text"]] if s.get("text") else []) + [EA.tool_call_text(c["name"], c["arguments"]) for c in calls]
        turns.append("\n".join(parts))
    return turns if turns and turns[-1].strip() else (turns + ["Done."] if turns else None)


WHICH_TEMPLATES = ["QUESTION: Which {o} do you mean?", "QUESTION: Which {o} should I use?",
                   "QUESTION: There are several {os} here. Which one do you mean?"]


def which_question(rec: dict) -> str:
    import re as _re
    o = ((rec.get("meta") or {}).get("object_phrase") or rec["reference"].get("object") or "one").strip()
    o = _re.sub(r"^(a|an|the|some|this|that|these|those|my|your)\s+", "", o, flags=_re.I) or "one"
    os_ = o if o.endswith("s") else o + "s"
    k = int(hashlib.sha256(rec["item_id"].encode()).hexdigest(), 16) % len(WHICH_TEMPLATES)
    return WHICH_TEMPLATES[k].format(o=o, os=os_)


def _said(text: str, v) -> bool:
    """Round 4 (item 1): value v occurs in text (a transcript) in spoken form. Number words
    become digits (text_to_num.alpha2digit: "six four d x v" -> "6 4 d x v", "two hundred and fifty" -> "250",
    "march fourth" -> "march 4th"), then both sides are compared as lowercase alphanumeric strings ("64dxv" in "...").
    Values shorter than 3 characters must match a whole token."""
    import re as _re
    from text_to_num import alpha2digit
    sq = lambda x: _re.sub(r"[^a-z0-9]", "", x.lower())  # noqa: E731
    val = _re.sub(r"\.0+$", "", str(v).strip().lower())
    t = _re.sub(r"\boh\b", "zero", (text or "").lower().replace("-", " "))  # spelled codes; "seven oh one" = 7 0 1
    t = alpha2digit(t, "en")
    if len(sq(val)) < 3:
        return bool(sq(val)) and sq(val) in _re.findall(r"[a-z0-9]+", t)
    return sq(val) in sq(t)


def _said_arg(text: str, fn: str, k: str, v) -> bool:
    """_said, or (closed-vocabulary and numeric args: currencies, doc types, bill types, modes, filters, quantities,
    dates) the spoken patterns the FDB train generator validates scripts with (hbf.trainsets.fdb_train.find), applied to
    the transcript with number words turned into digits."""
    import re as _re
    from text_to_num import alpha2digit
    from hbf.trainsets import fdb_train as FT
    if isinstance(v, str) and _said(text, v):
        return True
    try:
        return bool(FT.find(alpha2digit(_re.sub(r"\boh\b", "zero", (text or "").lower().replace("-", " ")), "en"),
                            fn, k, v))
    except Exception:  # noqa: BLE001  (a value shape find() does not know)
        return False


SPOKEN_MATCH = False   # set from cfg["support_match"] == "spoken" in build_sft (round 4); False = rounds 2-3 behaviour


def fdb_supports(env, rec, state: str) -> bool:
    from hbf.grpo.reward_agentic import _str
    if SPOKEN_MATCH:
        _hit = lambda tr, v: _said(tr, v)  # noqa: E731
    else:
        _hit = lambda tr, v: (f" {_str(v)} " in tr or _str(v).replace(" ", "") in tr.replace(" ", ""))  # noqa: E731
    s = T.canon(state)
    img = env.store.images.get(rec["item_id"])
    pargs = ((img or {}).get("meta") or {}).get("picture_args")
    if SPOKEN_MATCH:
        # round 4: every argument is on the picture (state with I and a picture) or said in the transcript (state
        # with A) in spoken form; tasks with only $RESULT arguments are not supported
        raw = (env.store.asr.get(rec["audio_path"]) or "") if "A" in s else ""
        need = [(c["function"], k, v) for c in rec["reference"] for k, v in c.get("args", {}).items()
                if not str(v).startswith("$")]
        if not need:
            return False
        if pargs is not None:
            shown = set(pargs) if ("I" in s and img.get("image_path")) else set()
        else:
            ir = ((img or {}).get("meta") or {}).get("image_readability") or {}
            full = "I" in s and img and img.get("image_path") and (not ir or ir.get("gold_read") == ir.get("gold_total"))
            shown = {k for _, k, _ in need} if full else set()
        return all(k in shown or (raw and _said_arg(raw, fn, k, v)) for fn, k, v in need)
    if pargs is not None:
        # round 3 photos (fdb_*_photo_v2): the picture shows only document facts (meta.picture_args); the state supports
        # the trajectory when the picture's keys plus the string values found in the transcript cover every argument
        tr = " " + _str(env.store.asr.get(rec["audio_path"]) or "") + " " if "A" in s else ""
        need = [(k, v) for c in rec["reference"] for k, v in c.get("args", {}).items() if not str(v).startswith("$")]
        if not need:
            return False
        shown = set(pargs) if ("I" in s and img.get("image_path")) else set()
        return all(k in shown or (tr and isinstance(v, str) and _hit(tr, v)) for k, v in need)
    if "I" in s:
        ir = ((img or {}).get("meta") or {}).get("image_readability") or {}
        if img and img.get("image_path") and (not ir or ir.get("gold_read") == ir.get("gold_total")):
            return True
    if "A" in s:
        tr = " " + _str(env.store.asr.get(rec["audio_path"]) or "") + " "
        vals = [v for c in rec["reference"] for v in c.get("args", {}).values()
                if isinstance(v, str) and not v.startswith("$")]
        if vals and all(_hit(tr, v) for v in vals):
            return True
    return False


def ego4d_supports(env, rec, state: str) -> bool:
    from hbf.grpo.reward_agentic import _fold_text
    s = T.canon(state)
    if "I" in s and rec["item_id"] in env.frames and rec["reference"].get("expected_behavior") == "resolve":
        return True
    if "A" in s:
        tr = _fold_text(env.store.asr.get(rec["audio_path"]) or "")
        if f" {_fold_text(rec['reference'].get('object') or '').strip()} " in tr:
            return True
    if "K" in s:
        r = env.reading(env_cond(env, rec), rec["item_id"])
        if r and r.get("pick") is not None:
            return True
    return False


def replay(env, task, state: str, turns: list[str]):
    ep = env.forced(task, state)
    for x in turns:
        if ep.done:
            break
        env.step(ep, task, x)
    return ep


def build_sft(cfg, limit):
    global SPOKEN_MATCH
    SPOKEN_MATCH = cfg.get("support_match") == "spoken"
    dry = limit is not None
    if dry and "ego4d" in cfg["beds"]:
        cfg["beds"]["ego4d"]["readings"] = str(readings_out(cfg, True))
    tasks, envs = EA.build(cfg, limit=limit)
    out_rows, counts = [], {}
    for bed in cfg["beds"]:
        bt = [t for t in tasks if t["bed"] == bed]
        by = collections.defaultdict(list)
        for src in ("qwen2.5", "qwen3"):
            for r in load_rows(out_path(cfg, bed, src, dry), bt):
                by[(src, r["task_id"])].append(r)
        tid = {t["task_id"]: t for t in bt}
        levels = FDB_BASE + [s for L in FDB_CK_LEVELS for s in L] if bed == "fdb" else [s for L in EGO_LEVELS for s in L]
        prices = cfg["beds"][bed].get("prices")  # round 3: cheapest = lowest summed price (else fewest requests)
        easier = [c["cond_tag"] for c in cfg["beds"][bed]["conditions"] if c["condition"] == "vc_typical"
                  or c.get("severity") == "mild"]
        for t in bt:
            rec, env = t["rec"], EA.env_of(envs, t)
            st = (rec.get("meta") or {}).get("condition") if bed == "ego4d" else None
            key = f"{bed}/{tier(rec)}"
            c = counts.setdefault(key, {"tasks": 0, "own": 0, "qwen3": 0, "cross": 0, "ask": 0, "none_target": 0,
                                        "cross_unsupported": 0, "replay_fail": 0, "by_state": {}})
            c["tasks"] += 1
            origin, state, turns, pick = None, None, None, None
            if bed == "ego4d" and rec["reference"].get("expected_behavior") == "ask":
                state = "I" if env.state_servable(t, "I") else "none"
                origin, turns = "ask", [which_question(rec)]
            else:
                for src in ("qwen2.5", "qwen3"):
                    pick = cheapest(by.get((src, t["task_id"]), []), prices)
                    if pick:
                        origin, state = ("own" if src == "qwen2.5" else "qwen3"), pick["state"]
                        break
                if pick is None and rec["severity"] == "severe":
                    src_pick = None
                    for ct in easier:
                        other = f"{bed}:{ct}/{rec['item_id']}"
                        src_pick = cheapest(by.get(("qwen2.5", other), []), prices) or \
                            cheapest(by.get(("qwen3", other), []), prices)
                        if src_pick:
                            break
                    if src_pick:
                        sup = [s for s in levels if s != "none" and env.state_servable(t, s)
                               and (fdb_supports if bed == "fdb" else ego4d_supports)(env, rec, s)]
                        if sup:
                            state = min(sup, key=lambda s: state_key(s, prices))
                            pick, origin = src_pick, "cross"
                        else:
                            c["cross_unsupported"] += 1
                if pick is not None:
                    turns = fdb_turns(pick) if bed == "fdb" else [pick["answer"]]
            if turns is None:
                c["none_target"] += 1
                continue
            ep = replay(env, t, state, turns)
            if not (ep.done and env.correct(ep, t)):
                c["replay_fail"] += 1
                continue
            c[origin] += 1
            c["by_state"][state] = c["by_state"].get(state, 0) + 1
            out_rows.append({"task_id": t["task_id"], "bed": bed, "cond_tag": t["cond_tag"], "item_id": rec["item_id"],
                             "severity": rec["severity"], "stratum": st, "state": state, "target_turns": turns,
                             "origin": origin, "target_from": (pick or {}).get("task_id"),
                             "target_state": (pick or {}).get("state")})
    p = DATA_DIR / ("dryrun/rl" if dry else "") / "rl_sft" / f"{cfg['name']}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(counts, open(p.with_suffix(".counts.json"), "w"), indent=1)
    for k, v in sorted(counts.items()):
        print(k, json.dumps(v))
    print(f"{len(out_rows)} SFT trajectories -> {p}")
    return 0


def cmd_counts(cfg, limit):
    """Pass rates per bed x tier x state (Qwen2.5 and Qwen3 rows)."""
    dry = limit is not None
    tasks, _ = EA.build(cfg, limit=limit)
    for bed in cfg["beds"]:
        bt = [t for t in tasks if t["bed"] == bed]
        for src in ("qwen2.5", "qwen3"):
            rows = load_rows(out_path(cfg, bed, src, dry), bt)
            agg = collections.defaultdict(lambda: [0, 0])
            for r in rows:
                a = agg[(r["severity"] or "typical", r["state"])]
                a[0] += r["correct"]
                a[1] += 1
            for (tr, s), (k, n) in sorted(agg.items()):
                print(f"{bed} {src} {tr:9s} {s:5s} {k}/{n} = {100 * k / max(1, n):.1f}%")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fdb-base", "fdb-ck", "ego4d-states", "qwen3", "build-sft", "counts",
                                    "fdb-v3-seed", "fdb-v3", "sft-corrected", "test-ck",
                                    "ego4d-seed", "ego4d-fill", "fdb-r4", "sft-norequest"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--beds", nargs="*", default=["fdb", "ego4d"])
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.limit is not None:  # dry runs keep their C/K decisions out of the train cache
        import hbf.envs.confirm as C
        C.CACHE = DATA_DIR / "dryrun/rl/agent_cache_ck"
    return {"fdb-base": lambda: cmd_fdb_base(cfg, args.limit), "fdb-ck": lambda: cmd_fdb_ck(cfg, args.limit),
            "ego4d-states": lambda: cmd_ego4d(cfg, args.limit), "qwen3": lambda: cmd_qwen3(cfg, args.limit, args.beds),
            "build-sft": lambda: build_sft(cfg, args.limit), "counts": lambda: cmd_counts(cfg, args.limit),
            "fdb-v3-seed": lambda: cmd_fdb_v3_seed(cfg, args.limit), "fdb-v3": lambda: cmd_fdb_v3(cfg, args.limit),
            "sft-corrected": lambda: cmd_sft_corrected(cfg, args.limit), "test-ck": lambda: cmd_test_ck(cfg, args.limit),
            "ego4d-seed": lambda: cmd_ego4d_seed(cfg, args.limit), "ego4d-fill": lambda: cmd_ego4d_fill(cfg, args.limit),
            "fdb-r4": lambda: cmd_fdb_r4(cfg, args.limit),
            "sft-norequest": lambda: cmd_sft_norequest(cfg, args.limit)}[args.cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
