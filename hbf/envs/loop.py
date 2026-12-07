"""voice-agent loop on FDB-v3: run the model in every request *state* of every item, record the
confidence of its first message, and write FDB mirror results that the unchanged evaluators score.

    python -m hbf.envs.loop --config configs/agent/fdb_v3/<model>_<cond>.yaml [...] [--limit 20]
        [--states none A I AI] [--base-url URL]

One GPU job serves all configs given (they must share the `llm` block). Per (config, state, item):
  messages = system prompt + 12 FDB-v3 tools (hbf.envs.fdb_tools, unchanged)
           + user turn (take 1: audio for omni models, the cascade's Whisper transcript, or the text)
           + the state's request exchanges (hbf.envs.request_tools.ToolStore.prefix)
  -> hbf.envs.fdb_offline.Session runs the tool loop against MockAPIRegistry, exactly as in the
     evaluation code's harness. The session talks to the server through `LogprobClient`, which
     inserts the exchanges after the first user turn and asks vLLM for token log-probs.
Output: $DATA_DIR/agent_runs/<model>/<cond_tag>/<state>/<item_id>/result_<provider>.json (FDB-v3 result
format + state, tool outputs, first-message tokens/log-probs, confidence). `--limit N` = dry run under
$DATA_DIR/dryrun/agent_runs/. Existing result files are skipped (append-only).

`episode_online` runs a policy live, one state at a time (what the RL environment will do); for a
greedy model it must reproduce the episode composed offline from the state runs.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from hbf.envs import policy as pol
from hbf.envs.request_tools import ToolStore, canon, cond_tag, counts, n_requests, strip_media
from hbf.common.schema import read_manifest
from hbf.common.io_utils import DATA_DIR, REPO, config_hash, git_commit, load_config, now
from hbf.envs.fdb_offline import Session


def agent_commit() -> str:
    """HEAD plus '+dirty' if the agent's own code/configs differ from it."""
    import subprocess
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        own = ["hbf/envs", "configs/agent"]
        dirty = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", *own]).returncode
        untracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--others", "--exclude-standard", *own],
                                   capture_output=True, text=True).stdout.strip()
        return head + ("+dirty" if dirty or untracked else "")
    except Exception:
        return git_commit()


def runs_root(dry: bool) -> Path:
    return DATA_DIR / ("dryrun/agent_runs" if dry else "agent_runs")


def result_path(cfg: dict, state: str, item_id: str, dry: bool) -> Path:
    return runs_root(dry) / cfg["model"] / cond_tag(cfg) / canon(state) / item_id / f"result_{cfg['provider']}.json"


def tokens_of(resp) -> list:
    lp = getattr(resp.choices[0], "logprobs", None)
    content = getattr(lp, "content", None) or []
    out = []
    for t in content:
        alts = [[a.token, round(a.logprob, 4)] for a in (t.top_logprobs or [])]
        out.append([t.token, None if t.logprob is None else round(t.logprob, 5), alts])
    return out


def wrap_bare_json(text: str) -> str | None:
    """Qwen2.5-Omni sometimes writes a tool call as a bare JSON object, without the <tool_call> /
    <tools> tags that fdb_offline.lenient_tool_calls looks for. If the message starts with such an
    object ({"name": <one of the 12 tools>, "arguments": {...}}), wrap it in <tool_call> tags so the
    evaluation code's lenient parser (unchanged) picks it up. Applied in every state alike."""
    from hbf.envs import fdb_tools
    t = text.strip()
    if not t.startswith("{"):
        return None
    dec = json.JSONDecoder()
    try:
        obj, end = dec.raw_decode(t)
    except ValueError:
        return None
    if not (isinstance(obj, dict) and obj.get("name") in fdb_tools.TOOL_NAMES):
        return None
    return "<tool_call>\n" + t[:end] + "\n</tool_call>" + t[end:]


class LogprobClient:
    """Stand-in for the OpenAI client handed to fdb_offline.Session: inserts the state's request
    exchanges after the first user turn and records token log-probs of every model call."""

    def __init__(self, client, prefix: list[dict], top_logprobs: int = 5, wrap_bare_json: bool = False):
        self.client, self.prefix, self.top = client, prefix, top_logprobs
        self.wrap_bare_json, self.n_wrapped = wrap_bare_json, 0
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, messages, **kw):
        msgs = list(messages[:2]) + self.prefix + list(messages[2:])
        kw.update(logprobs=True, top_logprobs=self.top)
        resp = self.client.chat.completions.create(messages=msgs, **kw)
        self.calls.append(tokens_of(resp))
        if self.wrap_bare_json:
            msg = resp.choices[0].message
            wrapped = wrap_bare_json(msg.content or "") if not msg.tool_calls else None
            if wrapped:
                msg.content = wrapped
                self.n_wrapped += 1
        return resp


def run_state(cfg: dict, store: ToolStore, rec: dict, state: str, client) -> dict:
    """One session of `rec` in `state`; returns the FDB-format result dict (not written)."""
    state = canon(state)
    prefix = store.prefix(rec, state)
    lc = LogprobClient(client, prefix, cfg.get("top_logprobs", 5), bool(cfg.get("wrap_bare_json")))
    sess = Session(lc, cfg)
    first_turn = store.first_turn(rec, state)
    out = sess.run([first_turn])
    first = out["trace"][0] if out["trace"] else {}
    first_tokens = lc.calls[0] if lc.calls else []
    meta = rec.get("meta") or {}
    return {
        "example_id": meta.get("example_id"), "pid": meta.get("speaker_id"), "provider": cfg["provider"],
        "status": "completed", "model": cfg["model"], "item_id": rec["item_id"], "condition": rec["condition"],
        "severity": rec["severity"], "vc_model": rec["vc_model"], "input_manifest": cfg["input_manifest"],
        "cond_tag": cond_tag(cfg),
        "actual_tool_calls": out["actual_tool_calls"], "transcript": out["transcript"], "asr_chunks": [],
        "state": state, "requests": counts(state), "n_requests": n_requests(state),
        "tool_outputs": store.outputs(rec, state), "prefix_messages": strip_media(prefix),
        "first_turn": strip_media([{"role": "user", "content": first_turn}])[0]["content"],
        "n_bare_json_wrapped": lc.n_wrapped,
        "first_message": {"text": first.get("text"), "tool_calls": first.get("tool_calls"),
                          "tokens": first_tokens},
        "confidence": pol.confidence(first_tokens),
        "trace": out["trace"], "n_model_calls": len(lc.calls), "elapsed_s": out["elapsed_s"],
        "config_hash": config_hash({k: v for k, v in cfg.items() if k != "_dry"}), "git_commit": agent_commit(),
        "timestamp": now(),
    }


def write_result(path: Path, res: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    json.dump(res, open(tmp, "w"), indent=1, ensure_ascii=False)
    tmp.rename(path)


def episode_online(cfg, store, rec, client, policy: str, tau: float, measure: str = pol.PRIMARY) -> dict:
    """Run a threshold/never/always policy live, one state at a time."""
    kind, chain = pol.parse(policy)
    state, steps = "none", []
    pos = 0
    while True:
        res = run_state(cfg, store, rec, state, client)
        c = res["confidence"][measure]
        stop = kind == "never" or (kind == "threshold" and c >= tau)
        nxt = None
        while not stop and pos < len(chain):
            cand = canon(state + chain[pos])
            pos += 1
            if store.available(rec, cand):
                nxt = cand
                break
        steps.append({"state": state, "confidence": c, "decision": "stop" if nxt is None else f"request->{nxt}"})
        if nxt is None:
            return {"steps": steps, "final": state, "result": res}
        state = nxt


# ----------------------------------------------------------------------------- choose candidates
CAND_STATES = ["none", "A", "I", "AI", "D", "E", "AD", "AE"]


def candidates_path(model: str) -> Path:
    from hbf.envs.request_tools import CACHE
    return CACHE / "choose" / f"{model}.jsonl"


def cand_key(c: dict) -> str:
    """Candidates that differ only in case/punctuation/None-valued args count as the same option."""
    import re
    def n(v):
        return re.sub(r"[^a-z0-9.]", "", str(v).lower())
    return c["function"] + "|" + "|".join(f"{k}={n(v)}" for k, v in sorted(c["args"].items()) if v is not None)


def gen_candidates(cfg, store, rec, state, client, n: int = 6, k: int = 3) -> dict:
    """Up to k distinct candidate first tool calls for `rec` in `state` (the base of a choose request):
    the stored greedy proposal first, then distinct calls among n samples (temperature 1, fixed seed)."""
    from hbf.envs.confirm import first_proposal
    from hbf.envs import fdb_tools
    from hbf.envs.fdb_offline import coerce_args, lenient_tool_calls
    greedy = first_proposal(json.load(open(result_path(cfg, state, rec["item_id"], cfg.get("_dry", False)))))
    msgs = [{"role": "system", "content": fdb_tools.SYSTEM_PROMPT},
            {"role": "user", "content": store.first_turn(rec, state)}] + store.prefix(rec, state)
    g = cfg.get("generation", {})
    extra = {"chat_template_kwargs": g["chat_template_kwargs"]} if g.get("chat_template_kwargs") else None
    resp = client.chat.completions.create(model=cfg["llm"]["served_name"], messages=msgs, tools=fdb_tools.openai_tools(),
                                          tool_choice="auto", temperature=1.0, top_p=1.0, n=n,
                                          max_tokens=g.get("max_tokens", 1024), seed=cfg["seed"], extra_body=extra)
    cands = [greedy] if greedy else []
    seen = {cand_key(greedy)} if greedy else set()
    for ch in resp.choices:
        tcs = ch.message.tool_calls or []
        if not tcs and cfg.get("lenient_tool_parse"):
            text = wrap_bare_json(ch.message.content or "") or (ch.message.content or "")
            tcs, _ = lenient_tool_calls(text, 0, 0)
        for tc in tcs[:1]:
            try:
                raw = json.loads(tc.function.arguments or "{}")
                args = coerce_args(tc.function.name, raw) if tc.function.name in fdb_tools.TOOL_NAMES else raw
            except Exception:
                continue
            c = {"function": tc.function.name, "args": args}
            key = cand_key(c)
            if key not in seen and len(cands) < k:
                seen.add(key)
                cands.append(c)
    return {"cond_tag": cond_tag(cfg), "state": state, "item_id": rec["item_id"],
            "example_id": (rec.get("meta") or {}).get("example_id"), "candidates": cands, "n_samples": n,
            "timestamp": now()}


def run_candidates(cfgs, stores, client, limit, dry):
    from hbf.common.io_utils import read_jsonl
    path = candidates_path(cfgs[0]["model"])
    done = {(r["cond_tag"], r["state"], r["item_id"]) for r in read_jsonl(path)}
    from hbf.common.io_utils import is_rerendered
    tasks = [(cfg, rec, s) for cfg in cfgs if cfg["condition"] != "text" for rec in load_items(cfg, limit)
             for s in CAND_STATES if (cond_tag(cfg), s, rec["item_id"]) not in done
             and result_path(cfg, s, rec["item_id"], dry).exists()
             and (not cfg.get("reuse_v2") or is_rerendered(rec))]  # v3: unchanged items keep their v2 sets
    print(f"[choose] {len(tasks)} candidate sets to generate -> {path}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_err = 0
    with cf.ThreadPoolExecutor(max_workers=cfgs[0].get("concurrency", 16)) as ex, open(path, "a") as f:
        futs = {ex.submit(gen_candidates, cfg, stores[cfg["name"]], rec, s, client): (cfg, rec, s) for cfg, rec, s in tasks}
        for i, fut in enumerate(cf.as_completed(futs)):
            try:
                f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
            except Exception:
                n_err += 1
                print("ERROR candidates\n" + traceback.format_exc(), flush=True)
    print(f"[choose] done, errors {n_err}", flush=True)


# ----------------------------------------------------------------------------- main
def load_items(cfg: dict, limit: int | None) -> list[dict]:
    recs = [r for r in read_manifest(REPO / cfg["input_manifest"])
            if r["condition"] == cfg["condition"] and r["source"] == cfg.get("source", "fdb_v3")
            and r["severity"] == cfg.get("severity") and r["vc_model"] == cfg.get("vc_model")]
    recs.sort(key=lambda r: r["item_id"])
    if limit and cfg.get("reuse_v2"):  # v3 dry runs: the first `limit` re-rendered items
        from hbf.common.io_utils import is_rerendered
        recs = [r for r in recs if is_rerendered(r)]
    return recs[:limit] if limit else recs


_V2_STATES = {}


def v2_states(config: str) -> set:
    if config not in _V2_STATES:
        _V2_STATES[config] = {canon(s) for s in load_config(REPO / config)["states"]}
    return _V2_STATES[config]


def v3_allowed(cfg: dict, rec: dict, state: str) -> bool:
    """v3 configs re-run a session only if its inputs changed: the item's take 1 was
    re-rendered (every state), or v2 ran this state and `v3 copy` did not copy it (a repeat take or a reply
    clip it plays was re-rendered). States v2 did not run for an unchanged item are not run in v3 either."""
    if not cfg.get("reuse_v2"):
        return True
    from hbf.common.io_utils import is_rerendered
    if is_rerendered(rec):
        return True
    if canon(state) not in v2_states(cfg["reuse_v2"]["config"]):
        return True  # a state v2 never ran (e.g. the typical-ASR control T / U): every item runs
    v2 = dict(cfg, cond_tag=cfg["reuse_v2"]["cond_tag"])
    return result_path(v2, state, rec["item_id"], False).exists()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--states", nargs="*", default=None, help="subset of each config's states")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--shard", default=None, help="i/n: run only the sessions whose (item, state) hash falls in shard i")
    ap.add_argument("--candidates", action="store_true",
                    help="also generate choose-tool candidate sets for the base states (after the state runs)")
    ap.add_argument("--online-check", type=int, default=0,
                    help="also run N items live with threshold:IA at the median none-state confidence "
                         "and compare with the composed episode (dry runs)")
    args = ap.parse_args(argv)
    dry = args.limit is not None

    cfgs = [load_config(c) for c in args.config]
    for c in cfgs:
        c["_dry"] = dry  # not part of config_hash: removed before hashing in run_state
    if len({json.dumps(c["llm"], sort_keys=True) for c in cfgs}) != 1:
        raise SystemExit("configs passed together must share the llm block")
    tasks, stores, skipped = [], {}, {}
    for cfg in cfgs:
        store = stores[cfg["name"]] = ToolStore(cfg)
        states = [canon(s) for s in cfg["states"] if args.states is None or canon(s) in map(canon, args.states)]
        for rec in load_items(cfg, args.limit):
            for s in states:
                if not store.available(rec, s):
                    skipped[(cfg["name"], s)] = skipped.get((cfg["name"], s), 0) + 1
                    continue
                if not result_path(cfg, s, rec["item_id"], dry).exists() and v3_allowed(cfg, rec, s):
                    tasks.append((cfg, rec, s))
    if args.shard:
        import hashlib
        i, n = map(int, args.shard.split("/"))
        tasks = [t for t in tasks
                 if int(hashlib.sha256(f"{t[0]['name']}|{t[1]['item_id']}|{t[2]}".encode()).hexdigest(), 16) % n == i]
    for (n, s), k in sorted(skipped.items()):
        print(f"skip {n} state {s}: {k} items cannot be served (e.g. no take)", flush=True)
    print(f"{len(tasks)} sessions to run over {len(cfgs)} configs (dry={dry})", flush=True)
    if not tasks and not args.online_check and not args.candidates:
        return 0

    from openai import OpenAI
    server = None
    if args.base_url:
        base_url = args.base_url
    else:
        from hbf.common.vllm_server import VLLMServer
        llm = cfgs[0]["llm"]
        server = VLLMServer(llm["hf_id"], llm.get("vllm_args", []), served_name=llm["served_name"]).start()
        base_url = server.base_url
    from hbf.common.api_client import make_client
    client = make_client(base_url, timeout=900)  # LLM_API_KEY etc.: hosted API (hbf/common/api_client.py)
    n_ok = n_err = 0
    t0 = time.time()
    try:
        def one(t):
            cfg, rec, s = t
            res = run_state(cfg, stores[cfg["name"]], rec, s, client)
            write_result(result_path(cfg, s, rec["item_id"], dry), res)
            return res
        with cf.ThreadPoolExecutor(max_workers=cfgs[0].get("concurrency", 16)) as ex:
            futs = {ex.submit(one, t): t for t in tasks}
            for fut in cf.as_completed(futs):
                cfg, rec, s = futs[fut]
                try:
                    res = fut.result()
                    n_ok += 1
                    if n_ok % 25 == 0 or dry:
                        print(f"[{n_ok + n_err}/{len(tasks)}] {cond_tag(cfg)} {s} {rec['item_id']} "
                              f"calls={[c['function'] for c in res['actual_tool_calls']]} "
                              f"conf={res['confidence']['mean_lp']:.3f} ({time.time() - t0:.0f}s)", flush=True)
                except Exception:
                    n_err += 1
                    print(f"ERROR {cond_tag(cfg)} {s} {rec['item_id']}:\n{traceback.format_exc()}", flush=True)
        if args.candidates:
            run_candidates(cfgs, stores, client, args.limit, dry)
        if args.online_check:
            online_check(cfgs, stores, client, args.online_check, dry)
    finally:
        if server:
            server.stop()
    print(f"done ok={n_ok} err={n_err} in {time.time() - t0:.0f}s", flush=True)
    return 1 if n_err else 0


def online_check(cfgs, stores, client, n, dry):
    """Live threshold episodes vs the episode composed from the stored state runs."""
    for cfg in cfgs:
        if cfg["condition"] == "text":
            continue
        store = stores[cfg["name"]]
        recs = load_items(cfg, n)
        confs = []
        for rec in recs:
            p = result_path(cfg, "none", rec["item_id"], dry)
            if p.exists():
                confs.append(json.load(open(p))["confidence"][pol.PRIMARY])
        if not confs:
            continue
        tau = sorted(confs)[len(confs) // 2]
        agree = 0
        for rec in recs:
            live = episode_online(cfg, store, rec, client, "threshold:IA", tau)
            row = {}
            for s in cfg["states"]:
                p = result_path(cfg, s, rec["item_id"], dry)
                if p.exists():
                    r = json.load(open(p))
                    row[canon(s)] = {"conf": r["confidence"], "pass": {}}
            comp = pol.episode(row, "threshold:IA", tau)
            same_path = [s["state"] for s in live["steps"]] == comp["path"]
            sp = result_path(cfg, live["final"], rec["item_id"], dry)
            if not sp.exists():
                print(f"[online] {cond_tag(cfg)} {rec['item_id']}: no stored run of {live['final']}", flush=True)
                continue
            stored = json.load(open(sp))
            strip = lambda calls: [(c["function"], c["args"]) for c in calls]  # noqa: E731 (timestamps differ)
            same_calls = strip(stored["actual_tool_calls"]) == strip(live["result"]["actual_tool_calls"])
            agree += same_path and same_calls
            print(f"[online] {cond_tag(cfg)} {rec['item_id']} live={[s['state'] for s in live['steps']]} "
                  f"composed={comp['path']} same_calls={same_calls}", flush=True)
        print(f"[online] {cond_tag(cfg)}: {agree}/{len(recs)} live episodes identical to composed ones", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
