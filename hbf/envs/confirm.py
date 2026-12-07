"""Confirmation tool (`C`): the agent reads back its interpretation, the simulated
user answers with a fixed, hypothesis-independent reply ("Yes." / "No.") decided from the ground truth.

    python -m hbf.envs.confirm decide --model <m> [--dry]     # GPU job: judge server + decisions
    python -m hbf.envs.confirm show --model <m> [--dry]

FDB-v3, per (model, condition, base state S without C, item):
  * proposal  = the agent's first proposed tool call in state S (first assistant message of the stored
                state run; arguments coerced as the harness logs them). No tool call -> no proposal.
  * read-back = a fixed template over the proposal: 'Just to confirm: you want me to <function in words>
                with <arg>: <value>, ... Is that right?' (no proposal: 'Just to confirm: you do not need
                me to do anything right now. Is that right?').
  * reply     = "Yes." iff the read-back arguments (None-valued ones are not read back) match one of the item's expected calls under FDB-v3's own
                `evaluate_pass_rate.llm_judge_argument` (the scoring judge, gpt-oss-120b served as gpt-4o
                behind hbf.common.judge_proxy; the same function name is required first). Otherwise "No.".
                `reply_exact` (FDB's exact_match_args) is kept as an ablation.
State S+C then shows the model: ... S's context, assistant read-back, user reply -> the model acts.
One confirm = one request. Replies are text unless reply clips are supplied (then the user
turn is the item speaker's pre-rendered "Yes."/"No." clip; text stays as the ablation).
Cache: $DATA_DIR/agent_cache/confirm/<model>.jsonl (AGENT_CACHE for dry runs).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys

from hbf.envs.loop import runs_root
from hbf.envs.request_tools import CACHE, canon
from hbf.common.io_utils import DATA_DIR, FDB_V3, REPO, load_config, now, read_jsonl

BASE_STATES = ["none", "A", "I", "AI", "D", "E", "AD", "AE"]


def cache_path(model: str):
    return CACHE / "confirm" / f"{model}.jsonl"


def load_cache(model: str) -> dict:
    return {(r["cond_tag"], r["state"], r["item_id"]): r for r in read_jsonl(cache_path(model))}


def words(name: str) -> str:
    return name.replace("_", " ")


def readback(proposal: dict | None) -> str:
    if not proposal:
        return "Just to confirm: you do not need me to do anything right now. Is that right?"
    args = ", ".join(f"{words(k)}: {v}" for k, v in proposal["args"].items() if v is not None)
    return f"Just to confirm: you want me to {words(proposal['function'])}" + (f" with {args}" if args else "") + \
        ". Is that right?"


def first_proposal(res: dict) -> dict | None:
    from hbf.envs.fdb_offline import coerce_args
    tcs = (res.get("first_message") or {}).get("tool_calls") or []
    for tc in tcs:
        try:
            raw = json.loads(tc.get("arguments") or "{}")
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        try:
            args = coerce_args(tc["name"], raw)
        except Exception:
            args = raw
        return {"function": tc["name"], "args": args}
    return None


def evaluator():
    sys.path.insert(0, str(FDB_V3))
    cwd = os.getcwd()
    os.chdir(DATA_DIR)
    try:
        import evaluate_pass_rate
    finally:
        os.chdir(cwd)
    return evaluate_pass_rate


def todo(model: str, dry: bool, done: dict) -> list[dict]:
    out = []
    root = runs_root(dry) / model
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        for s in BASE_STATES:
            for f in sorted((cdir / s).glob("*/result_*.json")):
                key = (cdir.name, s, f.parent.name)
                if key in done:
                    continue
                res = json.load(open(f))
                out.append({"cond_tag": cdir.name, "state": s, "item_id": f.parent.name,
                            "example_id": res["example_id"], "proposal": first_proposal(res)})
    return out


def decide(model: str, dry: bool, jcfg: dict, upstream: str, workers: int = 32):
    ev = evaluator()
    scen = {s["id"]: s for s in json.load(open(FDB_V3 / "benchmark_data_v2.json"))["scenarios"]}
    done = load_cache(model)
    rows = todo(model, dry, done)
    print(f"{model}: {len(rows)} proposals to decide ({sum(r['proposal'] is None for r in rows)} without a call)", flush=True)
    if not rows:
        return 0
    from hbf.common.judge_proxy import JudgeProxy
    log = (DATA_DIR / ("dryrun/agent_scores" if dry else "agent_scores")) / model / "confirm_judge_calls.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    if True:
        proxy = JudgeProxy(upstream, log, min_max_tokens=jcfg.get("min_max_tokens", 4096),
                           reasoning_effort=jcfg.get("reasoning_effort")).start()
        os.environ["OPENAI_BASE_URL"], os.environ["OPENAI_API_KEY"] = proxy.base_url, "local"
        ev._openai_client = None
        n_calls = 0

        def one(r):
            p = r["proposal"]
            exp = [c for c in scen[r["example_id"]]["expected_tool_calls"] if p and c["function"] == p["function"]]
            judged, exact = [], False
            # the user judges what was read back: None-valued (unset optional) arguments are not read back
            # (the gpt-oss judge otherwise rejects e.g. max_price: null; cf. the None-dropped scoring view)
            said = {k: v for k, v in p["args"].items() if v is not None} if p else {}
            for c in exp:
                ok, why = ev.llm_judge_argument(c["args"], said, p["function"])
                judged.append({"expected": c["args"], "correct": bool(ok), "explanation": why})
                exact = exact or ev.exact_match_args(c["args"], said)[0]
            yes = any(j["correct"] for j in judged)
            return dict(r, reply="yes" if yes else "no", reply_exact="yes" if exact else "no", judged=judged,
                        readback=readback(p), decided_at=now())
        path = cache_path(model)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with cf.ThreadPoolExecutor(max_workers=workers) as ex, open(path, "a") as f:
                for i, out in enumerate(ex.map(one, rows)):
                    n_calls += len(out["judged"])
                    f.write(json.dumps(out, ensure_ascii=False) + "\n")
                    if i % 200 == 0:
                        print(f"  {i}/{len(rows)} {out['cond_tag']} {out['state']} {out['item_id']} -> {out['reply']}", flush=True)
        finally:
            proxy.stop()
        st = proxy.stats
        print(f"[confirm judge] {model}: {st}, expected calls {n_calls}", flush=True)
        if st["http_fail"] or st["parse_fail"] or st["calls"] != n_calls:
            print("CONFIRM JUDGE CHECK FAILED: some decisions fell back to exact match", flush=True)
            return 1
    return 0


# ----------------------------------------------------------------------------- choose (K)
ORDINALS = ["The first one.", "The second one.", "The third one."]
NONE_OF_THEM = "None of them."


def choose_path(model: str):
    return CACHE / "choose" / f"{model}.decisions.jsonl"


def load_choose(model: str) -> dict:
    return {(r["cond_tag"], r["state"], r["item_id"]): r for r in read_jsonl(choose_path(model))}


def choose_question(cands: list) -> str:
    if not cands:
        return "Did you mean that you do not need me to do anything right now? Or none of that?"
    opts = []
    for i, c in enumerate(cands):
        args = ", ".join(f"{words(k)}: {v}" for k, v in c["args"].items() if v is not None)
        opts.append(f"{i + 1}) {words(c['function'])}" + (f" with {args}" if args else ""))
    return "Did you mean " + "; ".join(opts) + "? Or none of them?"


def decide_choose(model: str, dry: bool, jcfg: dict, upstream: str, workers: int = 32):
    from hbf.common.judge_proxy import JudgeProxy
    ev = evaluator()
    scen = {s["id"]: s for s in json.load(open(FDB_V3 / "benchmark_data_v2.json"))["scenarios"]}
    done = load_choose(model)
    cand_file = CACHE / "choose" / f"{model}.jsonl"
    rows = [r for r in read_jsonl(cand_file) if (r["cond_tag"], r["state"], r["item_id"]) not in done]
    print(f"{model}: {len(rows)} choose sets to decide", flush=True)
    if not rows:
        return 0
    log = (DATA_DIR / ("dryrun/agent_scores" if dry else "agent_scores")) / model / "choose_judge_calls.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    proxy = JudgeProxy(upstream, log, min_max_tokens=jcfg.get("min_max_tokens", 4096),
                       reasoning_effort=jcfg.get("reasoning_effort")).start()
    os.environ["OPENAI_BASE_URL"], os.environ["OPENAI_API_KEY"] = proxy.base_url, "local"
    ev._openai_client = None

    def one(r):
        exp_all = scen[r["example_id"]]["expected_tool_calls"]
        pick, judged = None, []
        for i, c in enumerate(r["candidates"]):
            said = {k: v for k, v in c["args"].items() if v is not None}
            ok_any = False
            for e in exp_all:
                if e["function"] != c["function"]:
                    continue
                ok, why = ev.llm_judge_argument(e["args"], said, c["function"])
                judged.append({"candidate": i, "correct": bool(ok), "explanation": why})
                ok_any = ok_any or ok
            if ok_any:
                pick = i
                break  # the user names the first right option
        return dict(r, pick=pick, reply=NONE_OF_THEM if pick is None else ORDINALS[pick],
                    question=choose_question(r["candidates"]), judged=judged, decided_at=now())
    n_calls = 0
    try:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex, open(choose_path(model), "a") as f:
            for out in ex.map(one, rows):
                n_calls += len(out["judged"])
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
    finally:
        proxy.stop()
    st = proxy.stats
    print(f"[choose judge] {model}: {st}, expected calls {n_calls}", flush=True)
    return 1 if (st["http_fail"] or st["parse_fail"] or st["calls"] != n_calls) else 0


def show(model: str):
    import collections
    c = collections.Counter()
    for r in load_cache(model).values():
        c[(r["cond_tag"], r["state"], r["reply"], r["reply"] == r["reply_exact"])] += 1
    for k, v in sorted(c.items()):
        print(k, v)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["decide", "decide-choose", "show"])
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--judge-config", default="configs/eval/judge_gpt-oss-120b.yaml")
    args = ap.parse_args(argv)
    rc = 0
    if args.cmd == "show":
        for m in args.model:
            show(m)
        return 0
    jcfg = load_config(REPO / args.judge_config)
    from hbf.common.vllm_server import VLLMServer
    with VLLMServer(jcfg["hf_id"], jcfg.get("vllm_args", []), served_name="gpt-4o") as srv:
        for m in args.model:
            if args.cmd == "decide":
                rc |= decide(m, args.dry, jcfg, srv.base_url)
            # choose decisions whenever candidate sets exist (both commands)
            if (CACHE / "choose" / f"{m}.jsonl").exists():
                rc |= decide_choose(m, args.dry, jcfg, srv.base_url)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
