"""Evaluate a request policy (LoRA adapter or the base model with the request menu) on the agentic v3 TEST beds, judge it
with the test beds' own judges, and compare with their fixed-state policies.

    python -m hbf.evaluate.eval_agentic run   --config configs/rl/agentic_test.yaml --adapter <dir>/vllm --tag <name> [--limit 20]
    python -m hbf.evaluate.eval_agentic judge --tag <name> [--dry]          # GPU x2: gpt-oss-120b, FDB scorer + Ego4D slot judge
    python -m hbf.evaluate.eval_agentic table --tags <name> ... [--out results/reports/rl_results_agentic_auto.md]   # CPU
  round 5 baselines (fixed request policies, one server for all states):
    python -m hbf.evaluate.eval_agentic run --config .. [--adapter ..] --tag <name> --prefix-state none A I AI AK AIK --lock-requests
        -> tags <name>-fx<STATE>: every episode starts from the servable part of STATE (hbf.envs.env_agentic.forced_subset)
           and any further request is refused (not served, not counted; rows: forced_state, forced_missing, refused)
    python -m hbf.evaluate.eval_agentic judge --tags <name> ... [--workers 6]   # one judge server, (tag, condition) in parallel

run: greedy episodes in hbf.envs.env_agentic (same fixed tool outputs as the earlier fixed-state runs; run
WITHOUT AGENT_CACHE so the real caches are read). Writes
  FDB    an FDB-v3 mirror $DATA_DIR/rl_fdb_runs/<tag>/<cond_tag>/<item_id>/result_rl_policy.json (FDB result format:
         example_id, actual_tool_calls, transcript) + rows results/raw/rl-<tag>/fdb_<cond_tag>.jsonl
  Ego4D  rows results/raw/rl-<tag>/ego4d_<cond_tag>.jsonl (the Ego4D runner's fields: prediction, parsed, reference, text,
         stratum, state, n_requests)
(dry runs: $DATA_DIR/dryrun/rl_fdb_runs, results/dryrun/rl-<tag>/).
judge: FDB mirrors through hbf.evaluate.fdb_score (unchanged FDB CLIs, judge checks) -> $DATA_DIR/rl_scores/<tag>/fdb/<cond_tag>;
Ego4D rows through the Ego4D test bed's judge prompt / parser / verdict rule (hbf.evaluate.ego4d_score, imported), with a
judge cache of our own that is seeded read-only from theirs (identical (reference, reply) pairs share one verdict)
-> $DATA_DIR/rl_scores/<tag>/ego4d_scored.jsonl.
table: per bed x tier, the policy's judge accuracy and requests per item next to the never / always / threshold / oracle
policies composed from the test beds' Qwen2.5-Omni state tables (judge metric; Ego4D strict, set = kept), plus the
threshold policy at the learned policy's own budget (hbf.envs.policy.curve / acc_at_budget).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import time
from pathlib import Path

from hbf.common.io_utils import DATA_DIR, REPO, config_hash, git_commit, load_config, now, read_jsonl
from hbf.envs import env_agentic as EA
from hbf.grpo.rollout import run_many

PROVIDER = "rl_policy"
TIERS = {"vc_typical": "typical", "mild": "mild", "moderate": "moderate", "severe": "severe"}


def tier_of(rec_or_row) -> str:
    return rec_or_row.get("severity") or "typical"


def mirror_root(tag: str, dry: bool) -> Path:
    return DATA_DIR / ("dryrun" if dry else "") / "rl_fdb_runs" / tag


def rows_root(tag: str, dry: bool) -> Path:
    return REPO / "results" / ("dryrun" if dry else "raw") / f"rl-{tag}"


def scores_root(tag: str, dry: bool) -> Path:
    return DATA_DIR / ("dryrun" if dry else "") / "rl_scores" / tag


# Round 5 (2026-11-14): the judge is shown the calls WITHOUT None-valued arguments. The harness logs
# an omitted optional argument as None (search_products max_price), which the judge rejects as an extra argument.
# FDB_SCORE = "dn" -> scores in rl_scores/<tag>/fdb_dn (mirrors copied by hbf.evaluate.fdb_dropnone); "" -> the rounds 2-4
# scores in rl_scores/<tag>/fdb. Set HBF_FDB_SCORE="" to reproduce old tables.
FDB_SCORE = os.environ.get("HBF_FDB_SCORE", "dn")


def fdb_scores_dir(tag: str, dry: bool) -> Path:
    return scores_root(tag, dry) / ("fdb_dn" if FDB_SCORE == "dn" else "fdb")


# ----------------------------------------------------------------------------- run
def cmd_run(args):
    if os.environ.get("AGENT_CACHE"):
        raise SystemExit("run the test evaluation without AGENT_CACHE (the test beds' real caches)")
    cfg = load_config(args.config)
    dry = args.limit is not None
    if bool(args.prefix_state) != bool(args.lock_requests):
        raise SystemExit("--prefix-state and --lock-requests go together (a fixed request policy)")
    all_tasks, envs = EA.build(cfg, limit=args.limit, beds=args.beds)
    # (tag, fixed state | None): the learned / prompted policy, or (round 5) one tag per fixed request policy
    plans = [(f"{args.tag}-fx{T_canon(s)}", T_canon(s)) for s in args.prefix_state] if args.prefix_state \
        else [(args.tag, None)]
    todo = []
    for tag, ps in plans:
        rroot = rows_root(tag, dry)
        rroot.mkdir(parents=True, exist_ok=True)
        done = set()
        for f in rroot.glob("*.jsonl"):
            done |= {(r.get("bed"), r["cond_tag"], r["item_id"]) for r in read_jsonl(f)}
        tasks = [t for t in all_tasks if (t["bed"], t["cond_tag"], t["rec"]["item_id"]) not in done]
        print(f"[eval] {len(tasks)} test episodes to run -> {rroot}", flush=True)
        if tasks:
            todo.append((tag, ps, tasks))
    if not todo:
        return 0
    server, served = None, cfg["llm"]["served_name"]
    base_url = args.base_url
    if not base_url:
        from hbf.common.vllm_server import VLLMServer
        va = list(cfg["llm"]["vllm_args"])
        if args.adapter:
            os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
            va += ["--enable-lora", "--max-lora-rank", str(cfg["lora"]["r"]), "--lora-modules", f"policy={args.adapter}"]
        server = VLLMServer(cfg["llm"]["hf_id"], va, served_name=served).start()
        base_url = server.base_url
    model = "policy" if args.adapter else served
    commit = git_commit()
    gen = {"temperature": 0.0, "top_p": 1.0, "max_tokens": cfg.get("eval_max_tokens", 512)}
    if cfg.get("eval_extra_body"):  # e.g. chat_template_kwargs of a text LLM (round 5 cascade)
        gen["extra_body"] = cfg["eval_extra_body"]
    try:
        for tag, ps, tasks in todo:
            ecfg = {**cfg, "adapter": args.adapter, "tag": tag}
            if ps is not None:
                ecfg.update(prefix_state=ps, lock_requests=True)
            eps = asyncio.run(run_many(base_url, model, envs, [(t, cfg["seed"], ps) for t in tasks], gen, lam=0.0,
                                       concurrency=cfg.get("eval_concurrency", 64), lock=ps is not None))
            write_rows(tag, dry, tasks, eps, envs, config_hash(ecfg), commit, ps)
    finally:
        if server:
            server.stop()
    return 0


def T_canon(state: str) -> str:
    from hbf.envs.request_tools import canon
    return canon(state)


def write_rows(tag: str, dry: bool, tasks: list, eps: list, envs: dict, chash: str, commit: str, fixed: str | None):
    rroot = rows_root(tag, dry)
    by = collections.defaultdict(list)
    mroot = mirror_root(tag, dry)
    for e, t in zip(eps, tasks):
        rec = t["rec"]
        meta = rec.get("meta") or {}
        row = {"bed": t["bed"], "item_id": rec["item_id"], "condition": rec["condition"], "severity": rec["severity"],
               "vc_model": rec["vc_model"], "model": f"rl-{tag}", "prediction": e.answer or "",
               "config_hash": chash, "git_commit": commit, "timestamp": now(), "cond_tag": t["cond_tag"],
               "state": e.state, "n_requests": e.n_requests, "train_reward_correct": e.correct, "turns": e.turns,
               "error": e.error}
        if fixed is not None:  # round 5: a fixed request policy (requests forced, later ones refused)
            row.update(forced_state=fixed, forced_missing=getattr(e, "forced_missing", ""),
                       refused=getattr(e, "refused", 0))
            if t["bed"] == "fdb":
                row["has_picture"] = bool(EA.env_of(envs, t).store.image(rec))
        if t["bed"] == "fdb":
            calls = [dict(c, timestamp_start=0.0, timestamp_end=0.0) for c in getattr(e, "actual_calls", [])]
            row.update(actual_tool_calls=calls, example_id=meta.get("example_id"), tool_errors=e.tool_errors)
            res = {"example_id": meta.get("example_id"), "pid": meta.get("speaker_id"), "provider": PROVIDER,
                   "status": "completed", "model": f"rl-{tag}", "condition": rec["condition"],
                   "severity": rec["severity"], "vc_model": rec["vc_model"], "cond_tag": t["cond_tag"],
                   "item_id": rec["item_id"], "actual_tool_calls": calls, "transcript": e.answer or "", "asr_chunks": [],
                   "state": e.state, "n_requests": e.n_requests, "turns": e.turns, "config_hash": chash,
                   "git_commit": commit}
            d = mroot / t["cond_tag"] / rec["item_id"]
            d.mkdir(parents=True, exist_ok=True)
            json.dump(res, open(d / f"result_{PROVIDER}.json", "w"), indent=1, ensure_ascii=False)
        else:
            from hbf.envs.ego4d_run import parse_reply
            row.update(parsed=parse_reply(e.answer or ""), reference=rec["reference"], text=rec["text"],
                       stratum=meta.get("condition"), video_uid=meta.get("video_uid"))
        by[(t["bed"], t["cond_tag"])].append(row)
    for (bed, ctag), rows in by.items():
        with open(rroot / f"{bed}_{ctag}.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = len(rows)
        st = collections.Counter(r["state"] for r in rows)
        print(f"[eval] {tag} {bed} {ctag}: n={n} train-reward acc={sum(r['train_reward_correct'] for r in rows) / n:.3f} "
              f"req/item={sum(r['n_requests'] for r in rows) / n:.2f} states={dict(st)}"
              + (f" refused/item={sum(r['refused'] for r in rows) / n:.2f} "
                 f"skipped={dict(collections.Counter(r['forced_missing'] for r in rows if r['forced_missing']))}"
                 if fixed is not None else "")
              + f" errors={sum(1 for r in rows if r['error'])}", flush=True)


# ----------------------------------------------------------------------------- judge
def ego4d_judge(rows: list[dict], base_url: str, cache_path: Path, workers: int = 96) -> dict:
    """The Ego4D slot judge (prompt, parser, model, settings)."""
    import concurrent.futures as cf

    from openai import OpenAI

    from hbf.evaluate.ego4d_score import JUDGE_VERSION, jkey, judge_messages, parse_judge
    from hbf.evaluate.ego4d_score import scores_root as their_root
    jcfg = load_config(REPO / "configs/eval/judge_gpt-oss-120b.yaml")
    cache = {r["key"]: r["verdict"] for r in read_jsonl(their_root(False) / "judge_cache.jsonl") if r.get("verdict")}
    cache.update({r["key"]: r["verdict"] for r in read_jsonl(cache_path) if r.get("verdict")})
    todo = {}
    for r in rows:
        k = jkey(r)
        if k not in cache:
            todo.setdefault(k, r)
    print(f"[ego4d judge] {len(todo)} new (reference, reply) pairs; {len(rows) - len(todo)} rows cached", flush=True)
    client = OpenAI(base_url=base_url, api_key="local", timeout=900)
    stats = collections.Counter()
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    def one(item):
        k, r = item
        v = content = None
        for _ in range(3):
            try:
                kw = {"reasoning_effort": jcfg["reasoning_effort"]} if jcfg.get("reasoning_effort") else {}
                resp = client.chat.completions.create(model="gpt-4o", messages=judge_messages(r), temperature=0.0,
                                                      max_tokens=jcfg.get("min_max_tokens", 4096),
                                                      seed=jcfg.get("seed", 0), **kw)
                content = resp.choices[0].message.content
                stats["calls"] += 1
                v = parse_judge(content)
                if v:
                    break
                stats["parse_fail"] += 1
            except Exception:  # noqa: BLE001
                stats["http_fail"] += 1
                time.sleep(5)
        return {"key": k, "judge_version": JUDGE_VERSION, "judge_model": jcfg["hf_id"], "verdict": v,
                "content": content, "text": r["text"], "reference": r["reference"], "prediction": r["prediction"],
                "timestamp": now()}
    with cf.ThreadPoolExecutor(max_workers=workers) as ex, open(cache_path, "a") as f:
        for out in ex.map(one, todo.items()):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            if out["verdict"]:
                cache[out["key"]] = out["verdict"]
    print(f"[ego4d judge] {dict(stats)}", flush=True)
    return cache


def cmd_judge(args):
    """One tag (--tag): as rounds 2-4, in process. Several tags (--tags, round 5): one judge server; the FDB
    (tag, condition) mirrors are scored by `--workers` parallel hbf.evaluate.fdb_score processes (each with its own
    counting proxy and checks, unchanged), then each tag's Ego4D rows."""
    dry = args.dry
    tags = args.tags or [args.tag]
    multi = bool(args.tags)
    jcfg = load_config(REPO / "configs/eval/judge_gpt-oss-120b.yaml")
    from hbf.evaluate import fdb_score
    from hbf.common.vllm_server import VLLMServer
    status = 0
    with VLLMServer(jcfg["hf_id"], jcfg.get("vllm_args", []), served_name="gpt-4o") as srv:
        jobs = []
        for tag in tags:
            for d in sorted(p for p in mirror_root(tag, dry).glob("*") if p.is_dir()):
                if d.name.endswith("__dropnone"):
                    continue
                out = fdb_scores_dir(tag, dry) / d.name
                if (out / "summary.json").exists() and json.load(open(out / "summary.json")).get("judge_ok"):
                    continue
                if FDB_SCORE == "dn":
                    from hbf.evaluate import fdb_dropnone
                    d = fdb_dropnone.make(d, PROVIDER)
                jobs.append((tag, d, out))
        if not multi:
            for tag, d, out in jobs:
                status |= fdb_score.main(["--mirror", str(d), "--provider", PROVIDER, "--out", str(out),
                                          "--judge-base-url", srv.base_url])
        elif jobs:
            import concurrent.futures as cf
            import subprocess
            import sys

            def one(job):
                tag, d, out = job
                out.mkdir(parents=True, exist_ok=True)
                with open(out / "fdb_score.log", "w") as lf:
                    rc = subprocess.run([sys.executable, "-m", "hbf.evaluate.fdb_score", "--mirror", str(d), "--provider",
                                         PROVIDER, "--out", str(out), "--judge-base-url", srv.base_url],
                                        stdout=lf, stderr=subprocess.STDOUT, cwd=REPO).returncode
                print(f"[fdb judge] {tag} {out.name}: exit {rc}", flush=True)
                return rc
            with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for rc in ex.map(one, jobs):
                    status |= int(rc != 0)
        for tag in tags:
            rroot, sroot = rows_root(tag, dry), scores_root(tag, dry)
            rows = [r for f in sorted(rroot.glob("ego4d_*.jsonl")) for r in read_jsonl(f)]
            if rows:
                from hbf.evaluate.ego4d_score import verdicts
                cache = ego4d_judge(rows, srv.base_url, sroot / "ego4d_judge_cache.jsonl")
                from hbf.evaluate.ego4d_score import jkey
                n_unj = 0
                with open(sroot / "ego4d_scored.jsonl", "w") as f:
                    for r in rows:
                        v = verdicts(r, cache.get(jkey(r)))
                        n_unj += v["judge"] is None
                        f.write(json.dumps({**r, **{f"v_{k}": x for k, x in v.items()}}, ensure_ascii=False) + "\n")
                print(f"[ego4d judge] {tag}: {len(rows)} rows scored, {n_unj} without a verdict", flush=True)
                status |= int(n_unj > 0)
    return status


# ----------------------------------------------------------------------------- tables
def fdb_verdicts(tag: str, dry: bool) -> dict:
    """(cond_tag, item_id) -> judge pass, from fdb_score's summary (folder order) + pass_rate_llm.json."""
    out = {}
    root = fdb_scores_dir(tag, dry)
    if not root.exists() and (scores_root(tag, dry) / "fdb").exists():
        print(f"WARNING {tag}: no {root.name} scores (re-judge with hbf.evaluate.eval_agentic judge); nothing read", flush=True)
    for d in sorted(root.glob("*")):
        s, p = d / "summary.json", d / "pass_rate_llm.json"
        if not (s.exists() and p.exists()):
            continue
        summ = json.load(open(s))
        if not summ.get("judge_ok"):
            print(f"WARNING judge checks failed for {d}", flush=True)
            continue
        rep = json.load(open(p))
        for folder, r in zip(summ["folders"], rep["scenario_results"]):
            out[(d.name, folder)] = bool(r["passed"])
    return out


def baseline_fdb(model="qwen2.5-omni-7b") -> dict:
    """Fixed-state policies from the voice agent's state table (judge), per tier: never / always / oracle over the
    policy's action set (A, I, C, K; <= 3 requests) / threshold chain IAC at 0.25 / 0.5 / 1.0 requests (curve)."""
    from hbf.envs import policy as pol
    from hbf.grpo.reward_agentic import tier_name
    tab = json.load(open(DATA_DIR / "agent_runs" / model / "state_table.json"))["table"]
    allowed = {"none", "A", "I", "AI", "C", "K", "AC", "AK", "IC", "IK", "AIC", "AIK", "CK", "ACK", "ICK"}
    out = {}
    for ctag, items in tab.items():
        t = tier_name(ctag)
        if t not in ("typical", "mild", "moderate", "severe"):
            continue
        rows = {i: {s: v for s, v in row.items() if s in allowed} for i, row in items.items()}
        rows = {i: r for i, r in rows.items() if "none" in r and r["none"]["pass"].get("judge") is not None}
        out[t] = {"_table": rows}
        for name, p in [("never", "never"), ("always A", "always:A"), ("always I", "always:I"),
                        ("always A+I", "always:IA"), ("oracle", "oracle")]:
            out[t][name] = pol.summarize(rows, p, metric="judge")
        out[t]["_curve"] = pol.curve(rows, "IAC", metric="judge")
    return out


def baseline_ego4d(model="qwen2.5-omni-7b") -> dict:
    from hbf.envs import policy as pol
    from hbf.envs.ego4d_run import review_status
    from hbf.grpo.reward_agentic import tier_name
    tab = json.load(open(DATA_DIR / "agent_runs" / "ego4d" / model / "state_table.json"))["table"]
    rev = review_status()
    allowed = {"none", "A", "I", "AI", "K", "IK", "AK", "AIK"}
    out = {}
    for ctag, items in tab.items():
        t = tier_name(ctag)
        if t not in ("typical", "mild", "moderate", "severe"):
            continue
        rows = {i.replace("ego4d_cmd-", ""): {s: v for s, v in row.items() if s in allowed} for i, row in items.items()
                if rev.get(i) != "reject" and rev.get(i.replace("ego4d_cmd-", "")) != "reject"}
        out[t] = {"_table": rows}
        for name, p in [("never", "never"), ("always A", "always:A"), ("always I", "always:I"),
                        ("always A+I", "always:IA"), ("oracle", "oracle")]:
            out[t][name] = pol.summarize(rows, p, metric="judge")
        out[t]["_curve"] = pol.curve(rows, "IA", metric="judge")
    return out


def policy_scores(tag: str, dry: bool) -> dict:
    """bed -> tier -> {n, acc (judge %), req, severe...}."""
    from hbf.envs.ego4d_run import review_status
    out = collections.defaultdict(dict)
    fv = fdb_verdicts(tag, dry)
    rroot = rows_root(tag, dry)
    for f in sorted(rroot.glob("fdb_*.jsonl")):
        rows = read_jsonl(f)
        if not rows:
            continue
        js = [(fv.get((r["cond_tag"], r["item_id"])), r) for r in rows]
        js = [(j, r) for j, r in js if j is not None]
        if js:
            out["fdb"][tier_of(rows[0])] = {"n": len(js), "acc": 100 * sum(j for j, _ in js) / len(js),
                                           "req": sum(r["n_requests"] for _, r in js) / len(js),
                                           "train_reward": 100 * sum(r["train_reward_correct"] for _, r in js) / len(js),
                                           "states": dict(collections.Counter(r["state"] for _, r in js))}
    sc = scores_root(tag, dry) / "ego4d_scored.jsonl"
    rev = review_status()
    by = collections.defaultdict(list)
    for r in read_jsonl(sc):
        if r.get("v_judge") is None or rev.get(r["item_id"]) == "reject" \
                or rev.get(r["item_id"].replace("ego4d_cmd-", "")) == "reject":
            continue
        by[tier_of(r)].append(r)
    for t, rows in by.items():
        f_rows = [r for r in rows if r["stratum"] == "F"]
        out["ego4d"][t] = {"n": len(rows), "acc": 100 * sum(r["v_judge"] for r in rows) / len(rows),
                           "core": 100 * sum(bool(r["v_core"]) for r in rows) / len(rows),
                           "req": sum(r["n_requests"] for r in rows) / len(rows),
                           "train_reward": 100 * sum(r["train_reward_correct"] for r in rows) / len(rows),
                           "F_ask": 100 * sum(r["v_judge"] for r in f_rows) / max(1, len(f_rows)),
                           "F_which": 100 * sum(r.get("v_question_kind") == "which_object" for r in f_rows)
                           / max(1, len(f_rows)),
                           "false_ask_nonF": 100 * sum(r.get("v_reply_type") == "question" for r in rows
                                                       if r["stratum"] != "F") / max(1, sum(r["stratum"] != "F"
                                                                                            for r in rows)),
                           "states": dict(collections.Counter(r["state"] for r in rows))}
    return out


def cmd_table(args):
    from hbf.envs import policy as pol
    base = {"fdb": baseline_fdb(), "ego4d": baseline_ego4d()}
    pols = {t: policy_scores(t, args.dry) for t in args.tags}
    L = [f"# Agentic RL results, auto-generated ({now()})", "",
         "Written by `python -m hbf.evaluate.eval_agentic table`; numbers only. Judge = gpt-oss-120b (FDB: FDB-v3 pass rule; "
         "Ego4D: slot judge, strict, set = kept). Baselines: Qwen2.5-Omni-7B fixed-state policies composed from the "
         "earlier v3 test state tables (judge). `thr@budget` = the threshold policy (FDB chain "
         "IAC, Ego4D chain IA; confidence = mean log-prob) at the learned policy's own requests per item.", ""]
    for bed in ("fdb", "ego4d"):
        L += [f"## {bed}: judge accuracy % (requests per item)", "",
              "| policy | typical | mild | moderate | severe | 3 tiers pooled |", "|---|---|---|---|---|---|"]
        tiers = ["typical", "mild", "moderate", "severe"]

        def cell(s):
            return f"{s['acc']:.1f} ({s['requests_per_item']:.2f})" if s and s.get("n") else "-"
        for name in ("never", "always A", "always I", "always A+I", "oracle"):
            vals = [base[bed].get(t, {}).get(name) for t in tiers]
            pool = [v for v in vals[1:] if v and v.get("n")]
            pa = sum(v["acc"] * v["n"] for v in pool) / max(1, sum(v["n"] for v in pool)) if pool else None
            pr = sum(v["requests_per_item"] * v["n"] for v in pool) / max(1, sum(v["n"] for v in pool)) if pool else None
            L.append(f"| {name} | " + " | ".join(cell(v) for v in vals) +
                     (f" | {pa:.1f} ({pr:.2f}) |" if pa is not None else " | - |"))
        for b in (0.25, 0.5, 1.0):
            vals = [pol.acc_at_budget(base[bed][t]["_curve"], b) if t in base[bed] else None for t in tiers]
            L.append(f"| threshold @{b} | " + " | ".join(f"{v:.1f}" if v is not None else "-" for v in vals) + " | |")
        for tag, ps in pols.items():
            p = ps.get(bed, {})
            vals = [p.get(t) for t in tiers]
            pool = [v for v in vals[1:] if v]
            cells = [f"**{v['acc']:.1f}** ({v['req']:.2f})" if v else "pending" for v in vals]
            if pool:
                n = sum(v["n"] for v in pool)
                cells.append(f"**{sum(v['acc'] * v['n'] for v in pool) / n:.1f}** "
                             f"({sum(v['req'] * v['n'] for v in pool) / n:.2f})")
            else:
                cells.append("pending")
            L.append(f"| **{tag}** | " + " | ".join(cells) + " |")
        L.append("")
        for tag, ps in pols.items():
            for t in tiers:
                v = ps.get(bed, {}).get(t)
                if not v or t not in base[bed]:
                    continue
                thr = pol.acc_at_budget(base[bed][t]["_curve"], v["req"])
                L.append(f"- {tag} {bed} {t}: judge {v['acc']:.1f} at {v['req']:.2f} req vs threshold "
                         f"{thr:.1f} at <= that budget, never {base[bed][t]['never']['acc']:.1f}, oracle "
                         f"{base[bed][t]['oracle']['acc']:.1f} @ {base[bed][t]['oracle']['requests_per_item']:.2f}; "
                         f"train-reward acc {v['train_reward']:.1f}; states {v['states']}"
                         + (f"; F ask {v['F_ask']:.0f} % (which-object {v['F_which']:.0f} %), false asks on A/E/C "
                            f"{v['false_ask_nonF']:.0f} %, core {v['core']:.1f}" if bed == "ego4d" else ""))
        L.append("")
    from hbf.evaluate.auto_report import gpu_hours
    L += ["## GRPO training (rollouts at T=1, train reward)", ""]
    for lam in ("0.02", "0.05", "0.02_v2", "0.05_v2"):  # _v2 = after the dead <tool_call> token fix (hbf.sft.model)
        m = read_jsonl(DATA_DIR / "results_raw" / f"rl-agentic_grpo_l{lam}" / "metrics.jsonl")
        if not m and lam.endswith("_v2"):
            continue
        if not m:
            L.append(f"- lam {lam}: not started")
            continue
        def avg(rs, k):
            v = [r[k] for r in rs if isinstance(r.get(k), (int, float))]
            return sum(v) / len(v) if v else float("nan")
        L.append(f"- lam {lam}: {len(m)} steps (last {m[-1].get('step')}); first 10: acc {avg(m[:10], 'acc'):.3f} req "
                 f"{avg(m[:10], 'requests'):.3f}; last 10: acc {avg(m[-10:], 'acc'):.3f} req {avg(m[-10:], 'requests'):.3f}")
        last = m[-1].get("by_tier") or {}
        L.append("  - last step: " + "; ".join(f"{t} acc {v.get('acc', 0):.2f} req {v.get('req', 0):.2f}"
                                               for t, v in sorted(last.items())))
    if args.jobs:
        L += ["", "## GPU-hours (sacct, elapsed x allocated GPUs)", ""] + gpu_hours(args.jobs)
    text = "\n".join(L) + "\n"
    p = REPO / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    print(text)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "judge", "table"])
    ap.add_argument("--config", default="configs/rl/agentic_test.yaml")
    ap.add_argument("--adapter")
    ap.add_argument("--tag")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--beds", nargs="*", default=None)
    ap.add_argument("--base-url")
    ap.add_argument("--out", default="results/reports/rl_results_agentic_auto.md")
    ap.add_argument("--jobs", nargs="*", default=[])
    ap.add_argument("--prefix-state", nargs="+", default=None, help="run: fixed request policies (with --lock-requests)")
    ap.add_argument("--lock-requests", action="store_true", help="run: refuse every request after the forced ones")
    ap.add_argument("--workers", type=int, default=6, help="judge --tags: parallel FDB scoring processes")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "judge": cmd_judge, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
