"""Evaluate request policies on the VoiceCmd beds (synthetic test / dev, real SAP-Cmd test). Rule-based grading
(hbf.voicecmd.grader via VoiceCmdEnv.correct); no judge.

    python -m hbf.evaluate.eval_voicecmd run --config configs/rl/voicecmd_test_syn_v1.yaml [--adapter <dir>/vllm] --tag <name>
        [--limit 20] [--base-url URL]                              # learned / prompted policy (free request menu)
    python -m hbf.evaluate.eval_voicecmd run --config .. [--adapter ..] --tag <name> --prefix-state none A I K AI AK IK AIK \
        --lock-requests                                            # fixed request policies -> tags <name>-fx<STATE>
    python -m hbf.evaluate.eval_voicecmd table --tags <tag> ... [--fixed <name>] [--dry] [--out results/reports/x.md]
    python -m hbf.evaluate.eval_voicecmd paired --a <tag> --b <tag> [--dry]
    python -m hbf.evaluate.eval_voicecmd select --tags <dev tags in checkpoint order> [--dry]

run: greedy episodes (T=0, eval_max_tokens) in VoiceCmdEnv. Rows -> results/raw/rl-<tag>/voicecmd_<cond_tag>.jsonl
(dry runs: results/dryrun/rl-<tag>/), append-only, items already present are skipped. Each row: success (= state match,
the headline), args_match (tool + argument exact match, in order, over every attempted call), tool_match, state, requests,
price (round-5 prices of the served / attempted requests; refused requests of a fixed policy cost nothing), the attempted
calls and the simulator's results.
table: per level (typical / mild / moderate / severe; SAP-Cmd: clear / mild / moderate / severe) and pooled atypical
(mild + moderate + severe): accuracy, tool+argument exact match, requests and price per episode, request mix; with
--fixed, the fixed policies <name>-fx<STATE> and their per-item oracle (cheapest passing state; an item fails if no state
passes).
paired: a - b on the same episodes (pooled atypical and per level): difference in accuracy, item-clustered sign-flip p
(clusters = scenario, or SAP command: its 4 level recordings) and a cluster-bootstrap 95 % CI.
select: the pre-registered dev rule: highest pooled atypical dev accuracy; among tags within
1.0 point, the lowest mean price per atypical episode; then the earliest tag in the given order.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import random

from hbf.common.io_utils import REPO, config_hash, git_commit, load_config, now, read_jsonl
from hbf.envs import env_voicecmd as V

V.install()
from hbf.envs import env_agentic as EA  # noqa: E402
from hbf.grpo.rollout import run_many  # noqa: E402

ATYPICAL = ("mild", "moderate", "severe")
LEVEL_ORDER = ["typical", "clear", "mild", "moderate", "severe"]
STATES = ["none", "A", "I", "K", "AI", "AK", "IK", "AIK"]


def rows_root(tag: str, dry: bool):
    return REPO / "results" / ("dryrun" if dry else "raw") / f"rl-{tag}"


def canon(s: str) -> str:
    from hbf.envs.request_tools import canon as c
    return c(s)


def price_of(state: str, prices: dict) -> float:
    return round(sum(prices.get(x, 0.0) for x in canon(state).replace("none", "")), 4)


# ----------------------------------------------------------------------------- run
def cmd_run(args):
    cfg = load_config(args.config)
    if args.hide_menu:  # B1 zero-shot base model: the no-request prompt; fixed states are still forced
        cfg["beds"][V.BED]["hide_menu"] = True
    if args.firstturn:  # round 5b harness for the zero-shot base model: forced outputs in the first user turn
        if not args.lock_requests:
            raise SystemExit("--firstturn is for fixed request policies (--prefix-state ... --lock-requests)")
        cfg["beds"][V.BED]["firstturn"] = True
    dry = args.limit is not None
    if bool(args.prefix_state) != bool(args.lock_requests):
        raise SystemExit("--prefix-state and --lock-requests go together (a fixed request policy)")
    all_tasks, envs = EA.build(cfg, limit=args.limit)
    plans = [(f"{args.tag}-fx{canon(s)}", canon(s)) for s in args.prefix_state] if args.prefix_state \
        else [(args.tag, None)]
    todo = []
    for tag, ps in plans:
        rroot = rows_root(tag, dry)
        rroot.mkdir(parents=True, exist_ok=True)
        done = set()
        for f in rroot.glob("voicecmd_*.jsonl"):
            done |= {(r["cond_tag"], r["item_id"]) for r in read_jsonl(f)}
        tasks = [t for t in all_tasks if (t["cond_tag"], t["rec"]["item_id"]) not in done]
        print(f"[eval-vcmd] {tag}: {len(tasks)} episodes to run -> {rroot}", flush=True)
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
    model = args.model_name or ("policy" if args.adapter else served)
    commit = git_commit()
    gen = {"temperature": 0.0, "top_p": 1.0, "max_tokens": cfg.get("eval_max_tokens", 512)}
    try:
        for tag, ps, tasks in todo:
            ecfg = {**cfg, "adapter": args.adapter, "tag": tag}
            if ps is not None:
                ecfg.update(prefix_state=ps, lock_requests=True)
            eps = asyncio.run(run_many(base_url, model, envs, [(t, cfg["seed"], ps) for t in tasks], gen, lam=0.0,
                                       concurrency=cfg.get("eval_concurrency", 64), lock=ps is not None))
            write_rows(tag, dry, tasks, eps, envs, config_hash(ecfg), commit, ps, args.adapter)
    finally:
        if server:
            server.stop()
    return 0


def write_rows(tag, dry, tasks, eps, envs, chash, commit, fixed, adapter):
    rroot = rows_root(tag, dry)
    by = collections.defaultdict(list)
    for e, t in zip(eps, tasks):
        rec, env = t["rec"], EA.env_of(envs, t)
        g = env.grade(e, t) if not e.error else {}
        meta = rec.get("meta") or {}
        row = {"bed": V.BED, "item_id": rec["item_id"], "condition": rec["condition"], "severity": rec["severity"],
               "vc_model": rec["vc_model"], "model": f"rl-{tag}", "prediction": e.answer or "", "config_hash": chash,
               "git_commit": commit, "timestamp": now(), "cond_tag": t["cond_tag"], "level": V.level_of(rec),
               "item_key": V.item_key(rec), "kind": meta.get("kind"), "device": V.device_of(rec),
               "tools": meta.get("tools"), "zero_error": meta.get("zero_error"),
               "state": e.state, "n_requests": e.n_requests, "price": e.cost,
               "success": bool(e.correct), "args_match": bool(g.get("args_match")) and e.answer is not None,
               "tool_match": bool(g.get("tool_match")) and e.answer is not None,
               "n_calls": len(e.actual_calls), "n_failed_calls": sum(not r.get("ok") for r in e.call_results),
               "arg_errors": g.get("arg_errors"), "state_diff": g.get("state_diff"), "matched_ref": g.get("matched_ref"),
               "actual_calls": e.actual_calls, "call_results": e.call_results, "turns": e.turns, "error": e.error,
               "adapter": adapter}
        if fixed is not None:
            row.update(forced_state=fixed, forced_missing=getattr(e, "forced_missing", ""),
                       refused=getattr(e, "refused", 0))
        by[t["cond_tag"]].append(row)
    for ctag, rows in by.items():
        with open(rroot / f"voicecmd_{ctag}.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = len(rows)
        print(f"[eval-vcmd] {tag} {ctag}: n={n} acc={sum(r['success'] for r in rows) / n:.3f} "
              f"exact={sum(r['args_match'] for r in rows) / n:.3f} req={sum(r['n_requests'] for r in rows) / n:.2f} "
              f"states={dict(collections.Counter(r['state'] for r in rows))} "
              f"errors={sum(1 for r in rows if r['error'])}", flush=True)


# ----------------------------------------------------------------------------- tables + stats
def load_tag(tag: str, dry: bool) -> dict:
    """(cond_tag, item_id) -> row (the last row wins)."""
    out = {}
    for f in sorted(rows_root(tag, dry).glob("voicecmd_*.jsonl")):
        for r in read_jsonl(f):
            out[(r["cond_tag"], r["item_id"])] = r
    return out


def summarize(rows: list[dict], prices: dict) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    pr = [r["price"] if r.get("price") is not None else price_of(r["state"], prices) for r in rows]
    mix = collections.Counter()
    for r in rows:
        for x in canon(r["state"]).replace("none", ""):
            mix[x] += 1
    return {"n": n, "acc": 100 * sum(r["success"] for r in rows) / n,
            "exact": 100 * sum(r["args_match"] for r in rows) / n,
            "tool": 100 * sum(r["tool_match"] for r in rows) / n,
            "req": sum(r["n_requests"] for r in rows) / n, "price": sum(pr) / n,
            "A": 100 * mix["A"] / n, "I": 100 * mix["I"] / n, "K": 100 * mix["K"] / n,
            "none": 100 * sum(canon(r["state"]) == "none" for r in rows) / n,
            "errors": sum(1 for r in rows if r.get("error"))}


def oracle_rows(fixed: dict, prices: dict) -> list[dict]:
    """Per (cond_tag, item): the cheapest passing fixed state (served letters), else a failing row with no request."""
    keys = set().union(*[set(d) for d in fixed.values()]) if fixed else set()
    out = []
    for k in sorted(keys):
        cands = [d[k] for d in fixed.values() if k in d]
        ok = [r for r in cands if r["success"]]
        base = cands[0]
        if ok:
            best = min(ok, key=lambda r: (price_of(r["state"], prices), len(canon(r["state"]).replace("none", ""))))
            out.append(dict(best, price=price_of(best["state"], prices)))
        else:
            out.append(dict(base, success=False, args_match=False, tool_match=False, state="none", n_requests=0,
                            price=0.0))
    return out


def by_level(rows: list[dict]) -> dict:
    d = collections.defaultdict(list)
    for r in rows:
        d[r["level"]].append(r)
        if r["level"] in ATYPICAL:
            d["atypical"].append(r)
    return d


def fmt_table(named: list[tuple[str, list[dict]]], prices: dict) -> str:
    seen = {r["level"] for _, rows in named for r in rows}
    levels = [x for x in LEVEL_ORDER if x in seen] + sorted(seen - set(LEVEL_ORDER)) + ["atypical"]
    out = []
    for lvl in levels:
        out.append(f"\n**{lvl}**\n\n| policy | n | acc % | tool+arg exact % | req / ep | price / ep | A % | I % | K % |"
                   "\n|---|---|---|---|---|---|---|---|---|")
        for name, rows in named:
            s = summarize(by_level(rows).get(lvl, []), prices)
            if not s["n"]:
                continue
            out.append(f"| {name} | {s['n']} | {s['acc']:.1f} | {s['exact']:.1f} | {s['req']:.2f} | {s['price']:.3f} | "
                       f"{s['A']:.0f} | {s['I']:.0f} | {s['K']:.0f} |")
    return "\n".join(out)


def cmd_table(args):
    prices = V.DEFAULT_PRICES
    named = []
    for tag in args.tags:
        named.append((tag, list(load_tag(tag, args.dry).values())))
    if args.fixed:
        fixed = {}
        for s in STATES:
            d = load_tag(f"{args.fixed}-fx{s}", args.dry)
            if d:
                fixed[s] = d
                named.append((f"fixed {s}", list(d.values())))
        if fixed:
            named.append(("oracle (fixed states)", oracle_rows(fixed, prices)))
    txt = fmt_table(named, prices)
    print(txt)
    if args.out:
        with open(args.out, "a") as f:
            f.write(f"\n<!-- eval_voicecmd table {' '.join(args.tags)} fixed={args.fixed} {now()} -->\n" + txt + "\n")
    return 0


def paired_stats(a: list[dict], b: list[dict], n_boot: int = 5000, seed: int = 0) -> dict:
    """a, b: matched rows (same episodes). Clustered by item_key. -> {n, clusters, diff, p, ci}."""
    cl = collections.defaultdict(lambda: [0.0, 0])
    for x, y in zip(a, b):
        c = cl[x["item_key"]]
        c[0] += float(x["success"]) - float(y["success"])
        c[1] += 1
    sums = [v[0] for v in cl.values()]
    ns = [v[1] for v in cl.values()]
    N = sum(ns)
    if not N:
        return {"n": 0}
    diff = sum(sums) / N
    rng = random.Random(seed)
    obs = abs(sum(sums))
    hits = 0
    for _ in range(n_boot):
        s = sum(v if rng.random() < 0.5 else -v for v in sums)
        hits += abs(s) >= obs - 1e-12
    p = (hits + 1) / (n_boot + 1)
    boots = []
    k = len(sums)
    for _ in range(n_boot):
        idx = [rng.randrange(k) for _ in range(k)]
        boots.append(sum(sums[i] for i in idx) / max(1, sum(ns[i] for i in idx)))
    boots.sort()
    return {"n": N, "clusters": k, "diff": 100 * diff, "p": p,
            "ci": (100 * boots[int(0.025 * n_boot)], 100 * boots[int(0.975 * n_boot) - 1])}


def cmd_paired(args):
    A, B = load_tag(args.a, args.dry), load_tag(args.b, args.dry)
    keys = sorted(set(A) & set(B))
    ra, rb = [A[k] for k in keys], [B[k] for k in keys]
    groups = collections.defaultdict(lambda: ([], []))
    for x, y in zip(ra, rb):
        for g in (x["level"], "atypical" if x["level"] in ATYPICAL else None):
            if g:
                groups[g][0].append(x)
                groups[g][1].append(y)
    print(f"| level | n | clusters | {args.a} - {args.b} (pts) | 95 % CI | p |\n|---|---|---|---|---|---|")
    for g in [x for x in LEVEL_ORDER if x in groups] + sorted(set(groups) - set(LEVEL_ORDER) - {"atypical"}) \
            + (["atypical"] if "atypical" in groups else []):
        s = paired_stats(*groups[g])
        print(f"| {g} | {s['n']} | {s['clusters']} | {s['diff']:+.1f} | [{s['ci'][0]:+.1f}, {s['ci'][1]:+.1f}] | "
              f"{s['p']:.3f} |")
    return 0


def select(summaries: list[tuple[str, dict]], tol: float = 1.0) -> str:
    best = max(s["acc"] for _, s in summaries)
    near = [(i, t, s) for i, (t, s) in enumerate(summaries) if s["acc"] >= best - tol]
    near.sort(key=lambda x: (round(x[2]["price"], 6), x[0]))
    return near[0][1]


def cmd_select(args):
    sums = []
    for tag in args.tags:
        rows = [r for r in load_tag(tag, args.dry).values() if r["level"] in ATYPICAL]
        s = summarize(rows, V.DEFAULT_PRICES)
        sums.append((tag, s))
        print(f"{tag}: pooled atypical dev n={s['n']} acc={s.get('acc', 0):.1f} exact={s.get('exact', 0):.1f} "
              f"req={s.get('req', 0):.2f} price={s.get('price', 0):.3f}")
    sel = select([x for x in sums if x[1]["n"]])
    print(f"SELECTED: {sel}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "table", "paired", "select"])
    ap.add_argument("--config")
    ap.add_argument("--adapter")
    ap.add_argument("--tag")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--fixed")
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--base-url")
    ap.add_argument("--model-name", help="served model name on --base-url (default: policy with --adapter, else the "
                    "config's served_name)")
    ap.add_argument("--prefix-state", nargs="*")
    ap.add_argument("--lock-requests", action="store_true")
    ap.add_argument("--firstturn", action="store_true", help="zero-shot base model under fixed states: the forced "
                    "outputs in the first user turn, no request turns (hbf.evaluate.eval_firstturn's harness, round 5b)")
    ap.add_argument("--hide-menu", action="store_true", help="the no-request prompt (zero-shot base model under fixed "
                    "request policies, as the round-5 B1 baselines)")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "table": cmd_table, "paired": cmd_paired, "select": cmd_select}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
