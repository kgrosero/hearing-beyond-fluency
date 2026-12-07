"""The baselines a learned request policy must beat, on the voice agent's OpenAudioBench state table
(Qwen2.5-Omni, judge verdicts; states none / A / I / AI with the same fixed tool outputs as the RL environments):
never, always:<chain>, threshold:<chain> (mean log-prob, swept), oracle, per tier and pooled.

    python -m hbf.evaluate.baselines [--metric judge] [--out results/raw/rl-baselines/oab_qwen2.5-omni-7b_judge.json]

Policies come from hbf/envs/policy.py (imported unchanged). The threshold sweep uses 201 quantile taus of the
chain's confidences (the full sweep over every distinct value is quadratic on 6,900 rows) plus -inf / +inf.
"""
from __future__ import annotations

import argparse
import json
import math

from hbf.envs import policy as pol
from hbf.common.io_utils import DATA_DIR, REPO, now

TIERS = {"mild": "vc_atypical-mild_catts-exp025_v2", "moderate": "vc_atypical-moderate_catts-exp025_v2",
         "severe": "vc_atypical-severe_catts-exp025_v2"}
TYPICAL = "vc_typical_catts-exp025_v2"  # reported on its own, not pooled


def tiers(version: str) -> dict:
    return {k: v.replace("_v2", f"_{version}") for k, v in TIERS.items()}
CHAINS = ["A", "I", "AI", "IA"]


def taus(rows: dict, chain: str, k: int = 201) -> list[float]:
    vals = sorted(r[s]["conf"][pol.PRIMARY] for r in rows.values() for s in pol.chain_states(r, chain)
                  if math.isfinite(r[s]["conf"][pol.PRIMARY]))
    qs = sorted({vals[min(len(vals) - 1, int(i * len(vals) / (k - 1)))] for i in range(k)}) if vals else []
    return [float("-inf")] + [math.nextafter(v, math.inf) for v in qs] + [float("inf")]


def curve(rows: dict, chain: str, metric: str) -> list[dict]:
    pts = []
    for t in taus(rows, chain):
        s = pol.summarize(rows, f"threshold:{chain}", t, pol.PRIMARY, metric)
        pts.append({"tau": t, "acc": s["acc"], "req": s["requests_per_item"]})
    pts.sort(key=lambda p: (p["req"], -p["acc"]))
    return pts


def envelope(pts: list[dict]) -> list[dict]:
    out, best = [], -1
    for p in pts:
        if p["acc"] > best:
            out.append(p)
            best = p["acc"]
    return out


def best_at(pts, b):
    ok = [p["acc"] for p in pts if p["req"] <= b + 1e-9]
    return max(ok) if ok else None


def oracle_at_budget(rows: dict, budget: float, metric: str) -> float:
    need, base = [], 0
    for row in rows.values():
        if row["none"]["pass"][metric]:
            base += 1
            continue
        ok = [pol.n_requests(s) for s in row if row[s]["pass"][metric]]
        if ok:
            need.append(min(ok))
    need.sort()
    total = fixed = 0
    for k in need:
        if total + k > budget * len(rows) + 1e-9:
            break
        total += k
        fixed += 1
    return 100 * (base + fixed) / len(rows)


def fixed_table(model: str, scores_dir) -> dict:
    """State table from the RL code's own fixed-state runs (results/raw/rl-fixed-<model>-<state>/, BASE_SYSTEM
    prompt) with judge verdicts from `scores_dir` and EM."""
    from pathlib import Path

    from hbf.common.io_utils import read_jsonl
    table = {}
    for d in sorted((REPO / "results/raw").glob(f"rl-fixed-{model}-*")):
        state = d.name[len(f"rl-fixed-{model}-"):]
        for f in sorted(d.glob("*.jsonl")):
            rows = read_jsonl(f)
            vt = "_".join(x for x in (rows[0]["condition"], rows[0]["severity"], rows[0]["vc_model"]) if x)
            # v3 rows files (cond_tag ..._v3) were judged with --tag-suffix _v3 (copied rows reuse the v2 verdict)
            sfx = "_v3" if f.stem.endswith("_v3") else ""
            items = Path(scores_dir) / f"openaudiobench_{rows[0]['model']}_{vt}{sfx}.items.jsonl"
            ver = {r["item_id"]: r["verdict"] for r in read_jsonl(items)}
            for r in rows:
                v = ver.get(r["item_id"])
                table.setdefault(f.stem, {}).setdefault(r["item_id"], {})[state] = {
                    "conf": r["confidence"], "pass": {"judge": None if v is None else bool(v), "em": bool(r["em"])},
                    "no_call": False, "flag": False}
    return table


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-omni-7b")
    ap.add_argument("--metric", default="judge")
    ap.add_argument("--out")
    ap.add_argument("--source", default="recovery", choices=["recovery", "rl-fixed"],
                    help="recovery: the voice agent's hint-free runs; rl-fixed: our BASE_SYSTEM re-runs")
    ap.add_argument("--scores-dir", default=str(DATA_DIR / "rl_scores" / "fixed"))
    ap.add_argument("--version", default="v2", help="test manifest version of the rl-fixed rows (v2 | v3)")
    args = ap.parse_args(argv)
    if args.source == "rl-fixed":
        table = fixed_table(args.model, args.scores_dir)
    else:
        table = json.load(open(DATA_DIR / "agent_runs_qa" / args.model / "state_table.json"))["table"]
    tt = tiers(args.version)
    groups = {k: {f"{v}/{i}": r for i, r in table[v].items()} for k, v in tt.items() if v in table}
    groups["pooled"] = {k: r for g in list(groups.values()) for k, r in g.items()}
    typ = TYPICAL.replace("_v2", f"_{args.version}")
    if typ in table:
        groups["vc_typical"] = {f"{typ}/{i}": r for i, r in table[typ].items()}
    res = {"model": args.model, "metric": args.metric, "computed_at": now(), "bed": "openaudiobench", "groups": {}}
    for name, rows in groups.items():
        rows = {k: r for k, r in rows.items() if all(r[s]["pass"].get(args.metric) is not None for s in r)}
        fixed = {p: pol.summarize(rows, p, metric=args.metric) for p in
                 ["never", "always:A", "always:I", "always:AI", "oracle", "oracle:A", "oracle:I"]}
        curves = {c: curve(rows, c, args.metric) for c in CHAINS}
        best = {c: {b: best_at(curves[c], b) for b in (0.1, 0.2, 0.25, 0.5, 1.0, 2.0)} for c in CHAINS}
        res["groups"][name] = {"n": len(rows),
                               "fixed": {p: {"acc": s["acc"], "req": s["requests_per_item"]} for p, s in fixed.items()},
                               "threshold_best_at_budget": best,
                               "oracle_at_budget": {b: oracle_at_budget(rows, b, args.metric) for b in (0.1, 0.2, 0.25, 0.5, 1.0)},
                               "envelopes": {c: envelope(curves[c]) for c in CHAINS}}
        f = res["groups"][name]["fixed"]
        print(f"{name:9s} n={len(rows)} " + "  ".join(f"{p}={s['acc']:.1f}@{s['req']:.2f}" for p, s in f.items()))
        for c in CHAINS:
            print(f"          threshold:{c:3s} " + "  ".join(f"<={b}:{v:.1f}" for b, v in best[c].items() if v is not None))
        print("          oracle@budget " + "  ".join(f"<={b}:{v:.1f}" for b, v in res["groups"][name]["oracle_at_budget"].items()))
    tag = "" if args.source == "recovery" else "_rlfixed" + ("" if args.version == "v2" else f"_{args.version}")
    out = args.out or (REPO / "results/raw/rl-baselines" / f"oab_{args.model}_{args.metric}{tag}.json")
    from pathlib import Path
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=lambda x: str(x))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
