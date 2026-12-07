"""Round-5 FDB dev: judge benchmark file, dev tables and the pre-registered checkpoint selection
.

    python -m hbf.evaluate.dev_r5 bench                                 # -> $DATA_DIR/rl_cache/bench/fdb_dev_v1.json (CPU)
    python -m hbf.evaluate.dev_r5 table --ref <tag> --tags <tag> ... [--fixed <prefix>] [--select] [--out <md>] [--dry]

bench: an FDB-format benchmark (id, domain, difficulty, title, dialogue[-1].ai = expected intent, expected_tool_calls,
       disfluency_features, state_rollback_test) from manifests/source/fdb_dev_v1.jsonl, for the unchanged FDB-v3
       evaluator CLIs (hbf.evaluate.fdb_score reads it through HBF_FDB_BENCHMARK).
table: per tag the judge accuracy (fdb_dn view), requests and price per episode, POOLED over the three atypical dev
       tiers (900 episodes; the typical tier is shown separately; tiers are never compared),
       the train-reward accuracy (rule), the oracle over the fixed-state tags <prefix>-fx<STATE> (per item the cheapest
       passing state, judge), and the scenario-clustered paired difference to --ref (sign-flip p, bootstrap 95% CI).
--select: the pre-registered rule over the --tags (candidates): the highest pooled atypical judge accuracy; candidates
       within SELECT_BAND points of it -> the one with the lowest mean price per atypical episode (then the earlier
       checkpoint, i.e. the order given).
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
from pathlib import Path

from hbf.common.io_utils import DATA_DIR, REPO, now, read_jsonl

PRICES = {"A": 0.01, "I": 0.15, "K": 0.05, "C": 0.03}
ATYP = ("mild", "moderate", "severe")
SELECT_BAND = 1.0
BENCH = DATA_DIR / "rl_cache" / "bench" / "fdb_dev_v1.json"


def _lit(v, default):
    if v is None:
        return default
    if not isinstance(v, str):
        return v
    try:
        return ast.literal_eval(v)
    except Exception:  # noqa: BLE001
        return default


def cmd_bench(args):
    from hbf.common.schema import read_manifest
    sc = []
    for r in read_manifest(REPO / args.source):
        m = r.get("meta") or {}
        sc.append({"id": m.get("example_id") or r["item_id"], "domain": m.get("domain") or "unknown",
                   "title": m.get("signature") or r["item_id"], "difficulty": m.get("difficulty") or "unknown",
                   "dialogue": [{"user": r["text"], "user_annotated": r["text"], "ai": m.get("expected_intent") or ""}],
                   "disfluency_features": _lit(m.get("disfluency_features"), []),
                   "expected_tool_calls": r["reference"], "num_expected_calls": len(r["reference"]),
                   "state_rollback_test": bool(_lit(m.get("state_rollback_test"), False)), "latency_profile": "normal"})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"benchmark_name": f"hbf-{Path(args.source).stem}", "version": "r5", "generated_at": now(),
               "statistics": {"n": len(sc)}, "scenarios": sc}, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"[dev] {len(sc)} scenarios -> {out}")
    return 0


def price_of(state: str) -> float:
    return sum(PRICES.get(x, 0.0) for x in (state or "").replace("none", ""))


def tier(r) -> str:
    return r.get("severity") or "typical"


def rows_of(tag: str, dry: bool) -> dict:
    """(tier, item_id) -> {judge, rule, req, price, state}."""
    from hbf.evaluate.eval_agentic import fdb_verdicts, rows_root
    fv = fdb_verdicts(tag, dry)
    out = {}
    for f in sorted(rows_root(tag, dry).glob("fdb_*.jsonl")):
        for r in read_jsonl(f):
            out[(tier(r), r["item_id"])] = {"judge": fv.get((r["cond_tag"], r["item_id"])),
                                            "rule": bool(r["train_reward_correct"]), "req": r["n_requests"],
                                            "price": price_of(r["state"]), "state": r["state"],
                                            "cluster": r.get("example_id") or r["item_id"]}
    return out


def agg(rows: dict, tiers) -> dict | None:
    ks = [k for k in rows if k[0] in tiers]
    if not ks:
        return None
    js = [k for k in ks if rows[k]["judge"] is not None]
    n = len(ks)
    return {"n": n, "n_judged": len(js),
            "acc": 100 * sum(rows[k]["judge"] for k in js) / len(js) if js else None,
            "rule": 100 * sum(rows[k]["rule"] for k in ks) / n,
            "req": sum(rows[k]["req"] for k in ks) / n, "price": sum(rows[k]["price"] for k in ks) / n,
            "states": dict(collections.Counter(rows[k]["state"] for k in ks).most_common(6))}


def oracle(prefix: str, dry: bool, key: str = "judge") -> dict:
    """(tier, item) -> {judge: any fixed state passes, req/price of the cheapest passing (or none's 0)}."""
    from hbf.evaluate.eval_agentic import rows_root
    states = sorted({p.name.split("-fx")[-1] for p in rows_root("x", dry).parent.glob(f"rl-{prefix}-fx*")})
    per = {s: rows_of(f"{prefix}-fx{s}", dry) for s in states}
    keys = set().union(*[set(v) for v in per.values()]) if per else set()
    out = {}
    for k in keys:
        ok = [(price_of(s), len(s.replace("none", "")), s) for s in states if per[s].get(k, {}).get(key)]
        if ok:
            p, nreq, s = min(ok)
            out[k] = {"judge": True, "rule": True, "req": nreq, "price": p, "state": s}
        else:
            out[k] = {"judge": False, "rule": False, "req": 0, "price": 0.0, "state": "-"}
    return out, states, per


def clustered(a: dict, b: dict, keys: list, nb: int = 20000):
    """b - a judge accuracy (points), clusters = scenario (example_id): -> (diff, p, lo, hi)."""
    import numpy as np
    d = collections.defaultdict(float)
    for k in keys:  # cluster = the FDB scenario (example_id; on dev one item per scenario)
        d[b[k].get("cluster") or a[k].get("cluster") or k[1]] += int(b[k]["judge"]) - int(a[k]["judge"])
    x = np.array(list(d.values()))
    rng = np.random.default_rng(0)
    perm = (rng.choice([-1, 1], size=(nb, len(x))) * x).sum(1)
    pv = (np.sum(np.abs(perm) >= abs(x.sum()) - 1e-9) + 1) / (nb + 1)
    boot = x[rng.integers(0, len(x), size=(nb, len(x)))].sum(1) / len(keys) * 100
    return 100 * x.sum() / len(keys), float(pv), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def select(cands: list[tuple[str, dict]]) -> str | None:
    ok = [(t, s) for t, s in cands if s and s.get("acc") is not None]
    if not ok:
        return None
    best = max(s["acc"] for _, s in ok)
    band = [(t, s) for t, s in ok if s["acc"] >= best - SELECT_BAND - 1e-9]
    return min(band, key=lambda ts: (round(ts[1]["price"], 6), [t for t, _ in ok].index(ts[0])))[0]


def fmt(s):
    if not s:
        return "-"
    a = f"{s['acc']:.1f}" if s.get("acc") is not None else "n/j"
    return f"{a} ({s['req']:.2f} req, {s['price']:.3f})"


def cmd_table(args):
    tags = ([args.ref] if args.ref else []) + [t for t in args.tags if t != args.ref]
    R = {t: rows_of(t, args.dry) for t in tags}
    L = [f"# Round-5 reward: {args.title}, auto-generated ({now()})", "",
         "Written by `python -m hbf.evaluate.dev_r5 table`. Judge = gpt-oss-120b, FDB pass rule, fdb_dn view. Cells: judge "
         "accuracy % (requests per episode, price per episode; prices A .01, K .05, I .15). Atypical = mild + moderate + "
         "severe pooled; dev tiers are not compared. rule = train-reward "
         "accuracy. Differences: tag - ref on the same pooled atypical episodes, scenario-clustered.", "",
         "| policy | typical | atypical pooled | net (acc - 100 x price) | rule (atyp) | diff vs ref [95% CI], p | top states (atyp) |",
         "|---|---|---|---|---|---|---|"]
    rows_sel = []
    for t in tags:
        ty, at = agg(R[t], ("typical",)), agg(R[t], ATYP)
        rows_sel.append((t, at))
        diff = "-"
        if args.ref and t != args.ref and at:
            ks = [k for k in R[t] if k[0] in ATYP and R[t][k]["judge"] is not None
                  and R[args.ref].get(k, {}).get("judge") is not None]
            if ks:
                dd, p, lo, hi = clustered(R[args.ref], R[t], ks)
                diff = f"{dd:+.1f} [{lo:+.1f}, {hi:+.1f}], p {p:.3g} (n {len(ks)})"
        net = f"{at['acc'] - 100 * at['price']:.1f}" if at and at.get("acc") is not None else "-"
        L.append(f"| {t} | {fmt(ty)} | {fmt(at)} | {net} | {at['rule']:.1f} | {diff} | {at['states']} |" if at
                 else f"| {t} | {fmt(ty)} | - | - | - | - | - |")
    if args.fixed:
        orc, states, per = oracle(args.fixed, args.dry)
        L += ["", f"## Fixed request policies and oracle of `{args.fixed}`", "",
              "| policy | typical | atypical pooled | net |", "|---|---|---|---|"]
        for s in states:
            ty, at = agg(per[s], ("typical",)), agg(per[s], ATYP)
            L.append(f"| fixed {s} | {fmt(ty)} | {fmt(at)} | "
                     f"{(at['acc'] - 100 * at['price']):.1f} |" if at and at.get('acc') is not None
                     else f"| fixed {s} | {fmt(ty)} | {fmt(at)} | - |")
        ty, at = agg(orc, ("typical",)), agg(orc, ATYP)
        L.append(f"| oracle (cheapest passing fixed state) | {fmt(ty)} | {fmt(at)} | "
                 f"{(at['acc'] - 100 * at['price']):.1f} |" if at else "| oracle | - | - | - |")
        if args.ref and at:
            ks = [k for k in R[args.ref] if k[0] in ATYP and R[args.ref][k]["judge"] is not None and k in orc]
            dd, p, lo, hi = clustered(orc, R[args.ref], ks)
            L.append(f"\n{args.ref} - oracle (atypical pooled): {dd:+.1f} [{lo:+.1f}, {hi:+.1f}], p {p:.3g}")
            for t in tags:
                if t == args.ref:
                    continue
                ks = [k for k in R[t] if k[0] in ATYP and R[t][k]["judge"] is not None and k in orc]
                if ks:
                    dd, p, lo, hi = clustered(orc, R[t], ks)
                    L.append(f"{t} - oracle: {dd:+.1f} [{lo:+.1f}, {hi:+.1f}], p {p:.3g}")
            # oracle-gap anatomy for each tag: items the oracle passes and the tag fails, by the oracle's state
            L += ["", "Oracle-gap items (oracle passes, policy fails; atypical pooled), by the oracle's cheapest state "
                  "and whether the policy's served state contained the needed picture:", ""]
            for t in tags:
                c = collections.Counter()
                for k, o in orc.items():
                    if k[0] in ATYP and o["judge"] and R[t].get(k, {}).get("judge") is False:
                        c[(o["state"], "I" in o["state"] and "I" not in R[t][k]["state"])] += 1
                tot = sum(c.values())
                skip_i = sum(v for (s, sk), v in c.items() if sk)
                L.append(f"- {t}: {tot} gap items; oracle state needs I and the policy skipped I: {skip_i}; "
                         f"by oracle state {dict(sum((collections.Counter({s: v}) for (s, _), v in c.items()), collections.Counter()).most_common())}")
    if args.select:
        cands = [(t, a) for t, a in rows_sel if t in args.tags]
        sel = select(cands)
        L += ["", f"**Selection (pre-registered: max pooled atypical judge accuracy; within {SELECT_BAND} point -> lowest "
              f"price): {sel}**"]
    text = "\n".join(L) + "\n"
    if args.out:
        p = REPO / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    print(text)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "table"])
    ap.add_argument("--source", default="manifests/source/fdb_dev_v1.jsonl")
    ap.add_argument("--out")
    ap.add_argument("--ref")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--fixed")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--title", default="FDB dev results")
    args = ap.parse_args(argv)
    if args.cmd == "bench" and not args.out:
        args.out = str(BENCH)
    return {"bench": cmd_bench, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
