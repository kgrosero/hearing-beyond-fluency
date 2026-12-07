"""Accuracy vs requests of trained request policies (evaluation rows + judge verdicts), per tier and pooled
over the 3 atypical tiers, next to the fixed-state baselines (hbf.evaluate.baselines --source rl-fixed).

    python -m hbf.evaluate.policy_table --tags sft grpo-l0.1 [--version v3] [--out results/raw/rl-baselines/policies_v3.json]

Rows: results/raw/rl-<tag>/<cond_tag>.jsonl. Judge verdicts: $DATA_DIR/rl_scores/<tag>/
openaudiobench_rl-<tag>_<condition>_<severity>_<vc_model>_<version>.items.jsonl (scored with --tag-suffix _<version>).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hbf.common.io_utils import DATA_DIR, REPO, now, read_jsonl
from hbf.evaluate.baselines import TYPICAL, tiers


def table(tag: str, version: str) -> dict:
    groups = dict(tiers(version))
    groups["vc_typical"] = TYPICAL.replace("_v2", f"_{version}")
    out, pooled = {}, []
    for name, ct in groups.items():
        p = REPO / "results/raw" / f"rl-{tag}" / f"{ct}.jsonl"
        rows = read_jsonl(p)
        if not rows:
            continue
        vt = "_".join(x for x in (rows[0]["condition"], rows[0]["severity"], rows[0]["vc_model"]) if x)
        items = DATA_DIR / "rl_scores" / tag / f"openaudiobench_rl-{tag}_{vt}_{version}.items.jsonl"
        ver = {r["item_id"]: r["verdict"] for r in read_jsonl(items)}
        recs = [{"judge": ver.get(r["item_id"]), "em": bool(r["em"]), "req": r["n_requests"], "state": r["state"],
                 "error": r.get("error")} for r in rows]
        out[name] = summarize(recs)
        if name != "vc_typical":
            pooled += recs
    if pooled:
        out["pooled"] = summarize(pooled)
    return out


def summarize(recs: list) -> dict:
    n = len(recs)
    judged = [r for r in recs if r["judge"] is not None]
    st = {}
    for r in recs:
        st[r["state"]] = st.get(r["state"], 0) + 1
    return {"n": n, "n_judged": len(judged),
            "judge": 100 * sum(bool(r["judge"]) for r in judged) / len(judged) if judged else None,
            "em": 100 * sum(r["em"] for r in recs) / n, "req": sum(r["req"] for r in recs) / n,
            "frac_any_request": sum(r["req"] > 0 for r in recs) / n,
            "errors": sum(bool(r["error"]) for r in recs), "states": dict(sorted(st.items(), key=lambda x: -x[1]))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--version", default="v3")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    res = {"computed_at": now(), "version": args.version, "policies": {}}
    order = ["vc_typical", "mild", "moderate", "severe", "pooled"]
    print("| policy | " + " | ".join(order) + " |")
    print("|---|" + "---|" * len(order))
    for tag in args.tags:
        t = table(tag, args.version)
        res["policies"][tag] = t
        cells = []
        for g in order:
            s = t.get(g)
            cells.append("–" if s is None else
                         f"{s['judge']:.1f} / EM {s['em']:.1f} ({s['req']:.2f})" if s["judge"] is not None else
                         f"EM {s['em']:.1f} ({s['req']:.2f})")
        print(f"| {tag} | " + " | ".join(cells) + " |")
    out = Path(args.out or REPO / "results/raw/rl-baselines" / f"policies_{args.version}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
