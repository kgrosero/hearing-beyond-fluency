"""Paired comparison of agentic policies (item-level judge verdicts), exact McNemar per bed x tier and pooled atypical.
Round 5: rows of one FDB scenario (example_id; 100 recordings = 79 scenarios) or one Ego4D video are
dependent, so every line also gives a CLUSTERED test: sign-flip permutation over the per-cluster sums of (policy - base)
and a cluster-bootstrap 95% CI of the difference (20,000 draws, seed 0). Report the clustered p-value and CI.

    python analysis/paired_agentic.py --base agentic-sft_v2 --tags agentic-grpo-l0.05_v2 agentic-grpo-l0.02_v2
Same item filters as hbf.evaluate.eval_agentic.policy_scores (FDB: judged rows; Ego4D: v_judge present, review != reject).
"""
import argparse
import collections

from scipy.stats import binomtest

from hbf.common.io_utils import read_jsonl
from hbf.evaluate.eval_agentic import fdb_verdicts, rows_root, scores_root, tier_of

TIERS = ["typical", "mild", "moderate", "severe"]


def verdicts(tag):
    from hbf.envs.ego4d_run import review_status
    out = collections.defaultdict(dict)   # (bed, tier) -> item -> (correct, n_requests)
    fv = fdb_verdicts(tag, False)
    for f in sorted(rows_root(tag, False).glob("fdb_*.jsonl")):
        for r in read_jsonl(f):
            j = fv.get((r["cond_tag"], r["item_id"]))
            if j is not None:
                out[("fdb", tier_of(r))][r["item_id"]] = (bool(j), r["n_requests"])
                CLUSTER[("fdb", r["item_id"])] = r.get("example_id") or r["item_id"].rsplit("_", 1)[0]
    rev = review_status()
    for r in read_jsonl(scores_root(tag, False) / "ego4d_scored.jsonl"):
        if r.get("v_judge") is None or "reject" in (rev.get(r["item_id"]), rev.get(r["item_id"].replace("ego4d_cmd-", ""))):
            continue
        out[("ego4d", tier_of(r))][r["item_id"]] = (bool(r["v_judge"]), r["n_requests"])
        CLUSTER[("ego4d", r["item_id"])] = r.get("video_uid") or r["item_id"]
    return out


CLUSTER: dict = {}   # (bed, item_id) -> scenario (FDB example_id) or video (Ego4D)


def clustered(a, b, keys, bed, nb=20000):
    """-> (n_clusters, permutation p, CI low, CI high) of the accuracy difference b - a in points."""
    import numpy as np
    d = collections.defaultdict(float)
    for k in keys:
        item = k[1] if isinstance(k, tuple) else k
        d[CLUSTER.get((bed, item), item)] += int(b[k][0]) - int(a[k][0])
    x = np.array(list(d.values()))
    rng = np.random.default_rng(0)
    perm = (rng.choice([-1, 1], size=(nb, len(x))) * x).sum(1)
    pv = (np.sum(np.abs(perm) >= abs(x.sum()) - 1e-9) + 1) / (nb + 1)
    boot = x[rng.integers(0, len(x), size=(nb, len(x)))].sum(1) / len(keys) * 100
    return len(x), float(pv), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def mcnemar(a, b, keys):
    b01 = sum(1 for k in keys if not a[k][0] and b[k][0])
    b10 = sum(1 for k in keys if a[k][0] and not b[k][0])
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return b01, b10, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args()
    base = verdicts(a.base)
    print("| policy | bed | tier | n | base % (req) | policy % (req) | diff | wins / losses | McNemar p | clusters | "
          "clustered p | 95% CI of diff |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tag in a.tags:
        pol = verdicts(tag)
        for bed in ("fdb", "ego4d"):
            pooled_a, pooled_b, pooled_k = {}, {}, []
            for t in TIERS + ["atypical pooled"]:
                if t == "atypical pooled":
                    A, B, keys = pooled_a, pooled_b, pooled_k
                else:
                    A, B = base.get((bed, t), {}), pol.get((bed, t), {})
                    keys = sorted(set(A) & set(B))
                    if t != "typical":
                        pooled_a.update({(t, k): A[k] for k in keys})
                        pooled_b.update({(t, k): B[k] for k in keys})
                        pooled_k += [(t, k) for k in keys]
                if not keys:
                    continue
                n = len(keys)
                acc = lambda D: 100 * sum(D[k][0] for k in keys) / n
                req = lambda D: sum(D[k][1] for k in keys) / n
                w, l, p = mcnemar(A, B, keys)
                nc, cp, lo, hi = clustered(A, B, keys, bed)
                print(f"| {tag} | {bed} | {t} | {n} | {acc(A):.1f} ({req(A):.2f}) | {acc(B):.1f} ({req(B):.2f}) | "
                      f"{acc(B) - acc(A):+.1f} | {w} / {l} | {p:.3g} | {nc} | {cp:.3g} | [{lo:+.1f}, {hi:+.1f}] |")


if __name__ == "__main__":
    main()
