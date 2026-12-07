import sys, collections
from math import comb
sys.path[:0] = ["analysis", "."]
import policy_table_merged as P
P.LC.set_clusters()
import paired_agentic as PA
def mcn(a, b):
    ks = set(a) & set(b); n01 = sum(1 for k in ks if a[k] and not b[k]); n10 = sum(1 for k in ks if b[k] and not a[k]); n = n01 + n10
    return n01, n10, (1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)), len(ks)
ROWS = {"ego4d": [("Qwen3-Omni-30B", "agentic-q3-fxnone"), ("Whisper->27B", "zs-casc-ego4d-fxnone"), ("Qwen2.5-Omni-7B", "agentic-baseft-fxnone")],
        "vsyn": [("Qwen3-Omni-30B", "zs-q3-vsyn-fxnone"), ("Whisper->27B", "zs-casc-vsyn-fxnone"), ("Qwen2.5-Omni-7B", "vcmd-test-base-fxnone")],
        "vsap": [("Qwen3-Omni-30B", "zs-q3-vsap-fxnone"), ("Whisper->27B", "zs-casc-vsap-fxnone"), ("Qwen2.5-Omni-7B", "vcmd-sap-base-fxnone")]}
for bed, rows in ROWS.items():
    print(f"\n### {bed}\n| system | typical | mild | moderate | severe |\n|---|---|---|---|---|")
    for lab, tag in rows:
        d = P.load(tag, bed)
        tiers = collections.defaultdict(dict)
        for k, r in d.items():
            item = PA.CLUSTER.get((bed, k[1]), k[1]) if bed == "vsap" else k[1]
            tiers[k[0]][item] = bool(r["ok"])
        typ = "clear" if "clear" in tiers else "typical"
        cells = [f"{100*sum(tiers[typ].values())/len(tiers[typ]):.1f} (n {len(tiers[typ])})"]
        for t in ("mild", "moderate", "severe"):
            n01, n10, p, n = mcn(tiers[typ], tiers[t])
            cells.append(f"{100*sum(tiers[t].values())/len(tiers[t]):.1f} ({n01}/{n10}, p={p:.2g}, pairs {n})")
        print(f"| {lab} (`{tag}`) | " + " | ".join(cells) + " |")
