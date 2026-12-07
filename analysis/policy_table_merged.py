"""Merged request-policy table (tab:fdb-policy + tab:ego-policy -> one table, four test beds, columns Acc.
and Req. per bed, no Price / Delta). Pooled atypical accuracy (mild + moderate + severe) and requests per atypical
episode; star = GRPO learned policy minus the row differs (paired over the same episodes, clustered: FDB scenario, Ego4D
video, VoiceCmd scenario / SAP command): paired t-test on per-cluster differences (the paper's test, as
a per-state table) with the clustered sign-flip p and cluster-bootstrap CI next to it (analysis/baselines_round5.paired).
    PYTHONPATH=. python analysis/policy_table_merged.py > results/tables/policy_table_merged.md
Prints numbers only.
"""
import collections
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import lit_compare as LC  # noqa: E402
import paired_agentic as PA  # noqa: E402

B = LC.B
ATYP = ("mild", "moderate", "severe")
BEDS = ["fdb", "ego4d", "vsyn", "vsap"]
ROWS = [  # (label, {bed: tag}) ; learned policy last
    ("Qwen2.5-Omni-7B base, always TI", {"fdb": "agentic-baseft-fxAI", "ego4d": "agentic-baseft-fxAI",
                                         "vsyn": "vcmd-test-base-fxAI", "vsap": "vcmd-sap-base-fxAI"}),
    ("Qwen3-Omni-30B, prompted menu", {"fdb": "agentic-q3", "ego4d": "agentic-q3", "vsyn": "zs-q3-vsyn", "vsap": "zs-q3-vsap"}),
    ("Qwen3-Omni-30B, always TI", {"fdb": "agentic-q3-fxAI", "ego4d": "agentic-q3-fxAI", "vsyn": "zs-q3-vsyn-fxAI",
                                   "vsap": "zs-q3-vsap-fxAI"}),
    ("Cascade (Whisper -> 27B), always TI", {"fdb": "agentic-casc-fxAI", "ego4d": "zs-casc-ego4d-fxAI",
                                             "vsyn": "zs-casc-vsyn-fxAI", "vsap": "zs-casc-vsap-fxAI"}),
    ("Trained, SFT without request turns", {"fdb": "agentic-sft_v3nr", "ego4d": "agentic-sft_ego4nr",
                                            "vsyn": "vcmd-test-sftnr", "vsap": "vcmd-sap-sftnr"}),
    ("Trained, SFT policy", {"fdb": "agentic-sft_v3c", "ego4d": "agentic-sft_ego4", "vsyn": "vcmd-test-sft",
                             "vsap": "vcmd-sap-sft"}),
    ("Trained, always picture", {"fdb": "r5test-fdbsft_s60-fxI", "ego4d": "agentic-grpo_r5ego4-fxI",
                                 "vsyn": "vcmd-test-v3g20-fxI", "vsap": "vcmd-sap-v3g20-fxI"}),
    ("Trained, always TI", {"fdb": "r5test-fdbsft_s60-fxAI", "ego4d": "agentic-grpo_r5ego4-fxAI",
                            "vsyn": "vcmd-test-v3g20-fxAI", "vsap": "vcmd-sap-v3g20-fxAI"}),
    ("GRPO learned policy", {"fdb": "r5test-fdbsft_s60", "ego4d": "agentic-grpo_r5ego4", "vsyn": "vcmd-test-v3g20",
                             "vsap": "vcmd-sap-v3g20"}),
]


def load(tag, bed):
    try:
        return LC.load(tag, bed, "agentic" if bed in ("fdb", "ego4d") else "voicecmd") or {}
    except Exception:  # noqa: BLE001  (missing tag)
        return {}


def ttest(a, b, bed):
    keys = sorted(k for k in set(a) & set(b) if k[0] in ATYP)
    cl = collections.defaultdict(float)
    for k in keys:
        cl[PA.CLUSTER.get((bed, k[1]), k[1])] += int(b[k]["ok"]) - int(a[k]["ok"])
    x = np.array(list(cl.values()))
    return float(stats.ttest_1samp(x, 0.0).pvalue) if np.any(x != x[0]) else (1.0 if x[0] == 0 else 0.0)


def main():
    LC.set_clusters()
    learned = {bed: load(ROWS[-1][1][bed], bed) for bed in BEDS}
    head = "| row | " + " | ".join(f"{b} acc | {b} req" for b in BEDS) + " |"
    out = [head, "|---|" + "---|" * (2 * len(BEDS))]
    tests = []
    for label, tags in ROWS:
        cells = []
        for bed in BEDS:
            d = load(tags[bed], bed)
            ks = sorted(B.keys_of(d, ATYP)) if d else []
            if not ks:
                cells += ["MISSING", "-"]
                continue
            a = B.agg(d, ks)
            star = ""
            if label != ROWS[-1][0]:
                tp = ttest(d, learned[bed], bed)
                star = "*" if tp < .05 else ""
                tests.append(f"| {bed} | GRPO - {label} (`{tags[bed]}`) | {B.paired(d, learned[bed], bed, ATYP)} | t p {tp:.3g} |")
            cells += [f"{a['acc']:.1f}{star}", f"{a['req']:.2f}"]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    print("Pooled atypical accuracy % and requests per atypical episode; * = GRPO minus row, paired t-test over clusters "
          "p < .05.\n")
    print("\n".join(out))
    print("\n| bed | comparison | GRPO - row [95% CI], sign-flip p (wins/losses, n, clusters) | t-test |\n|---|---|---|---|")
    print("\n".join(tests))


if __name__ == "__main__":
    main()
