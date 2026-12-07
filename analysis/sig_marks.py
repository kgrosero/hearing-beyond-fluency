"""Significance marks for the paper: learned/trained minus each comparison row, pooled atypical,
paired, scenario/video/command-clustered sign-flip p (same helpers as the reports). * = p < .05.
    PYTHONPATH=. python analysis/sig_marks.py > results/tables/sig_marks.md
"""
import lit_compare as L
B = L.B
A = ("mild", "moderate", "severe")
L.set_clusters()
def ld(t, bed):
    return L.load(t, bed, "agentic" if bed in ("fdb", "ego4d") else "voicecmd")
def acc(d):
    ks = [k for k in d if k[0] in A]; return B.agg(d, ks)["acc"] if ks else float("nan")
def row(bed, a_tag, b_tag, label):
    a, b = ld(a_tag, bed), ld(b_tag, bed)
    if not a or not b:
        print(f"| {bed} | {label} | {a_tag} vs {b_tag} | MISSING |"); return
    print(f"| {bed} | {label} | {acc(b):.1f} vs {acc(a):.1f} | {B.paired(a, b, bed, A)} |")
print("| bed | comparison | B vs A | B - A |\n|---|---|---|---|")
# tab:picture: trained minus base at the same state; Ego4D trained = joint GRPO adapter (as in the table)
for s in ["none", "A", "I", "AI"]:
    row("fdb", f"agentic-baseft-fx{s}", f"r5test-fdbsft_s60-fx{s}", f"picture tbl trained-base {s}")
    row("fdb", f"agentic-baseft-fx{s}", f"agentic-q3-fx{s}", f"picture tbl qwen3-base {s}")
    row("ego4d", f"agentic-baseft-fx{s}", f"agentic-grpo-l0.02_v2-fx{s}", f"picture tbl trained(joint)-base {s}")
    row("ego4d", f"agentic-baseft-fx{s}", f"agentic-q3-fx{s}", f"picture tbl qwen3-base {s}")
    row("ego4d", f"agentic-baseft-fx{s}", f"agentic-grpo_r5ego4-fx{s}", f"(alt) r5 adapter-base {s}")
L_ = {"fdb": "r5test-fdbsft_s60", "ego4d": "agentic-grpo_r5ego4", "vsyn": "vcmd-test-v3g20", "vsap": "vcmd-sap-v3g20"}
COMP = {
 "fdb": ["agentic-baseft-fxAI", "agentic-q3", "agentic-q3-fxAI", "agentic-casc-fxAI", "agentic-sft_v3nr", "agentic-sft_v3c", "r5test-fdbsft_s60-fxAI"],
 "ego4d": ["agentic-baseft-fxAI", "agentic-q3-fxAI", "agentic-q3", "agentic-sft_ego4", "agentic-grpo_r5ego4-fxI", "agentic-grpo_r5ego4-fxAI"],
 "vsyn": ["vcmd-test-base-fxAI", "vcmd-test-sft", "vcmd-test-v3g20-fxAI"],
 "vsap": ["vcmd-sap-base-fxAI", "vcmd-sap-sft", "vcmd-sap-v3g20-fxAI"],
}
# the paper uses the RELEASED corrector (h2t = Llama-3.1-8B-ft-SAP-Hypo5) instead of the zero-shot Judge-Editor
LIT = {b: ["sapc", "je", "h2t", "sapc7b", "je7b", "h2t7b"] for b in ("fdb", "ego4d", "vsyn", "vsap")}
for bed, lt in L_.items():
    for c in COMP[bed]:
        row(bed, c, lt, f"learned - {c}")
    for p in LIT[bed]:
        for s in ["none", "I"] + (["AI"] if bed == "fdb" else []):
            row(bed, f"lit-{p}-{bed}-fx{s}", lt, f"learned - lit {p} {s}")
    ex = {"fdb": "lit-polAje-fdb-grpo_v3c", "ego4d": "lit-polAje-ego4d-grpo_r5ego4", "vsyn": "lit-polAje-vsyn-v3g20", "vsap": "lit-polAje-vsap-v3g20"}[bed]
    row(bed, lt, ex, "JE-as-A - learned")
    exh = {"fdb": "lit-polAh2t-fdb-fdbsft_s60", "ego4d": "lit-polAh2t-ego4d-grpo_r5ego4", "vsyn": "lit-polAh2t-vsyn-v3g20", "vsap": "lit-polAh2t-vsap-v3g20"}[bed]
    row(bed, lt, exh, "H2T-as-A - learned")
