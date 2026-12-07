"""Paper Figure fig:cost (accuracy against requests per episode; one row: FDB-v3, Ego4D, VoiceCmd SAP-Cmd).
Reads the per-episode rows under results/ through the loaders in analysis/ (baselines_round5, lit_compare).
CPU only, ~10 s. Run from the repo root:

    # the paper figure -> results/figures/cost_curve_v4_row_nolit.{pdf,png,json}
    PYTHONPATH=. python analysis/cost_curve.py --row --no-lit --out results/figures/cost_curve_v4_row_nolit
    # + high-resolution PNG (6.3 in wide at 1200 dpi = 7560 px)
    PYTHONPATH=. python analysis/cost_curve.py --row --no-lit --out results/figures/cost_curve_v4_row_nolit --dpi 1200

Aesthetics: STYLE (colour / marker / size per role), FS (label pt), _OROW (hand-placed label offsets in points,
keyed by panel and label text), ROW_SHORT / _ALIAS (label names), ROW_TITLE (panel titles), legend in plot_row().
Names in the figure: learned policy = "GRPO", zero-shot Qwen3-Omni-30B = "Qwen3-Omni",
Whisper-large-v3 -> Qwen3.8-27B = "Cascade" (both at TI = always transcript + picture, x = 2).

Further notes:
Accuracy-cost figure on the TEST SETS v4 with the final policies and the literature pipelines (paper fig:cost).
Env agent (matplotlib), CPU only, ~10 s.

    PYTHONPATH=. python analysis/cost_curve.py [--vcmd sap|syn|none] [--out results/figures/cost_curve_v4]
                                               [--paper-copy <copy.pdf>] [--nok]

--nok: the K-free version for the cut paper (bed_spec_nok): fixed states none / A / I / AI and oracles over them only,
FDB learned policy = GRPO v3c (no round-5 FDB policy), SFT as the only earlier policy, Qwen3-Omni always-AI + menu;
writes results/figures/cost_curve_v4_nok.*. The default output is unchanged.
--row: K-free, one row x three beds (FDB, Ego4D, SAP-Cmd), x = requests only, no oracle points, plus a dashed line at the
learned policy's accuracy on the control tier (FDB / Ego4D typical-to-typical VC, SAP-Cmd real clear speech); 6.3 in
wide for a figure* at \textwidth; writes results/figures/cost_curve_v4_row.*.

Rows: FDB-v3 photo-v2 test (audio v4), Ego4D test v4, VoiceCmd SAP-Cmd real test (or the synthetic test with
--vcmd syn); columns: x = requests per episode, x = price per episode (A 0.01, K 0.05, I 0.15); y = pooled atypical
accuracy (mild + moderate + severe) with a cluster-bootstrap 95% CI (20,000 draws, seed 0; FDB clusters = scenario,
Ego4D = video_uid, VoiceCmd = scenario / SAP command), drawn on the key points only (all CIs are in the .json).

Every number is recomputed from the per-episode rows with the loaders that produced the paper's tables:
  * old tags on v4 (GRPO v3c, SFT v3c / ego4, joint GRPO, base first-turn, Qwen3-Omni, Whisper cascade):
    results/raw (or the optional merged rows lit_compare.V4ROWS) via analysis/lit_compare.load;
  * v4-native tags (FDB final r5test-r5b_shape-s20 [+ -fx*], Ego4D agentic-grpo_r5ego4 [+ -fx*] and the inject variant,
    literature lit-*): their judged rows via analysis/baselines_round5.load (fdb_dn view / Ego4D v_judge);
  * VoiceCmd: graded rows results/raw/rl-<tag>/voicecmd_*.jsonl (lit_compare.load, kind voicecmd).
Oracle = per item the cheapest passing fixed state (baselines_round5.oracle). Literature pipelines (configs/rl/
lit_compare.yaml) make no request (none) or always request the picture (+I: 1 request, price 0.15).
Writes <out>.png/.pdf, <out>.json (every plotted point: acc, CI, req, price, n) and the paper copy of the pdf.
Drawn at its printed size (5.8 in = 0.92 x 16 cm text width; point labels 7 pt). Point labels use the hand-tuned
offsets in OVR (tuned for the default --vcmd sap layout); any label without one is placed greedily (place_labels), so
--vcmd syn / none work but their labels have not been checked by eye.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]   # analysis/ -> repo root
sys.path[:0] = [str(_REPO), str(_REPO / "analysis")]
import baselines_round5 as B  # noqa: E402
import lit_compare as LC  # noqa: E402

from hbf.common.io_utils import REPO  # noqa: E402

ATYP = ("mild", "moderate", "severe")
NBOOT, SEED = 20000, 0
# round5b_plot palette + a literature colour (Okabe-Ito reddish purple) and a light blue for the earlier learned systems
BLUE, LBLUE, ORANGE, GRAY, PURPLE, INK, INK2 = "#257de0", "#8cbcf0", "#f47230", "#8a8a8a", "#b0569a", "#191919", "#555555"
S8 = ["none", "A", "I", "K", "AI", "AK", "IK", "AIK"]
LIT = [("SAPC 27B", "lit-sapc"), ("JE 27B", "lit-je"), ("SAPC 7B", "lit-sapc7b"), ("JE 7B", "lit-je7b")]


def bed_spec(bed: str):
    """-> (title, kind, [point spec]); a point spec = (key, role, label, loader) with loader() -> rows dict."""
    ag = lambda t, b=bed: (lambda: LC.load(t, b, "agentic"))  # noqa: E731
    vc = lambda t, b=bed: (lambda: LC.load(t, b, "voicecmd"))  # noqa: E731

    def fixed(prefix, states, role, labelled, kind_loader):
        return [(f"{prefix}-fx{s}", role, s if labelled else None, kind_loader(f"{prefix}-fx{s}")) for s in states]

    def oracle(prefix, states, kind_loader):
        def f():
            fx = {s: kind_loader(f"{prefix}-fx{s}")() for s in states}
            return B.oracle({s: d for s, d in fx.items() if d})
        return f

    def lit(suffix, kind_loader):
        return [(f"{p}-{suffix}-fx{st}", "lit", f"{lab}{' +I' if st == 'I' else ''}", kind_loader(f"{p}-{suffix}-fx{st}"))
                for lab, p in LIT for st in ("none", "I")]

    if NOK:
        title, pts = bed_spec_nok(bed, ag, vc, fixed, oracle, lit)
        if ROW:   # the one-row figure has no oracle points
            pts = [p for p in pts if not p[1].endswith("oracle")]
        if NOLIT:
            pts = [p for p in pts if p[1] != "lit"]
            if ROW:   # paper figure: no SFT star, no Qwen3 menu; label the base model's fixed states
                pts = [p for p in pts if p[1] != "learned2" and p[2] != "Qwen3 menu"]
                pts = [(k, r, k.rsplit("-fx", 1)[1] if r == "base_fx" and lab is None else lab, ld)
                       for k, r, lab, ld in pts]
                # the paper calls the transcript request T: A -> T, AI -> TI in labels
                pts = [(k, r, {"A": "T", "AI": "TI", "Qwen3 AI": "Qwen3 TI", "cascade AI": "cascade TI"}.get(lab, lab), ld)
                       for k, r, lab, ld in pts]
                # the learned policy is called GRPO in the figure
                pts = [(k, r, "GRPO" if lab == "learned" else lab, ld) for k, r, lab, ld in pts]
        return title, pts
    if bed == "fdb":
        fin, v3c = "r5test-r5b_shape-s20", "agentic-grpo_v3c"
        v3s = ["none", "A", "I", "AI", "AK", "AIK"]
        base_s = ["none", "A", "I", "K", "AI", "AK", "AIK"]
        pts = [(fin, "final", "final policy", ag(fin)),
               *fixed(fin, S8, "final_fx", True, ag),
               (f"{fin}|oracle", "final_oracle", "oracle", oracle(fin, S8, ag)),
               (v3c, "learned2", "GRPO v3c", ag(v3c)),
               *fixed(v3c, v3s, "learned2_fx", False, ag),
               (f"{v3c}|oracle", "learned2_oracle", "v3c oracle", oracle(v3c, v3s, ag)),
               ("agentic-sft_v3c", "learned2", "SFT", ag("agentic-sft_v3c")),
               *fixed("agentic-baseft", base_s, "base_fx", False, ag),
               ("agentic-baseft|oracle", "base_oracle", "base oracle", oracle("agentic-baseft", base_s, ag)),
               *fixed("agentic-q3", ["none", "A", "I", "AI", "AK", "AIK"], "zs_fx", False, ag),
               ("agentic-q3-fxAI", "zs", "Qwen3 AI", ag("agentic-q3-fxAI")),
               ("agentic-q3", "zs", "Qwen3 menu", ag("agentic-q3")),
               ("agentic-casc-fxAI", "zs", "Whisper casc. AI", ag("agentic-casc-fxAI")),
               *lit("fdb", ag)]
        return "FDB-v3 test (audio v4)", pts
    if bed == "ego4d":
        fin = "agentic-grpo_r5ego4"
        es = ["none", "A", "I", "AI", "AK", "IK", "AIK"]
        pts = [(fin, "final", "final policy", ag(fin)),
               *fixed(fin, S8, "final_fx", True, ag),
               (f"{fin}|oracle", "final_oracle", "oracle", oracle(fin, S8, ag)),
               ("agentic-sft_ego4", "learned2", "SFT", ag("agentic-sft_ego4")),
               ("agentic-grpo-l0.02_v2", "learned2", "joint GRPO", ag("agentic-grpo-l0.02_v2")),
               ("agentic-grpo_r5ego4inj", "learned2", "inject", ag("agentic-grpo_r5ego4inj")),
               *fixed("agentic-baseft", es, "base_fx", False, ag),
               ("agentic-baseft|oracle", "base_oracle", "base oracle", oracle("agentic-baseft", es, ag)),
               *fixed("agentic-q3", es, "zs_fx", False, ag),
               ("agentic-q3-fxAIK", "zs", "Qwen3 AIK", ag("agentic-q3-fxAIK")),
               ("agentic-q3", "zs", "Qwen3 menu", ag("agentic-q3")),
               *lit("ego4d", ag)]
        return "Ego4D test v4", pts
    pre, sft, base = (("vcmd-sap-v3g20", "vcmd-sap-sft", "vcmd-sap-base") if bed == "vsap" else
                      ("vcmd-test-v3g20", "vcmd-test-sft", "vcmd-test-base"))
    pts = [(pre, "final", "final policy", vc(pre)),
           *fixed(pre, S8, "final_fx", True, vc),
           (f"{pre}|oracle", "final_oracle", "oracle", oracle(pre, S8, vc)),
           (sft, "learned2", "SFT", vc(sft)),
           *fixed(base, S8, "base_fx", False, vc),
           (f"{base}|oracle", "base_oracle", "base oracle", oracle(base, S8, vc)),
           *lit(bed, vc)]
    return ("VoiceCmd SAP-Cmd test (real speech)" if bed == "vsap" else "VoiceCmd synthetic test"), pts


NOK = False      # --nok: the K-free paper version (set in main)
NOLIT = False    # --no-lit (2026-12-01, user: literature pipelines out of the paper): drop the purple points
ROW = False      # --row: one row x three beds, requests only, no oracles, typical-speech reference line (implies NOK)
S4 = ["none", "A", "I", "AI"]


def bed_spec_nok(bed, ag, vc, fixed, oracle, lit):
    """K-free version (--nok; the confirm tool K is not in the paper): fixed states none / A / I / AI only and every
    oracle over those 4 states; FDB learned policy = r5test-fdbsft_s60 (shared reward; was GRPO v3c until 2026-12-06); earlier policies = SFT only;
    zero-shot Qwen3-Omni = always-AI and the prompted menu (no other fixed states)."""
    if bed == "fdb":
        fin = "r5test-fdbsft_s60"   # FDB policy = SFT v3c -> GRPO with the shared reward, step 60
        pts = [(fin, "final", "learned", ag(fin)), *fixed(fin, S4, "final_fx", True, ag),
               (f"{fin}|oracle4", "final_oracle", "oracle", oracle(fin, S4, ag)),
               ("agentic-sft_v3c", "learned2", "SFT", ag("agentic-sft_v3c")),
               *fixed("agentic-baseft", S4, "base_fx", False, ag),
               ("agentic-baseft|oracle4", "base_oracle", "base oracle", oracle("agentic-baseft", S4, ag)),
               ("agentic-q3-fxAI", "zs", "Qwen3 AI", ag("agentic-q3-fxAI")),
               ("agentic-q3", "zs", "Qwen3 menu", ag("agentic-q3")),
               ("agentic-casc-fxAI", "zs", "cascade AI", ag("agentic-casc-fxAI")),
               *lit("fdb", ag)]
        return "FDB-v3 test (audio v4)", pts
    if bed == "ego4d":
        fin = "agentic-grpo_r5ego4"
        pts = [(fin, "final", "learned", ag(fin)), *fixed(fin, S4, "final_fx", True, ag),
               (f"{fin}|oracle4", "final_oracle", "oracle", oracle(fin, S4, ag)),
               ("agentic-sft_ego4", "learned2", "SFT", ag("agentic-sft_ego4")),
               *fixed("agentic-baseft", S4, "base_fx", False, ag),
               ("agentic-baseft|oracle4", "base_oracle", "base oracle", oracle("agentic-baseft", S4, ag)),
               ("agentic-q3-fxAI", "zs", "Qwen3 AI", ag("agentic-q3-fxAI")),
               ("agentic-q3", "zs", "Qwen3 menu", ag("agentic-q3")),
               ("zs-casc-ego4d-fxAI", "zs", "cascade AI", ag("zs-casc-ego4d-fxAI")),
               *lit("ego4d", ag)]
        return "Ego4D test v4", pts
    pre, sft, base = (("vcmd-sap-v3g20", "vcmd-sap-sft", "vcmd-sap-base") if bed == "vsap" else
                      ("vcmd-test-v3g20", "vcmd-test-sft", "vcmd-test-base"))
    pts = [(pre, "final", "learned", vc(pre)), *fixed(pre, S4, "final_fx", True, vc),
           (f"{pre}|oracle4", "final_oracle", "oracle", oracle(pre, S4, vc)),
           (sft, "learned2", "SFT", vc(sft)),
           *fixed(base, S4, "base_fx", False, vc),
           (f"{base}|oracle4", "base_oracle", "base oracle", oracle(base, S4, vc)),
           # zero-shot always-TI: Qwen3-Omni, cascade
           (f"zs-q3-{bed}-fxAI", "zs", "Qwen3 AI", vc(f"zs-q3-{bed}-fxAI")),
           (f"zs-casc-{bed}-fxAI", "zs", "cascade AI", vc(f"zs-casc-{bed}-fxAI")),
           *lit(bed, vc)]
    return ("VoiceCmd SAP-Cmd test (real speech)" if bed == "vsap" else "VoiceCmd synthetic test"), pts


def compute(bed: str) -> dict:
    title, pts = bed_spec(bed)
    out = {}
    for key, role, label, loader in pts:
        d = loader()
        ks = sorted(B.keys_of(d, ATYP))   # sorted: oracle dicts come from a set, and the bootstrap depends on cluster order
        if not ks:
            print(f"[cost_curve_v4] {bed}: no rows for {key}, skipped")
            continue
        a = B.agg(d, ks)
        lo, hi = LC.boot_ci(d, ks, bed, NBOOT, SEED)
        out[key] = {"role": role, "label": label, "acc": a["acc"], "lo": lo, "hi": hi, "req": a["req"],
                    "price": a["price"], "n": a["n"]}
        if role == "final" and ROW:   # the control tier of the learned policy (typical-to-typical VC; SAP-Cmd: real clear speech)
            tier = "clear" if bed == "vsap" else "typical"
            kt = sorted(B.keys_of(d, [tier]))
            if kt:
                at = B.agg(d, kt)
                typ = {"tag": key, "tier": tier, "acc": at["acc"], "req": at["req"], "price": at["price"], "n": at["n"]}
    return {"title": title, "points": out, **({"typical": typ} if "typ" in locals() else {})}


# role -> (colour, marker, size, hollow, CI, z, label priority)
STYLE = {"final": (BLUE, "*", 200, False, True, 6, 0), "final_fx": (BLUE, "o", 22, False, False, 4, 6),
         "final_oracle": (BLUE, "^", 60, False, True, 5, 1), "learned2": (LBLUE, "*", 95, False, False, 5, 2),
         "learned2_fx": (LBLUE, "o", 9, False, False, 3, 9), "learned2_oracle": (LBLUE, "^", 40, False, False, 4, 3),
         "base_fx": (ORANGE, "s", 13, False, False, 3, 9), "base_oracle": (ORANGE, "^", 40, False, False, 4, 4),
         "zs_fx": (GRAY, "o", 8, False, False, 2, 9), "zs": (GRAY, "D", 24, False, False, 4, 4),
         "lit": (PURPLE, None, 40, None, False, 5, 5)}
FS = 7          # point-label font size (pt); the figure is drawn at its printed size (0.92 x 16 cm = 5.8 in)
# manual label offsets (points; dx > 0 = left-aligned text to the right) where the greedy placement is ambiguous,
# keyed (bed, x axis, label text after merging)
_O = {
    ("fdb", "req"): {"final policy": (-9, 1), "GRPO v3c": (4, 7), "SFT": (5, -3), "I": (4, -1), "27B +I": (-6, -1),
                     "base oracle": (0, -6), "none": (5, 1), "27B": (5, -2), "Qwen3 menu": (3, -5), "A, K": (5, 0),
                     "7B +I": (6, 0), "7B": (6, 0), "AK": (5, 0), "AIK": (0, 6), "oracle": (6, 4), "v3c oracle": (6, -3),
                     "AI": (5, 3), "IK": (5, -1.5), "Whisper casc. AI": (6, -4.5), "Qwen3 AI": (5, -2)},
    ("fdb", "price"): {"final policy": (0, 9), "GRPO v3c": (-6, 0), "SFT": (5, -2), "oracle": (6, 3),
                       "v3c oracle": (6, -3), "base oracle": (5, 0), "none": (5, 1), "A": (-4, 0), "K": (-4, 0),
                       "AK": (5, 0), "Qwen3 menu": (6, 2), "27B": (3, -6), "7B": (5, -5), "AI": (5, 2),
                       "Whisper casc. AI": (6, 0), "Qwen3 AI": (6, -1), "I": (-4, 1), "27B +I": (-6, -5),
                       "7B +I": (-5, 0), "IK": (-3, 5), "AIK": (3, 6)},
    ("ego4d", "req"): {"final policy": (0, 12), "inject": (-8, -3), "SFT": (4, -7), "joint GRPO": (5, 3), "I": (5, -2),
                       "base oracle": (5, 0), "none": (0, 6), "27B": (5, -1), "7B": (5, 0), "Qwen3 menu": (22, -5),
                       "A": (5, 0), "K": (-5, 0), "7B +I": (6, -3), "27B +I": (6, 0), "AI": (5, 0), "IK": (5, 1.5),
                       "AK": (5, 0), "AIK": (0, 6), "Qwen3 AIK": (-5, -7), "oracle": (6, 0)},
    ("ego4d", "price"): {"final policy": (0, 12), "inject": (-8, -2), "SFT": (3, -8), "joint GRPO": (3, 7), "I": (5, 0),
                         "base oracle": (5, 0), "none": (0, 6), "A": (4, 1), "Qwen3 menu": (3, 6.5), "AK": (5, 0),
                         "K": (5, 0), "27B": (3, -6), "7B": (5, -6), "27B +I": (-5, 0), "7B +I": (5, 0), "AI": (5, 0),
                         "IK": (-4, 3), "AIK": (0, 6), "Qwen3 AIK": (-4, -7), "oracle": (6, 0)},
    ("vsap", "req"): {"final policy": (6, 9), "oracle": (6, 2), "27B +I": (5, 3), "A, K": (5, 1),
                      "base oracle": (-3, 8), "27B": (5, -3), "SFT": (5, 0), "I": (-5, 0), "7B +I": (6, 0), "7B": (5, 0),
                      "none": (5, 0), "AI, IK": (5, 1.5), "AK": (5, -2.5), "AIK": (0, 6)},
    ("vsap", "price"): {"final policy": (0, -10), "27B +I": (5, 3), "AI": (5, -1), "IK": (0, -6), "AIK": (0, 6),
                        "oracle": (6, 2), "base oracle": (5, 8), "K": (-4, -2), "AK": (5, 0), "A": (5, -1), "27B": (5, 0),
                        "SFT": (5, 0), "none": (5, 0), "7B": (5, 0), "I": (-4, 0), "7B +I": (5, 0)},
}
_ONOK = {
    ("fdb", "req"): {"learned": (-9, -2.5), "SFT": (5, -3), "I": (4, -1), "oracle": (6, 0), "base oracle": (4, 6),
                     "none": (0, 6), "27B": (5, -2), "7B": (6, 0), "7B +I": (6, 0), "27B +I": (-6, -1),
                     "Qwen3 menu": (3, -5), "A": (5, 0), "AI": (5, 2), "cascade AI": (6, 0), "Qwen3 AI": (5, 0)},
    ("fdb", "price"): {"learned": (7, 6), "SFT": (5, -3), "27B +I": (-6, -5), "oracle": (6, 0), "base oracle": (5, 0),
                       "A": (0, 5), "none": (0, 6), "Qwen3 menu": (6, 0), "27B": (3, -6), "7B": (5, -5), "I": (-4, 1),
                       "7B +I": (-5, 0), "AI": (5, 2), "cascade AI": (6, 0), "Qwen3 AI": (6, -1)},
    ("ego4d", "req"): {"learned": (-8, 2), "SFT": (4, -7), "I": (5, 1), "base oracle": (4, 6), "none": (0, 6),
                       "27B": (5, -1), "7B": (5, 0), "Qwen3 menu": (22, -5), "A": (5, 0), "7B +I": (6, -3),
                       "27B +I": (6, 0), "AI": (5, 0), "Qwen3 AI": (5, 0), "oracle": (6, 0)},
    ("ego4d", "price"): {"learned": (-8, 2), "SFT": (3, -8), "I": (5, 0), "base oracle": (5, 0), "none": (0, 6),
                         "A": (4, 1), "Qwen3 menu": (3, 6.5), "27B": (3, -6), "7B": (5, -6), "27B +I": (-5, 0),
                         "Qwen3 AI": (5, 0), "AI": (5, 0), "7B +I": (5, 0), "oracle": (6, 0)},
    ("vsap", "req"): {"learned": (6, 9), "AI": (5, 0), "oracle": (6, 2), "27B +I": (5, 3), "base oracle": (0, -12),
                      "A": (5, 1.5), "SFT": (5, -1.5), "27B": (5, -3), "7B": (5, 0), "7B +I": (6, 0), "I": (-5, 0),
                      "none": (5, 0)},
    ("vsap", "price"): {"learned": (6, -7), "SFT": (5, 0), "oracle": (6, 2), "base oracle": (5, 3), "A": (0, -6),
                        "27B": (5, 0), "27B +I": (5, 3), "AI": (5, -1), "7B": (5, 0), "I": (-4, 0), "7B +I": (5, 0),
                        "none": (5, 0)},
}
OVR = {(bed, xk, t): o for (bed, xk), d in _O.items() for t, o in d.items()}
OVR_NOK = {(bed, xk, t): o for (bed, xk), d in _ONOK.items() for t, o in d.items()}
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def lit_marker(label: str):
    """SAPC = plus, Judge-Editor = X; the 27B LLM filled, the 7B LLM hollow."""
    return ("P" if label.startswith("SAPC") else "X"), (" 7B" in label)


def lit_group(label: str) -> str:
    """'SAPC 27B +I' -> '27B +I': both pipelines at the same LLM size and state share one label (marker = pipeline)."""
    return label.split(" ", 1)[1]


def draw_points(ax, P: dict, xk: str):
    """Scatter + CIs; returns the label items and the marker obstacles (data coordinates, radius in points)."""
    ax.grid(True, color="#e8e8e8", linewidth=0.5)
    ax.set_axisbelow(True)
    items, obst = [], []
    lit_groups: dict = {}
    for key, v in P.items():
        col, mk, sz, hollow, ci, z, prio = STYLE[v["role"]]
        if v["role"] == "lit":
            mk, hollow = lit_marker(v["label"])
        x, y = v[xk], v["acc"]
        r = sz ** 0.5 / 2
        if ci and not (ROW and NOLIT):   # the paper row figure has no CI bar
            ax.errorbar(x, y, yerr=[[y - v["lo"]], [v["hi"] - y]], fmt="none", ecolor=col, elinewidth=0.8,
                        alpha=0.8, capsize=1.6, capthick=0.6, zorder=z - 1)
            obst.append(("ci", x, v["lo"], v["hi"]))
        if hollow:
            ax.scatter(x, y, s=sz, marker=mk, facecolors="white", edgecolors=col, linewidths=0.9, zorder=z)
        else:
            ax.scatter(x, y, s=sz, marker=mk, color=col, edgecolors="white", linewidths=0.5, zorder=z)
        obst.append(("pt", x, y, r))
        if not v["label"]:
            continue
        if v["role"] == "lit":
            lit_groups.setdefault(lit_group(v["label"]), []).append((x, y, r))
            continue
        items.append({"x": x, "y": y, "r": r, "text": v["label"], "prio": prio, "role": v["role"]})
    for text, mem in lit_groups.items():
        ys = [m[1] for m in mem]
        items.append({"x": mem[0][0], "y": sum(ys) / len(ys), "r": max(m[2] for m in mem) + 2.5 * (max(ys) != min(ys)),
                      "text": text, "prio": STYLE["lit"][6], "role": "lit", "span": (min(ys), max(ys))})
    return items, obst


def merge_coincident(ax, items: list) -> list:
    """Same-role labels on (nearly) the same spot -> one label 'A, K'."""
    tr = ax.transData.transform
    out = []
    for it in sorted(items, key=lambda i: (i["prio"], i["text"])):
        px = tr((it["x"], it["y"]))
        for o in out:
            if o["role"] == it["role"] and abs(o["px"][0] - px[0]) < 2.5 and abs(o["px"][1] - px[1]) < 2.5:
                o["text"] += ", " + it["text"]
                break
        else:
            out.append({**it, "px": px})
    return out


def overlap(a, b) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def bdist(bb, p) -> float:
    dx = max(bb.x0 - p[0], 0, p[0] - bb.x1)
    dy = max(bb.y0 - p[1], 0, p[1] - bb.y1)
    return (dx * dx + dy * dy) ** 0.5


def place_labels(fig, ax, items: list, obst: list, placed: list):
    """Labels with a manual offset (OVR, points) are placed first; the others greedily: 8 directions x 4 distances
    around the marker, keeping the position with the least overlap with labels already placed, markers / CI bars and
    the axes frame, a penalty when another marker is nearer to the label than its own (ambiguous label), and a small
    distance / direction penalty. Labels placed away from their marker get a thin leader line."""
    from matplotlib.transforms import Bbox
    rend = fig.canvas.get_renderer()
    tr = ax.transData.transform
    k = fig.dpi / 72
    boxes, centers = [], []
    for o in obst:
        if o[0] == "pt":
            cx, cy = tr((o[1], o[2]))
            rr = o[3] * k
            boxes.append(Bbox([[cx - rr, cy - rr], [cx + rr, cy + rr]]))
            centers.append((cx, cy))
        elif o[0] == "hl":   # horizontal reference line across the axes
            y = tr((0, o[1]))[1]
            ab = ax.get_window_extent(rend)
            boxes.append(Bbox([[ab.x0, y - 1.5 * k], [ab.x1, y + 1.5 * k]]))
        else:
            (x0, y0), (x1, y1) = tr((o[1], o[2])), tr((o[1], o[3]))
            boxes.append(Bbox([[x0 - 1.5 * k, y0], [x0 + 1.5 * k, y1]]))
    axbb = ax.get_window_extent(rend)

    def put(it, dx, dy, leader, centred=False):
        """centred: (dx, dy) = offset of the text's vertical centre (manual offsets); else of its near edge."""
        ha = "left" if dx > 0.5 else "right" if dx < -0.5 else "center"
        va = "center" if centred else "bottom" if dy > 0.5 else "top" if dy < -0.5 else "center"
        kw = dict(arrowprops=dict(arrowstyle="-", lw=0.4, color="#9a9a9a", shrinkA=0.5,
                                  shrinkB=it["r"] * 0.9)) if leader else {}
        return ax.annotate(it["text"], (it["x"], it["y"]), xytext=(dx, dy), textcoords="offset points",
                           fontsize=it["fs"], ha=ha, va=va, fontweight=it["fw"], color=it["color"], zorder=8,
                           bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8), **kw)

    order = sorted(items, key=lambda i: (i.get("ovr") is None, i["prio"]))
    for it in order:
        if it.get("ovr") is not None:
            dx, dy = it["ovr"]
            t = put(it, dx, dy, (dx * dx + dy * dy) ** 0.5 > it["r"] + (10 if ROW else 14), centred=True)
            placed.append(t.get_window_extent(rend).expanded(1.04, 1.08))
            continue
        own = [tr((it["x"], y)) for y in it.get("span", (it["y"],))]
        others = [c for c in centers if min(abs(c[0] - o[0]) + abs(c[1] - o[1]) for o in own) > 2.5]
        best = None
        for si, scale in enumerate((1.0, 1.7, 2.6, 3.6)):
            for di, (ux, uy) in enumerate(DIRS):
                d = (it["r"] + 2.0) * scale + 1.0
                dx, dy = ux * d, uy * d * 0.9
                t = put(it, dx, dy, False)
                bb = t.get_window_extent(rend).expanded(1.04, 1.08)
                t.remove()
                cost = 30 * sum(overlap(bb, p) for p in placed) + 6 * sum(overlap(bb, b) for b in boxes)
                out = (max(0, axbb.x0 - bb.x0) + max(0, bb.x1 - axbb.x1)) * bb.height + \
                      (max(0, axbb.y0 - bb.y0) + max(0, bb.y1 - axbb.y1)) * bb.width
                mine = min(bdist(bb, o) for o in own)
                if others and min(bdist(bb, c) for c in others) < mine - 1:
                    cost += 3000
                cost += 40 * out + 1500 * si + 20 * di
                if best is None or cost < best[0]:
                    best = (cost, dx, dy, si)
        _, dx, dy, si = best
        t = put(it, dx, dy, si >= 1)
        placed.append(t.get_window_extent(rend).expanded(1.04, 1.08))


ROW_TITLE = {"fdb": "FDB-v3", "ego4d": "Ego4D", "vsap": "VoiceCmd SAP-Cmd (real speech)",
             "vsyn": "VoiceCmd synthetic"}
ROW_KEEP_ZS = True     # label the grey zero-shot points (Qwen3 AI / menu, cascade AI)
# x = 2 already says "always TI"; names as in the paper text: Qwen3-Omni, Cascade
ROW_SHORT = {"Qwen3 AI": "Qwen3-Omni", "cascade AI": "Cascade", "Qwen3 TI": "Qwen3-Omni", "cascade TI": "Cascade"}
_OROW: dict = {
    "fdb": {"learned": (-8, 6), "SFT": (5, -2), "I": (5, -3), "27B +I": (-5, -3), "A": (4, 0), "none": (0, 6),
            "27B": (4, -1), "Qwen3 menu": (4, -2), "AI": (4, 2), "cascade": (4, -1.5), "Qwen3": (0, -8)},
    "ego4d": {"learned": (-7, 5), "SFT": (3, -6), "I": (4, 0), "none": (0, 6), "27B": (5, -1), "27B +I": (5, 1),
              "A": (4, 0), "Qwen3 menu": (20, -9), "AI": (4, 0), "Qwen3": (-5, 0), "cascade": (4, 0)},
    "vsap": {"learned": (-4, 10), "AI": (4, 0), "A": (-4, 1), "SFT": (-5, -1), "27B +I": (-5, 2), "27B": (5, 0),
             "I": (6, -1), "none": (5, 0), "Qwen3": (0, -9), "cascade": (4, 4)},
}
OVR_ROW = {(bed, "req", t): o for bed, d in _OROW.items() for t, o in d.items()}
# T / TI (paper letters, 2026-12-01) reuse the hand-placed A / AI offsets
OVR_ROW.update({(b, x, {'A': 'T', 'AI': 'TI'}[t]): v for (b, x, t), v in list(OVR_ROW.items()) if t in ('A', 'AI')})
# GRPO / Qwen3-Omni / Cascade (names 2026-12-01) reuse the offsets of learned / Qwen3 / cascade
_ALIAS = {"learned": "GRPO", "Qwen3": "Qwen3-Omni", "cascade": "Cascade"}
OVR_ROW.update({(b, x, _ALIAS[t]): v for (b, x, t), v in list(OVR_ROW.items()) if t in _ALIAS})


DPI = 300   # --dpi: PNG resolution; any value other than 300 writes <out>_<dpi>dpi.png


def plot_row(J: dict, beds: list, out: Path, paper_copy: str):
    """One row x len(beds) columns, x = requests per episode, figure* at \\textwidth (6.3 in). Labels: learned, SFT,
    the fixed states, the 27B literature pipelines, zero-shot points and the typical-speech reference line; the rest
    (base squares, 7B pipelines) through the legend."""
    leg_h = 0.42
    fig, axes = plt.subplots(1, len(beds), figsize=(6.3, 1.95 + leg_h), squeeze=False)
    pending = []
    for c, bed in enumerate(beds):
        ax = axes[0, c]
        P = J[bed]["points"]
        items, obst = draw_points(ax, P, "req")
        items = [{**it, "text": ROW_SHORT.get(it["text"], it["text"])} for it in items
                 if not (it["role"] == "lit" and "7B" in it["text"] and "27B" not in it["text"])
                 and (ROW_KEEP_ZS or it["role"] != "zs")]
        typ = J[bed].get("typical")
        lo = min(v["acc"] for v in P.values())
        hi = max([v["hi"] if STYLE[v["role"]][4] and not NOLIT else v["acc"] for v in P.values()] + [typ["acc"] if typ else 0])
        ax.set_xlim(-0.3, 2.9)
        ax.set_ylim(lo - 4, hi + 6)
        if typ:
            ax.axhline(typ["acc"], color=BLUE, lw=0.9, ls=(0, (4, 2)), alpha=0.85, zorder=2)
            obst.append(("hl", typ["acc"]))
            ax.annotate(f"GRPO, {'clear' if typ['tier'] == 'clear' else 'typical'} speech",
                        (2.85, typ["acc"]), xytext=(0, 1.5), textcoords="offset points", ha="right", va="bottom",
                        fontsize=FS, color=BLUE, zorder=8)
        ax.set_xticks([0, 1, 2])
        ax.set_xlabel("requests per episode", fontsize=7.5, labelpad=1.5)
        if c == 0:
            ax.set_ylabel("pooled atypical acc. (%)", fontsize=7.5)
        ax.tick_params(labelsize=7, length=2, pad=1.5)
        ax.set_title(ROW_TITLE[bed], fontsize=8, color=INK, loc="left", pad=3)
        ax._ccbed, ax._ccxk = bed, "req"
        pending.append((ax, items, obst))
    handles = [Line2D([], [], marker="*", color=BLUE, ls="", ms=8,
                      label="GRPO learned policy" if NOLIT else "GRPO learned policy (95% CI)"),
               Line2D([], [], marker="o", color=BLUE, ls="", ms=3.5, label="its fixed request states"),
               Line2D([], [], color=BLUE, ls=(0, (4, 2)), lw=0.9, label="GRPO, typical/clear speech"),
               *([] if NOLIT else [Line2D([], [], marker="*", color=LBLUE, ls="", ms=6.5, label="its SFT start")]),
               Line2D([], [], marker="s", color=ORANGE, ls="", ms=3.5, label="base 7B, fixed states"),
               Line2D([], [], marker="D", color=GRAY, ls="", ms=3.5, label="zero-shot Qwen3-Omni, Cascade (TI)")]
    if not NOLIT:
        handles += [Line2D([], [], marker="P", color=PURPLE, ls="", ms=5, label="SAPC cascade (hollow = 7B)"),
                    Line2D([], [], marker="X", color=PURPLE, ls="", ms=5, label="Judge-Editor (hollow = 7B)")]
    fig.legend(handles=handles, loc="lower center", ncol=3 if NOLIT else 4, frameon=False, fontsize=7, handletextpad=0.2,
               columnspacing=0.6, borderaxespad=0.1, handlelength=1.5)
    fig.tight_layout(rect=(0, leg_h / (1.95 + leg_h), 1, 1), w_pad=0.6)
    fig.canvas.draw()
    for ax, items, obst in pending:
        items = merge_coincident(ax, items)
        for it in items:
            it["fs"] = 7.5 if it["role"] == "final" else FS
            it["fw"] = "bold" if it["role"] == "final" else "normal"
            it["color"] = PURPLE if it["role"] == "lit" else (ORANGE if it["role"] == "base_fx" else INK)
            it["ovr"] = None if it["role"] == "base_fx" else OVR_ROW.get((ax._ccbed, "req", it["text"]))
        place_labels(fig, ax, items, obst, [])
    fig.savefig(f"{out}.pdf", metadata={"CreationDate": None})   # reproducible pdf bytes
    fig.savefig(f"{out}.png" if DPI == 300 else f"{out}_{DPI}dpi.png", dpi=DPI)
    if paper_copy:
        shutil.copyfile(f"{out}.pdf", REPO / paper_copy)
    print(f"wrote {out}.png/.pdf/.json" + (f" and {paper_copy}" if paper_copy else ""))
    for bed in beds:
        print(bed, "typical:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in J[bed].get("typical", {}).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcmd", default="sap", choices=["sap", "syn", "none"])
    ap.add_argument("--out", default="results/figures/cost_curve_v4")
    ap.add_argument("--paper-copy", default="", help="optional extra copy of the pdf")
    ap.add_argument("--nok", action="store_true", help="K-free paper version (bed_spec_nok); default outputs become "
                    "results/figures/cost_curve_v4_nok.* and paper/figures/cost_curve_v4_nok.pdf")
    ap.add_argument("--row", action="store_true", help="one row x three beds (requests only, no oracles, typical-speech "
                    "line; implies --nok); default outputs results/figures/cost_curve_v4_row.* + paper/figures/cost_curve_v4_row.pdf")
    ap.add_argument("--no-lit", action="store_true", help="leave out the literature-pipeline (purple) points")
    ap.add_argument("--dpi", type=int, default=300, help="PNG dpi (--row only); != 300 writes <out>_<dpi>dpi.png")
    a = ap.parse_args()
    global NOK, ROW, NOLIT, DPI
    DPI = a.dpi
    NOLIT = a.no_lit
    ROW = a.row
    NOK = a.nok or a.row
    if ROW:
        if a.out == ap.get_default("out"):
            a.out += "_row"
        if a.paper_copy == ap.get_default("paper_copy"):
            a.paper_copy = a.paper_copy.replace(".pdf", "_row.pdf")
    elif NOK:
        if a.out == ap.get_default("out"):
            a.out += "_nok"
        if a.paper_copy == ap.get_default("paper_copy"):
            a.paper_copy = a.paper_copy.replace(".pdf", "_nok.pdf")
    LC.set_clusters()
    beds = ["fdb", "ego4d"] + ({"sap": ["vsap"], "syn": ["vsyn"], "none": []}[a.vcmd])
    J = {bed: compute(bed) for bed in beds}
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"note": "pooled atypical (mild+moderate+severe) accuracy %, cluster-bootstrap 95% CI "
               f"({NBOOT} draws, seed {SEED}); req / price = mean per atypical episode (A .01, K .05, I .15); "
               "written by analysis/cost_curve.py", "beds": J}, open(f"{out}.json", "w"), indent=1)

    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.edgecolor": GRAY,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
    if ROW:
        plot_row(J, beds, out, a.paper_copy)
        return
    nr = len(beds)
    leg_h = 0.62
    fig, axes = plt.subplots(nr, 2, figsize=(5.8, 2.2 * nr + leg_h), squeeze=False)
    pending = []
    for r, bed in enumerate(beds):
        P = J[bed]["points"]
        lo = min(v["acc"] for v in P.values())
        hi = max(v["hi"] if STYLE[v["role"]][4] else v["acc"] for v in P.values())
        for c, xk in enumerate(["req", "price"]):
            ax = axes[r, c]
            items, obst = draw_points(ax, P, xk)
            if xk == "req":
                ax.set_xlim(*((-0.3, 2.75) if NOK else (-0.3, 3.35)))
            else:
                ax.set_xlim(-0.012, 0.247)
            ax.set_ylim(lo - 4, hi + 3)
            ax.set_xlabel("requests per episode" if xk == "req" else "price per episode", fontsize=7.5, labelpad=1.5)
            if c == 0:
                ax.set_ylabel("pooled atypical accuracy (%)", fontsize=7.5)
            ax.tick_params(labelsize=7, length=2, pad=1.5)
            ax.set_title(J[bed]["title"], fontsize=8, color=INK, loc="left", pad=3)
            ax._ccbed, ax._ccxk = bed, xk
            pending.append((ax, items, obst))
    handles = [Line2D([], [], marker="*", color=BLUE, ls="", ms=9,
                      label="learned policy (95% CI)" if NOK else "final learned policy (95% CI)"),
               Line2D([], [], marker="o", color=BLUE, ls="", ms=4, label="its fixed request states"),
               Line2D([], [], marker="^", color=BLUE, ls="", ms=5, label="oracle over its fixed states"),
               Line2D([], [], marker="*", color=LBLUE, ls="", ms=7,
                      label="its SFT start" if NOK else "earlier learned / SFT policies"),
               Line2D([], [], marker="s", color=ORANGE, ls="", ms=3.5, label="base Qwen2.5-Omni-7B, fixed"),
               Line2D([], [], marker="^", color=ORANGE, ls="", ms=4.5, label="base Qwen2.5-Omni-7B, oracle"),
               Line2D([], [], marker="D", color=GRAY, ls="", ms=3.5, label="zero-shot Qwen3-Omni / cascade"),
               Line2D([], [], marker="P", color=PURPLE, ls="", ms=5, label="SAPC cascade (hollow: 7B LLM)"),
               Line2D([], [], marker="X", color=PURPLE, ls="", ms=5, label="Judge-Editor (hollow: 7B LLM)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7, handletextpad=0.2,
               columnspacing=0.8, borderaxespad=0.2)
    fig.tight_layout(rect=(0, leg_h / (2.2 * nr + leg_h), 1, 1), h_pad=0.6, w_pad=0.8)
    fig.canvas.draw()
    for ax, items, obst in pending:   # labels last, once the layout (and so the data -> display transform) is fixed
        items = merge_coincident(ax, items)
        for it in items:
            it["fs"] = 7.5 if it["role"] == "final" else FS
            it["fw"] = "bold" if it["role"] == "final" else "normal"
            it["color"] = PURPLE if it["role"] == "lit" else INK
            it["ovr"] = (OVR_NOK if NOK else OVR).get((ax._ccbed, ax._ccxk, it["text"]))
        place_labels(fig, ax, items, obst, [])
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300 if ext == "png" else None,
                    metadata={"CreationDate": None} if ext == "pdf" else None)   # reproducible pdf bytes
    if a.paper_copy:
        shutil.copyfile(f"{out}.pdf", REPO / a.paper_copy)
    print(f"wrote {out}.png/.pdf/.json" + (f" and {a.paper_copy}" if a.paper_copy else ""))
    for bed in beds:
        print(f"\n## {J[bed]['title']}")
        for k, v in J[bed]["points"].items():
            print(f"{k:42s} {v['role']:15s} {str(v['label']):18s} acc {v['acc']:5.1f} [{v['lo']:4.1f}, {v['hi']:4.1f}] "
                  f"req {v['req']:.2f} price {v['price']:.3f} n {v['n']}")


if __name__ == "__main__":
    main()
