"""Tables for the literature baselines: accuracy per tier and pooled atypical with a
cluster-bootstrap 95% CI, requests and price per episode, and paired clustered sign-flip p + cluster-bootstrap CI of each
literature row against our learned policy, our best fixed state (chosen on test), our always-A+I, the comparators (B2),
the base model's best fixed state and the oracle over our fixed states; plus the WER table (results/rl_lit/wer.json).

    PYTHONPATH=. python analysis/lit_compare.py [--spec configs/rl/lit_compare.yaml] [--out results/reports/rl_baselines_literature_auto.md]

Re-runnable: edit the spec (e.g. the final learned tags) and re-run. Conventions as the paper:
pooled atypical = mild + moderate + severe; clusters FDB scenario (example_id), Ego4D video_uid, VoiceCmd scenario /
SAP command; differences are b - a in points with b = the literature row; fixed-state price = the state's request prices.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines_round5 as B  # noqa: E402  (load / oracle / paired; PA = analysis/paired_agentic)

from hbf.common.io_utils import REPO, read_jsonl  # noqa: E402

ATYP = ("mild", "moderate", "severe")
# Optional: merged per-episode rows of tags that were run before the final (v4) test audio and topped up on the
# changed items. Tags run directly on the released test sets are read from results/raw and need no such file.
V4ROWS = REPO / "results" / "rl_baselines_round5_v4_rows.jsonl.gz"
_V4 = None


def v4rows():
    global _V4
    if _V4 is None:
        _V4 = collections.defaultdict(dict)
        if not V4ROWS.exists():
            return _V4
        with gzip.open(V4ROWS, "rt") as f:
            for line in f:
                r = json.loads(line)
                _V4[(r["tag"], r["bed"])][(r["tier"], r["item_id"])] = {
                    "ok": bool(r["ok"]), "req": r["req"], "price": r["price"], "state": r["state"]}
    return _V4


def set_clusters():
    for r in read_jsonl(REPO / "manifests/source/ego4d_cmd_test_v3.jsonl"):
        B.PA.CLUSTER[("ego4d", r["item_id"])] = (r.get("meta") or {}).get("video_uid") or r["item_id"]


def load(tag: str | None, bed: str, kind: str) -> dict:
    """(tier, item) -> {ok, req, price, state}; {} if the tag has no scored rows."""
    if not tag:
        return {}
    if kind == "agentic":
        if (tag, bed) in v4rows():
            d = v4rows()[(tag, bed)]
            if bed == "fdb":
                for (_t, i) in d:
                    B.PA.CLUSTER.setdefault(("fdb", i), i.rsplit("_", 1)[0])
            return d
        try:
            return B.load(tag, bed)
        except FileNotFoundError:
            return {}
    out = {}
    root = REPO / "results" / "raw" / f"rl-{tag}"
    for f in sorted(root.glob("voicecmd_*.jsonl")):
        for r in read_jsonl(f):
            if r.get("error"):
                continue
            B.PA.CLUSTER[(bed, r["item_id"])] = r.get("item_key") or r["item_id"]
            out[(r["level"], r["item_id"])] = {"ok": bool(r["success"]), "req": r["n_requests"],
                                               "price": r["price"] if r.get("price") is not None else 0.0,
                                               "state": r["state"]}
    return out


def boot_ci(d: dict, keys, bed: str, nb: int, seed: int):
    if not keys:
        return None
    cl = collections.defaultdict(list)
    for k in keys:
        cl[B.PA.CLUSTER.get((bed, k[1]), k[1])].append(int(d[k]["ok"]))
    s = np.array([sum(v) for v in cl.values()], float)
    n = np.array([len(v) for v in cl.values()], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(nb, len(s)))
    acc = 100 * s[idx].sum(1) / n[idx].sum(1)
    return float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def fmt(d: dict, tiers, bed, nb, seed):
    cells = []
    for t in tiers:
        ks = [k for k in d if k[0] == t]
        cells.append(f"{100 * sum(d[k]['ok'] for k in ks) / len(ks):.1f}" if ks else "-")
    ks = [k for k in d if k[0] in ATYP]
    if not ks:
        return cells + ["-", "-", "-", "0"]
    a = B.agg(d, ks)
    lo, hi = boot_ci(d, ks, bed, nb, seed)
    return cells + [f"**{a['acc']:.1f}** [{lo:.1f}, {hi:.1f}]", f"{a['req']:.2f}", f"{a['price']:.3f}", str(len(ks))]


def best_fixed(fixed: dict) -> tuple[str, dict]:
    best = None
    for s, d in fixed.items():
        ks = [k for k in d if k[0] in ATYP]
        if ks:
            acc = sum(d[k]["ok"] for k in ks) / len(ks)
            if best is None or acc > best[0] + 1e-12:
                best = (acc, s, d)
    return (best[1], best[2]) if best else (None, {})


def examples(per: int = 2) -> list[str]:
    """Corrected-transcript examples from the synthetic beds only (SAP-Cmd transcripts are not shown): per set, the first
    `per` utterances (sorted by item id) of moderate / severe where the selected corrector (Judge-Editor) improved WER over
    the SAPC 1-best, and where it worsened it."""
    import jiwer

    from hbf.envs.request_tools import ASRCache
    from hbf.evaluate import lit_baselines as LB
    try:
        from transformers import WhisperTokenizer
        normalize = WhisperTokenizer.from_pretrained("openai/whisper-large-v3").normalize
    except Exception:  # noqa: BLE001
        normalize = LB.norm_hyp
    caches = {"SAPC 1-best": ASRCache(LB.SAPC), "H2T (released corrector)": ASRCache(LB.CORRECTORS["h2t-llama"]),
              "Judge-Editor (Qwen3.8)": ASRCache(LB.CORRECTORS["je-qwen"])}
    nb = LB.read_nbest(10, False)
    out = ["## Examples of corrected transcripts (synthetic beds; first items by id, moderate / severe)", ""]
    for s in ("fdb_test", "vcmd_syn_test", "ego4d_test"):
        recs = sorted((r for r in LB.records([s]) if r["tier"] in ("moderate", "severe")), key=lambda r: r["item_id"])
        picked = {"improved": [], "worsened": []}
        for r in recs:
            ref = normalize(r["ref"])
            hy = {k: c.get(r["audio_path"]) for k, c in caches.items()}
            if not ref.strip() or any(v is None for v in hy.values()):
                continue
            w = {k: jiwer.wer(ref, normalize(v) or "<empty>") for k, v in hy.items()}
            b = w["SAPC 1-best"]
            for kind, cond in (("improved", lambda x: x < b), ("worsened", lambda x: x > b)):
                if len(picked[kind]) < per and cond(w["Judge-Editor (Qwen3.8)"]):   # the selected corrector
                    picked[kind].append((r, hy, w))
        for kind, items in picked.items():
            for r, hy, w in items:
                out += [f"**{s} / {r['tier']} / {r['item_id']} ({kind})**", "",
                        f"- reference: {r['ref']}"]
                for k, v in hy.items():
                    out.append(f"- {k} (WER {100 * w[k]:.0f}): {v}")
                e = nb.get(r["audio_key"])
                if e:
                    out.append("- 5-best: " + " | ".join(h["text"] for h in e["hyps"][:5]))
                out.append("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/rl/lit_compare.yaml")
    ap.add_argument("--out", default="results/reports/rl_baselines_literature_auto.md")
    ap.add_argument("--rows-out", default="results/reports/rl_baselines_literature_rows.jsonl.gz")
    ap.add_argument("--wer", default="results/rl_lit/wer.json")
    a = ap.parse_args()
    spec = yaml.safe_load(open(REPO / a.spec))
    nb, seed = spec["boot"], spec["seed"]
    set_clusters()
    L = ["# Literature baselines: auto tables (analysis/lit_compare.py)", "",
         f"Spec `{a.spec}`. Cells: accuracy %; pooled atypical = mild + moderate + severe with a cluster-bootstrap 95% CI "
         f"({nb} draws); req = requests per atypical episode; price = mean price per atypical episode "
         f"(A {spec['prices']['A']}, K {spec['prices']['K']}, I {spec['prices']['I']}). Paired: literature row minus "
         "comparator, points [cluster-bootstrap 95% CI], clustered sign-flip p (wins/losses, n, clusters). "
         "'pending' = tag not run / not scored yet.", ""]
    rows_out = []
    summary = {}
    for bed, b in spec["beds"].items():
        kind, tiers = b["kind"], b["tiers"]
        L += [f"## {b['title']}", "", "| system | policy | " + " | ".join(tiers) + " | atypical pooled [95% CI] | req | price | n |",
              "|---|---|" + "---|" * (len(tiers) + 4)]
        lit = {}
        for s in b["lit"]:
            for st in s["states"]:
                tag = f"{s['prefix']}-fx{st}"
                d = load(tag, bed, kind)
                lit[(s["label"], st)] = (tag, d)
                L.append(f"| {s['label']} | fixed {st} | " + (" | ".join(fmt(d, tiers, bed, nb, seed)) if d else
                                                              "pending | " * (len(tiers) + 3) + "pending") + " |")
                if d and not s["prefix"].startswith("agentic-") and bed != "vsap":
                    rows_out += [{"tag": tag, "bed": bed, "tier": k[0], "item_id": k[1], **v} for k, v in d.items()]
        o = b["ours"]
        fixed = {st: load(f"{o['fixed_prefix']}-fx{st}", bed, kind) for st in o["fixed_states"]} if o.get("fixed_prefix") else {}
        fixed = {k: v for k, v in fixed.items() if v}
        learned = load(o.get("learned"), bed, kind)
        bf_state, bf = best_fixed(fixed)
        orc = B.oracle(fixed) if fixed else {}
        base_fixed = {st: load(f"{b['base']['prefix']}-fx{st}", bed, kind) for st in b["base"]["states"]}
        base_fixed = {k: v for k, v in base_fixed.items() if v}
        bb_state, bb = best_fixed(base_fixed)
        comps = [(f"ours: {o['label']}", "learned (free menu)", learned),
                 (f"ours: {o['label']}", f"best fixed on test ({bf_state})", bf),
                 (f"ours: {o['label']}", "always A+I", fixed.get("AI", {})),
                 (f"ours: {o['label']}", "oracle over its fixed states", orc)]
        comps += [(c["label"], "learned", load(c["tag"], bed, kind)) for c in b.get("comparators", [])]
        extras = [(f"ours + {x['label']}", "learned (free menu)", load(x["tag"], bed, kind)) for x in b.get("extras", [])]
        comps += extras
        comps += [(b["base"]["label"], f"best fixed on test ({bb_state})", bb),
                  (b["base"]["label"], "oracle over its fixed states", B.oracle(base_fixed) if base_fixed else {})]
        for lab, pol, d in comps:
            L.append(f"| {lab} | {pol} | " + (" | ".join(fmt(d, tiers, bed, nb, seed)) if d else
                                              "pending | " * (len(tiers) + 3) + "pending") + " |")
        L += ["", f"### Paired, pooled atypical ({b['title']})", "",
              "| literature row | vs | difference [95% CI], clustered p (wins/losses, n, clusters) |", "|---|---|---|"]
        for (lab, st), (tag, d) in lit.items():
            if not d:
                continue
            for clab, cpol, cd in comps:
                if cd:
                    L.append(f"| {lab}, fixed {st} | {clab}, {cpol} | {B.paired(cd, d, bed, ATYP)} |")
            summary[(bed, tag)] = B.agg(d, [k for k in d if k[0] in ATYP])
        # every literature row vs the L1 SAPC cascade at the same fixed state (did the correction / ASR / LLM matter?)
        l1 = {st: d for (lab, st), (tag, d) in lit.items() if lab.startswith("L1 SAPC cascade (")}
        L += ["", f"### Literature rows vs L1 (SAPC cascade, Qwen3.8-27B) at the same state ({b['title']})", "",
              "| row | state | pooled atypical: row - L1 [95% CI], p | " + " | ".join(t for t in tiers if t in ATYP) + " |",
              "|---|---|---|---|---|---|"]
        for (lab, st), (tag, d) in lit.items():
            if d and l1.get(st) and not lab.startswith("L1 SAPC cascade ("):
                L.append(f"| {lab} | {st} | {B.paired(l1[st], d, bed, ATYP)} | "
                         + " | ".join(B.paired(l1[st], d, bed, (t,)) for t in ATYP) + " |")
        if learned and any(d for _, _, d in extras):
            L += ["", f"### Our policy with the corrected transcript as the A tool vs our policy ({b['title']})", "",
                  "| variant | pooled atypical | " + " | ".join(t for t in tiers if t in ATYP) + " |", "|---|---|---|---|---|"]
            for lab, _pol, d in extras:
                if d:
                    L.append(f"| {lab} | {B.paired(learned, d, bed, ATYP)} | "
                             + " | ".join(B.paired(learned, d, bed, (t,)) for t in ATYP) + " |")
        # severe-only paired vs the learned policy and best fixed (severity-adaptive asking)
        L += ["", f"### Paired by tier vs our learned policy ({b['title']})", "",
              "| literature row | " + " | ".join(t for t in tiers if t in ATYP) + " |", "|---|" + "---|" * 3]
        for (lab, st), (tag, d) in lit.items():
            if d and learned:
                L.append(f"| {lab}, fixed {st} | " + " | ".join(B.paired(learned, d, bed, (t,)) for t in ATYP) + " |")
        L.append("")
    # WER
    wp = REPO / a.wer
    if wp.exists():
        w = json.load(open(wp))
        systems = ["whisper_1best", "sapc_1best", "beam_1best", "nbest_oracle", "h2t-llama", "je-qwen"]
        L += ["## WER of the transcripts the cascade LLM reads (corpus WER %, Whisper normaliser; mean per-utterance "
              "capped WER in parentheses)", "",
              f"Reference: {w['reference']}. sapc_1best = greedy SAPC Parakeet (the A tool and L1); beam_1best = top of its "
              "beam (k2-style modified beam search, beam 10); nbest_oracle = the best of the 5 hypotheses given to the "
              "correctors (a lower bound for any selection); h2t-llama / je-qwen = the corrected transcripts (L2). "
              "changed / improved / worsened = utterances whose corrected transcript differs from the SAPC 1-best and "
              "whose WER went down / up.", "",
              "| set / tier | n | " + " | ".join(systems) + " | h2t changed / improved / worsened | je changed / improved / worsened |",
              "|---|---|" + "---|" * (len(systems) + 2)]
        for key, row in w["by"].items():
            cells = []
            for s in systems:
                v = row.get(s)
                cells.append(f"{v['wer']:.1f} ({v['mean_capped']:.1f})" if v else "-")
            ex = []
            for c in ("h2t-llama", "je-qwen"):
                v = row.get(c)
                ex.append(f"{v['changed']} / {v['improved']} / {v['worsened']}" if v and "changed" in v else "-")
            L.append(f"| {key} | {row['n']} | " + " | ".join(cells) + " | " + " | ".join(ex) + " |")
        L.append("")
    L += examples()
    (REPO / a.out).write_text("\n".join(L) + "\n")
    with gzip.open(REPO / a.rows_out, "wt") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {a.out} ({len(L)} lines), {a.rows_out} ({len(rows_out)} rows)")


if __name__ == "__main__":
    main()
