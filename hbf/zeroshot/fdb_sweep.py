"""Pilot analysis: FDB-v3 on generated speech conditions vs real speech (original).

Reads, per (agent, condition run), the fdb_score outputs in results/fdb_v3/<run>/ (official) and
results/fdb_v3/<run>__dropnone/ (secondary view, None-valued args dropped), the per-item pass/fail
from the evaluator reports, the optional generator failure flags from
validation rows of the speech, and, for the cascade, Whisper's transcript of the
user turn (`turn_texts` in the result files) for the recognition WER.

    python -m hbf.zeroshot.fdb_sweep [--out results/fdb_v3/pilot_conditions.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hbf.common.schema import read_manifest
from hbf.common.io_utils import DATA_DIR, REPO, is_rerendered, read_jsonl

V1_ROWS = DATA_DIR / "asr" / "generation" / "validation_rows_v1.jsonl"
V2_ROWS = DATA_DIR / "asr" / "generation_v2" / "validation_rows_v2.jsonl"
# (run suffix, condition, severity, vc_model, manifest, generation validation rows or None)
BASE = [
    ("original", "original", None, None, "manifests/source/fdb_v3_v1.jsonl", None),
    ("clean_tts_qwen3tts-1.7b", "clean_tts", None, "qwen3tts-1.7b", "manifests/conditions/fdb_v3_clean_tts_qwen3tts-1.7b_v1.jsonl", V1_ROWS),
    ("vc_typical_catts-exp025", "vc_typical", None, "catts-exp025", "manifests/conditions/fdb_v3_vc_typical_catts-exp025_v1.jsonl", V1_ROWS),
]
V1_ATYP = [(f"vc_atypical-{s}_{g}", "vc_atypical", s, g, f"manifests/conditions/fdb_v3_vc_atypical_{s}_{g}_v1.jsonl", V1_ROWS)
           for g in ("catts-exp025", "qwen3tts-1.7b") for s in ("mild", "moderate", "severe")]
V2_ATYP = [(f"vc_atypical-{s}_catts-exp025_v2", "vc_atypical", s, "catts-exp025",
            f"manifests/conditions/fdb_v3_vc_atypical_{s}_catts-exp025_v2.jsonl", V2_ROWS) for s in ("mild", "moderate", "severe")]
SETS = {
    "pilot": ({"qwen3-omni-30b-a3b-instruct": "Qwen3-Omni-30B-A3B", "cascade-whisper-qwen3.8-27b": "Whisper + Qwen3.8-27B"},
              BASE + V1_ATYP),
    "sweep": ({"qwen3-omni-30b-a3b-instruct": "Qwen3-Omni-30B-A3B", "cascade-whisper-qwen3.8-27b": "Whisper + Qwen3.8-27B",
               "qwen2.5-omni-7b": "Qwen2.5-Omni-7B"},
              BASE + V2_ATYP + [c for c in V1_ATYP if c[3] == "catts-exp025"]),
}
def _wf(conds):
    """Same conditions, generated ones from the whole-file reruns (`<run>_wf`); original keeps the VAD run."""
    return [((c[0] + "_wf") if c[1] != "original" else c[0],) + tuple(c[1:]) for c in conds]


SETS["sweep_wf"] = (SETS["sweep"][0], _wf(SETS["sweep"][1]))
# v3 re-evaluation (reference-text leak fix, 2026-11-03): CATTS tiers from the v3 manifests (re-rendered clips
# re-run, unchanged clips copied from the v2 _wf runs); v2 kept alongside for the v2 -> v3 comparison. Generator
# flags/syn. err for v3 come from the v3 manifests' meta (vrows None).
V3_ATYP = [(f"vc_atypical-{s}_catts-exp025_v3", "vc_atypical", s, "catts-exp025",
            f"manifests/conditions/fdb_v3_vc_atypical_{s}_catts-exp025_v3.jsonl", None) for s in ("mild", "moderate", "severe")]
SETS["sweep_wf_v3"] = (SETS["sweep"][0], _wf(BASE + V2_ATYP + V3_ATYP))
AGENTS, CONDS = SETS["pilot"]  # backwards-compatible names


def gen_flags(rows_path) -> dict:
    """(item_id, condition, severity, vc_model) -> True if the render looped or hit the length cap."""
    out = {}
    if rows_path is None or not Path(rows_path).exists():   # optional input
        return out
    for r in read_jsonl(rows_path):
        if r.get("set") != "fdb":
            continue
        out[(r["item_id"], r["condition"], r["severity"], r["vc_model"])] = bool(r.get("repeat")) or bool(r.get("hit_cap"))
    return out


def syn_err(rows_path) -> dict:
    """(item_id, ...) -> the measured synthetic error (tier metric), if any."""
    if rows_path is None or not Path(rows_path).exists():   # optional input
        return {}
    return {(r["item_id"], r["condition"], r["severity"], r["vc_model"]): r.get("err")
            for r in read_jsonl(rows_path) if r.get("set") == "fdb"}


def per_item(run_dir: Path) -> dict:
    """folder -> {passed, f1, arg} from the judge reports (and exact pass)."""
    s = json.load(open(run_dir / "summary.json"))
    res = {}
    for mode in ("llm", "exact"):
        pr = json.load(open(run_dir / f"pass_rate_{mode}.json"))["scenario_results"]
        tc = json.load(open(run_dir / f"tool_calls_{mode}.json"))["scenario_results"]
        for folder, p, t in zip(s["folders"], pr, tc):
            d = res.setdefault(folder, {})
            d[f"pass_{mode}"] = p["passed"]
            d[f"f1_{mode}"] = t["metrics"]["tool_selection_acc"]["score"]
            d[f"arg_{mode}"] = t["metrics"]["argument_acc"]["score"]
    return res


def wer_stats(pairs):
    import jiwer
    E = N = 0
    for ref, hyp in pairs:
        o = jiwer.process_words(ref, hyp if hyp.strip() else "<empty>")
        E += o.substitutions + o.deletions + o.insertions
        N += o.hits + o.substitutions + o.deletions
    return 100.0 * E / N if N else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return 100.0 * sum(xs) / len(xs) if xs else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="pilot", choices=sorted(SETS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    agents, conds = SETS[args.set]
    args.out = args.out or ("results/fdb_v3/pilot_conditions.json" if args.set == "pilot" else f"results/fdb_v3/{args.set}_conditions.json")
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    from huggingface_hub import hf_hub_download
    norm = EnglishTextNormalizer(json.load(open(hf_hub_download("openai/whisper-large-v3", "normalizer.json"))))
    rows = []
    for agent, label in agents.items():
        for suffix, cond, sev, gen, man, vrows in conds:
            flags, serr = gen_flags(vrows), syn_err(vrows)
            run = f"{agent}_{suffix}"
            off, dn = REPO / "results/fdb_v3" / run, REPO / "results/fdb_v3" / f"{run}__dropnone"
            if not (off / "summary.json").exists():
                continue
            S = json.load(open(off / "summary.json"))
            items = per_item(off)
            items_dn = per_item(dn) if (dn / "summary.json").exists() else {}
            recs = {r["item_id"]: r for r in read_manifest(REPO / man)
                    if r["condition"] == cond and r["severity"] == sev and r["vc_model"] == gen}
            failed = {f for f in items if flags.get((f, cond, sev, gen), False)}
            row = dict(agent=label, model_key=agent, run=run, condition=cond, severity=sev, vc_model=gen,
                       manifest=Path(man).name, n=len(items), n_gen_fail=len(failed))
            if man.endswith("_v3.jsonl"):
                # v3: unchanged clips keep the v2 validation flags / error; re-rendered clips use the v3
                # manifest's own Whisper error (meta.synthetic_asr.err_pct) and have no loop/cap flag
                flags, serr = gen_flags(V2_ROWS), syn_err(V2_ROWS)
                for f in items:
                    if f in recs and is_rerendered(recs[f]):
                        flags.pop((f, cond, sev, gen), None)
                        serr[(f, cond, sev, gen)] = ((recs[f].get("meta") or {}).get("synthetic_asr") or {}).get("err_pct")
                failed = {f for f in items if flags.get((f, cond, sev, gen), False)}
                row["n_gen_fail"] = len(failed)
            errs = [serr.get((f, cond, sev, gen)) for f in items]
            errs = [e for e in errs if e is not None]
            row["syn_err_mean"] = sum(errs) / len(errs) if errs else None
            for tag, sel in (("all", set(items)), ("clean", set(items) - failed)):
                if not sel:
                    continue
                row[f"pass_judge_{tag}"] = mean([items[f]["pass_llm"] for f in sel])
                row[f"pass_exact_{tag}"] = mean([items[f]["pass_exact"] for f in sel])
                row[f"f1_{tag}"] = mean([items[f]["f1_llm"] for f in sel])
                row[f"arg_judge_{tag}"] = mean([items[f]["arg_llm"] for f in sel])
                row[f"arg_exact_{tag}"] = mean([items[f]["arg_exact"] for f in sel])
                if items_dn:
                    row[f"pass_judge_dropnone_{tag}"] = mean([items_dn[f]["pass_llm"] for f in sel if f in items_dn])
                    row[f"arg_judge_dropnone_{tag}"] = mean([items_dn[f]["arg_llm"] for f in sel if f in items_dn])
            row["response_judge"] = 100.0 * S["modes"]["tool_calls_llm"]["response_qual"]
            row["judge_calls"] = sum(m["judge"]["calls"] for m in S["modes"].values() if m.get("judge"))
            row["judge_ok"] = S.get("judge_ok")
            if items_dn:
                Sd = json.load(open(dn / "summary.json"))
                row["judge_calls"] += sum(m["judge"]["calls"] for m in Sd["modes"].values() if m.get("judge"))
                row["judge_ok"] = row["judge_ok"] and Sd.get("judge_ok")
            if agent.startswith("cascade"):
                mirror = Path(S["mirror"])
                pairs, pairs_clean = [], []
                for f in items:
                    rj = json.load(open(mirror / f / f"result_{S['provider']}.json"))
                    p = (norm(recs[f]["text"]), norm(" ".join(rj.get("turn_texts") or [])))
                    pairs.append(p)
                    if f not in failed:
                        pairs_clean.append(p)
                row["asr_wer_all"] = wer_stats(pairs)
                row["asr_wer_clean"] = wer_stats(pairs_clean)
            rows.append(row)
    # relative pass rates (judge, all items) vs original and vs vc_typical of the same agent
    for r in rows:
        for ref in ("original", "vc_typical"):
            base = next((x for x in rows if x["model_key"] == r["model_key"] and x["condition"] == ref), None)
            for k in ("pass_judge_all", "pass_exact_all", "pass_judge_dropnone_all"):
                if base and base.get(k) and r.get(k) is not None:
                    r[f"rel_{k}_vs_{ref}"] = r[k] / base[k]
    out = REPO / args.out
    json.dump(rows, open(out, "w"), indent=1)
    print_table(rows)
    stats = paired_stats(agents, conds, norm)
    json.dump(stats, open(str(out).replace(".json", "_stats.json"), "w"), indent=1)
    for k, v in stats["mcnemar"].items():
        print(f"McNemar {k}: lost {v[0]} gained {v[1]} p={v[2]:.3g}")
    for k, v in stats["no_call_types"].items():
        print(f"no-call {k}: {v}")
    for k, v in stats["cascade_wer_split"].items():
        print(f"WER split {k}: {v}")
    return 0


import re as _re
_NOT_UNDERSTOOD = _re.compile(r"(can't|cannot|couldn't|could not|unable to|didn't|did not|don't|do not) (quite )?(understand|catch|hear|make out)|"
                              r"(unclear|not clear|garbled|hard to (understand|hear)|not sure what you)", _re.I)
_ASK_BACK = _re.compile(r"(could|can|would) you (please )?(repeat|rephrase|clarify|say that again|provide|tell me|specify|confirm|let me know|share)|"
                        r"please (repeat|rephrase|clarify|provide|specify|confirm)|\?\s*$", _re.I)


def no_call_types(mirror: Path, provider: str) -> dict:
    """Among sessions with no tool call: did the agent say it could not understand, ask the user back
    (repeat/clarify/provide), or answer without calling a tool? (Regexes over the spoken transcript;
    'not understood' takes precedence.)"""
    n = 0
    c = {"no_call": 0, "not_understood": 0, "asked_back": 0, "answered_without_tool": 0}
    for f in sorted(mirror.glob(f"*/result_{provider}.json")):
        d = json.load(open(f))
        n += 1
        if d["actual_tool_calls"]:
            continue
        c["no_call"] += 1
        t = d.get("transcript") or ""
        if _NOT_UNDERSTOOD.search(t):
            c["not_understood"] += 1
        elif _ASK_BACK.search(t):
            c["asked_back"] += 1
        else:
            c["answered_without_tool"] += 1
    return {"n": n, **{k: round(100.0 * v / n, 1) if n else None for k, v in c.items()}}


def mcnemar(a: dict, b: dict):
    """Exact two-sided McNemar on paired booleans; returns (passed in a only, passed in b only, p)."""
    from math import comb
    keys = set(a) & set(b)
    n01 = sum(1 for k in keys if a[k] and not b[k])
    n10 = sum(1 for k in keys if b[k] and not a[k])
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)
    return n01, n10, p


def paired_stats(agents, conds, norm) -> dict:
    """McNemar on judge pass along original -> vc_typical -> mild -> moderate -> severe (per manifest
    version), original -> clean_tts, and v1 vs v2 per tier; plus the cascade pass rate split by the
    WER of its own transcript (<=10 % vs >10 %), generator failures removed."""
    import jiwer
    out = {"mcnemar": {}, "cascade_wer_split": {}, "no_call_types": {}}
    for agent in agents:
        for suffix, cond, sev, gen, man, vrows in conds:
            d = REPO / "results/fdb_v3" / f"{agent}_{suffix}"
            if (d / "summary.json").exists():
                S = json.load(open(d / "summary.json"))
                out["no_call_types"][f"{agent}_{suffix}"] = no_call_types(Path(S["mirror"]), S["provider"])
        P = {}
        for suffix, cond, sev, gen, man, vrows in conds:
            d = REPO / "results/fdb_v3" / f"{agent}_{suffix}"
            if (d / "summary.json").exists():
                P[suffix] = {f: v["pass_llm"] for f, v in per_item(d).items()}
        w = "_wf" if any(k.endswith("_wf") for k in P) else ""
        chains = [("original", "vc_typical_catts-exp025" + w), ("original", "clean_tts_qwen3tts-1.7b" + w)]
        for ver in ("", "_v2", "_v3"):
            tiers = ["vc_typical_catts-exp025" + w] + [f"vc_atypical-{t}_catts-exp025{ver}{w}" for t in ("mild", "moderate", "severe")]
            chains += list(zip(tiers, tiers[1:]))
        chains += [(f"vc_atypical-{t}_catts-exp025{w}", f"vc_atypical-{t}_catts-exp025_v2{w}") for t in ("mild", "moderate", "severe")]
        chains += [(f"vc_atypical-{t}_catts-exp025_v2{w}", f"vc_atypical-{t}_catts-exp025_v3{w}") for t in ("mild", "moderate", "severe")]
        for a, b in chains:
            if a in P and b in P:
                out["mcnemar"][f"{agent}: {a} -> {b}"] = mcnemar(P[a], P[b])
        if not agent.startswith("cascade"):
            continue
        for suffix, cond, sev, gen, man, vrows in conds:
            d = REPO / "results/fdb_v3" / f"{agent}_{suffix}"
            if not (d / "summary.json").exists():
                continue
            S = json.load(open(d / "summary.json"))
            items, flags = per_item(d), gen_flags(vrows)
            recs = {r["item_id"]: r for r in read_manifest(REPO / man)
                    if r["condition"] == cond and r["severity"] == sev and r["vc_model"] == gen}
            b = {"wer<=10": [], "wer>10": []}
            for f, v in items.items():
                if flags.get((f, cond, sev, gen)):
                    continue
                rj = json.load(open(Path(S["mirror"]) / f / f"result_{S['provider']}.json"))
                o = jiwer.process_words(norm(recs[f]["text"]), norm(" ".join(rj.get("turn_texts") or [])) or "<e>")
                w = (o.substitutions + o.deletions + o.insertions) / max(1, o.hits + o.substitutions + o.deletions)
                b["wer<=10" if w <= 0.10 else "wer>10"].append(v["pass_llm"])
            out["cascade_wer_split"][suffix] = {k: (len(x), round(100 * sum(x) / len(x), 1) if x else None) for k, x in b.items()}
    return out


def f(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


def print_table(rows):
    print("| Agent | Condition | Gen. | n (gen. fail) | Tool F1 | Arg judge / exact | Pass judge / exact | Pass judge, None dropped | Rel. pass vs original | Rel. pass vs vc_typical | Pass judge, gen. fails removed | Cascade ASR WER (all / clean) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        cond = r["condition"] + (f" {r['severity']}" if r["severity"] else "") + (" (v2)" if r["manifest"].endswith("_v2.jsonl") else (" (v3)" if r["manifest"].endswith("_v3.jsonl") else (" (v1 pilot)" if r["condition"] == "vc_atypical" else "")))
        print(f"| {r['agent']} | {cond} | {r['vc_model'] or 'real'} | {r['n']} ({r['n_gen_fail']}) | {f(r.get('f1_all'))} | "
              f"{f(r.get('arg_judge_all'))} / {f(r.get('arg_exact_all'))} | {f(r.get('pass_judge_all'))} / {f(r.get('pass_exact_all'))} | "
              f"{f(r.get('pass_judge_dropnone_all'))} | {f(r.get('rel_pass_judge_all_vs_original'), 2)} | "
              f"{f(r.get('rel_pass_judge_all_vs_vc_typical'), 2)} | {f(r.get('pass_judge_clean'))} | "
              f"{f(r.get('asr_wer_all'))} / {f(r.get('asr_wer_clean'))} |")


if __name__ == "__main__":
    raise SystemExit(main())
