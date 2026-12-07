"""Round-5 baseline tables from the judged tags of the fixed-state runs.

    python analysis/baselines_round5.py [--out results/reports/rl_baselines_round5_auto.md]

Per bed (FDB photo-v2 test, Ego4D test) and system:
  fixed request policies  tags agentic-<system>-fx<STATE>  (the state's requests forced, later requests refused)
  learned / prompted      tag  agentic-<system>            (the free request menu)
Judge accuracy (FDB: fdb_dn view, hbf.evaluate.eval_agentic.fdb_verdicts; Ego4D: v_judge, review != reject), requests and
price per episode (A 0.01, C 0.03, K 0.05, I 0.15; a free policy is charged for every request it makes, served or not,
as in the env; a fixed policy for the requests of its state; no charge mu, which is a training-only term), the best
single fixed state, the per-item oracle over the fixed states (cheapest passing state, else none), and scenario / video
clustered paired tests (analysis/paired_agentic.py: sign-flip permutation p, cluster-bootstrap 95% CI).
Self-flag (2026-11-27, B3; the voice agent's selfflag:<chain>, hbf/envs/policy.py): walk the chain I -> A over the
fixed states (none -> I -> AI); move to the next state while the episode FLAGS, i.e. ends with no tool call and either
says it did not understand / asks back (hbf.zeroshot.fdb_sweep regexes, unchanged) or made a request that was refused.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_agentic as PA  # noqa: E402

from hbf.common.io_utils import REPO, read_jsonl  # noqa: E402
from hbf.zeroshot.fdb_sweep import _ASK_BACK, _NOT_UNDERSTOOD  # noqa: E402
from hbf.evaluate.eval_agentic import fdb_verdicts, rows_root, scores_root, tier_of  # noqa: E402

PRICES = {"A": 0.01, "C": 0.03, "K": 0.05, "I": 0.15}
TAG_LETTER = {"transcript": "A", "picture": "I", "confirm": "C", "choose": "K"}
TIERS = ["typical", "mild", "moderate", "severe"]
ATYP = TIERS[1:]
FS = ["none", "A", "I", "AI", "AK", "AIK"]
ES = ["none", "A", "I", "AI", "AK", "IK", "AIK"]
# bed -> [(label, fixed-tag prefix | None, free tag | None, states)]
SYSTEMS = {
    "fdb": [("Qwen2.5-Omni base (zero-shot), agent rendering", "agentic-baseag", None, ["none", "A", "K", "AK", "I", "AI"]),
            ("Qwen2.5-Omni base (zero-shot), with menu", "agentic-base", "agentic-base", FS),
            ("Qwen2.5-Omni base (zero-shot), menu hidden", "agentic-basenm", None, ["none"]),
            ("SFT v3", "agentic-sft_v3", "agentic-sft_v3", FS),
            ("GRPO v3", "agentic-grpo_v3", "agentic-grpo_v3", FS),
            ("SFT v3c", "agentic-sft_v3c", "agentic-sft_v3c", FS),
            ("GRPO v3c", "agentic-grpo_v3c", "agentic-grpo_v3c", FS),
            ("No-request SFT v3nr (B2)", None, "agentic-sft_v3nr", []),
            ("Qwen3-Omni-30B (zero-shot)", "agentic-q3", "agentic-q3", FS),
            ("Cascade Whisper-v3 -> Qwen3.8-27B (zero-shot)", "agentic-casc", "agentic-casc", ["none", "A", "I", "AI"])],
    "ego4d": [("Qwen2.5-Omni base (zero-shot)", "agentic-base", "agentic-base", ES),
              ("SFT v2 (joint)", "agentic-sft_v2", "agentic-sft_v2", ES),
              ("GRPO l0.02 v2 (joint)", "agentic-grpo-l0.02_v2", "agentic-grpo-l0.02_v2", ES),
              ("SFT ego4", "agentic-sft_ego4", "agentic-sft_ego4", ES),
              ("GRPO ego4", "agentic-grpo_ego4", "agentic-grpo_ego4", ES),
              ("Qwen3-Omni-30B (zero-shot)", "agentic-q3", "agentic-q3", ES)],
}
PICTURE = {r["item_id"]: bool(r["image_path"])
           for r in read_jsonl(REPO / "manifests/images/fdb_v3_photo_v2.jsonl")}


def price_of(row: dict) -> float:
    """Free policy: every request turn is charged (unknown tag = the highest price), as FDBEnv.charge. Fixed policy:
    the requests of the state actually made (refused later requests are free)."""
    if row.get("forced_state") is not None:
        return sum(PRICES[c] for c in row["state"].replace("none", ""))
    return sum(PRICES.get(TAG_LETTER.get(t["action"]), max(PRICES.values())) for t in row["turns"] if t.get("action"))


def flag_of(row: dict) -> bool:
    """The episode flags trouble: no tool call, and it says it did not understand / asks back, or it made a request
    that was refused (fixed policies refuse later requests)."""
    if row.get("actual_tool_calls"):
        return False
    spoken = " ".join(t.get("text") or "" for t in row.get("turns") or [] if not t.get("action")) or row.get("prediction") or ""
    return bool(row.get("refused", 0) > 0 or _NOT_UNDERSTOOD.search(spoken) or _ASK_BACK.search(spoken))


_CACHE = {}


def load(tag: str, bed: str) -> dict:
    """(tier, item_id) -> {ok, req, price, state, refused, missing, err}; {} when the tag has no judged rows."""
    if (tag, bed) in _CACHE:
        return _CACHE[(tag, bed)]
    out = {}
    if bed == "fdb":
        fv = fdb_verdicts(tag, False)
        for f in sorted(rows_root(tag, False).glob("fdb_*.jsonl")):
            for r in read_jsonl(f):
                j = fv.get((r["cond_tag"], r["item_id"]))
                if j is None:
                    continue
                PA.CLUSTER[("fdb", r["item_id"])] = r.get("example_id") or r["item_id"].rsplit("_", 1)[0]
                out[(tier_of(r), r["item_id"])] = {"ok": bool(j), "req": r["n_requests"], "price": price_of(r),
                                                   "state": r["state"], "refused": r.get("refused", 0),
                                                   "missing": r.get("forced_missing", ""), "err": bool(r.get("error")),
                                                   "flag": flag_of(r)}
    else:
        from hbf.envs.ego4d_run import review_status
        rev = review_status()
        for r in read_jsonl(scores_root(tag, False) / "ego4d_scored.jsonl"):
            if r.get("v_judge") is None or "reject" in (rev.get(r["item_id"]),
                                                        rev.get(r["item_id"].replace("ego4d_cmd-", ""))):
                continue
            PA.CLUSTER[("ego4d", r["item_id"])] = r.get("video_uid") or r["item_id"]
            out[(tier_of(r), r["item_id"])] = {"ok": bool(r["v_judge"]), "req": r["n_requests"], "price": price_of(r),
                                               "state": r["state"], "refused": r.get("refused", 0),
                                               "missing": r.get("forced_missing", ""), "err": bool(r.get("error")),
                                               "stratum": r.get("stratum"), "flag": flag_of(r)}
    _CACHE[(tag, bed)] = out
    return out


def keys_of(d: dict, tiers, pred=None):
    return [k for k in d if k[0] in tiers and (pred is None or pred(k))]


def agg(d: dict, keys) -> dict | None:
    if not keys:
        return None
    n = len(keys)
    return {"n": n, "acc": 100 * sum(d[k]["ok"] for k in keys) / n, "req": sum(d[k]["req"] for k in keys) / n,
            "price": sum(d[k]["price"] for k in keys) / n}


def cell(a) -> str:
    return f"{a['acc']:.1f} ({a['req']:.2f}; {a['price']:.3f})" if a else "-"


def oracle(fixed: dict) -> dict:
    """Per (tier, item): the cheapest passing fixed state (ties: fewer requests), else state none."""
    keys = set.intersection(*[set(d) for d in fixed.values()]) if fixed else set()
    out = {}
    for k in keys:
        ok = [(d[k]["price"], d[k]["req"], s) for s, d in fixed.items() if d[k]["ok"]]
        if ok:
            p, q, s = min(ok)
            out[k] = {"ok": True, "req": q, "price": p, "state": s}
        else:
            base = fixed.get("none") or next(iter(fixed.values()))
            out[k] = {"ok": False, "req": base[k]["req"], "price": base[k]["price"], "state": "none"}
    return out


def selfflag(fixed: dict, chain: str = "IA") -> dict:
    """selfflag:<chain> over the fixed states: none -> (I) -> (AI); request the next one while the episode flags."""
    states = ["none"]
    for c in chain:
        nxt = "".join(sorted(states[-1].replace("none", "") + c, key="AIK".index))
        if nxt in fixed:
            states.append(nxt)
    if len(states) < 2 or "none" not in fixed:
        return {}
    keys = set.intersection(*[set(fixed[s]) for s in states])
    out = {}
    for k in keys:
        for s in states:
            if not fixed[s][k]["flag"]:
                break
        out[k] = {**fixed[s][k], "state": s}
    return out


def paired(a: dict, b: dict, bed: str, tiers, pred=None) -> str:
    """b - a on the shared keys: 'diff [CI], clustered p (wins/losses, n)'."""
    keys = sorted(k for k in set(a) & set(b) if k[0] in tiers and (pred is None or pred(k)))
    if not keys:
        return "-"
    A = {k: (a[k]["ok"], a[k]["req"]) for k in keys}
    B = {k: (b[k]["ok"], b[k]["req"]) for k in keys}
    w, l, _ = PA.mcnemar(A, B, keys)
    nc, cp, lo, hi = PA.clustered(A, B, keys, bed)
    d = 100 * (sum(B[k][0] for k in keys) - sum(A[k][0] for k in keys)) / len(keys)
    return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}], p {cp:.3g} ({w}/{l}, n {len(keys)}, {nc} clusters)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/reports/rl_baselines_round5_auto.md")
    a = ap.parse_args()
    L = ["# Round-5 baselines, auto-generated tables (analysis/baselines_round5.py)", "",
         "Cells: judge accuracy % (requests per episode; price per episode). Prices A 0.01, C 0.03, K 0.05, I 0.15. "
         "FDB judge = the fdb_dn view. Tests: b - a in points [cluster-bootstrap 95% CI], clustered sign-flip p "
         "(wins/losses, n episodes, clusters = FDB scenarios / Ego4D videos).", ""]
    summary = {}
    for bed, systems in SYSTEMS.items():
        L += [f"## {bed}", ""]
        data = {}
        for label, fx, free, states in systems:
            fixed = {s: load(f"{fx}-fx{s}", bed) for s in states} if fx else {}
            fixed = {s: d for s, d in fixed.items() if d}
            fr = load(free, bed) if free else {}
            data[label] = (fixed, fr)
            if not fixed and not fr:
                L += [f"### {label}: no judged rows yet", ""]
                continue
            L += [f"### {label}", "", "| policy | typical | mild | moderate | severe | atypical pooled | net atypical "
                  "(acc - 100 x price) |", "|---|---|---|---|---|---|---|"]

            def line(name, d):
                cs = [cell(agg(d, keys_of(d, [t]))) for t in TIERS]
                p = agg(d, keys_of(d, ATYP))
                return (f"| {name} | " + " | ".join(cs) + f" | {cell(p)} | "
                        + (f"{p['acc'] - 100 * p['price']:.1f}" if p else "-") + " |")
            for s, d in fixed.items():
                L.append(line(f"fixed {s}", d))
            orc = oracle(fixed) if fixed else {}
            best = best_net = None
            if fixed:
                pooled = {s: agg(d, keys_of(d, ATYP)) for s, d in fixed.items()}
                pooled = {s: p for s, p in pooled.items() if p}
                best = max(pooled, key=lambda s: (pooled[s]["acc"], -pooled[s]["price"]))
                best_net = max(pooled, key=lambda s: (pooled[s]["acc"] - 100 * pooled[s]["price"], -pooled[s]["price"]))
                L.append(line(f"**best fixed by accuracy = {best}**", fixed[best]))
                if best_net != best:
                    L.append(line(f"best fixed by net = {best_net}", fixed[best_net]))
                L.append(line("**oracle over the fixed states**", orc))
            sf = selfflag(fixed) if fixed else {}
            if sf:
                L.append(line("self-flag (chain I -> A over the fixed states)", sf))
            if fr:
                L.append(line("**free request menu (learned / prompted)**", fr))
            L.append("")
            summary[(bed, label)] = {"best": best, "best_net": best_net,
                                     "best_typ": agg(fixed[best], keys_of(fixed[best], ["typical"])) if best else None,
                                     "best_aty": agg(fixed[best], keys_of(fixed[best], ATYP)) if best else None,
                                     "orc_typ": agg(orc, keys_of(orc, ["typical"])) if orc else None,
                                     "orc_aty": agg(orc, keys_of(orc, ATYP)) if orc else None,
                                     "sf_typ": agg(sf, keys_of(sf, ["typical"])) if sf else None,
                                     "sf_aty": agg(sf, keys_of(sf, ATYP)) if sf else None,
                                     "free_typ": agg(fr, keys_of(fr, ["typical"])) if fr else None,
                                     "free_aty": agg(fr, keys_of(fr, ATYP)) if fr else None}
            if fixed and fr:
                L += ["Paired tests (free menu minus the fixed policy; same episodes):", ""]
                for nm, d in ([(f"best fixed {best}", fixed[best])]
                              + ([(f"best-net fixed {best_net}", fixed[best_net])] if best_net != best else [])
                              + [("oracle over fixed", orc)] + ([("self-flag", sf)] if sf else [])
                              + ([("fixed none", fixed["none"])] if "none" in fixed else [])):
                    L.append(f"- vs {nm}: atypical pooled {paired(d, fr, bed, ATYP)}; typical "
                             f"{paired(d, fr, bed, ['typical'])}")
                L.append("")
            if fr:
                st = collections.Counter(v["state"] for k, v in fr.items() if k[0] in ATYP)
                L += [f"Free-menu states on atypical episodes: {dict(st.most_common())}", ""]
            if fixed:
                ref = {s: (sum(v["refused"] > 0 for v in d.values()), sum(v["refused"] for v in d.values()), len(d),
                           dict(collections.Counter(v["missing"] for v in d.values() if v["missing"])),
                           sum(v["err"] for v in d.values())) for s, d in fixed.items()}
                L += ["Refused later requests (episodes with >= 1 / total refusals / episodes), requests of the state that "
                      "could not be served, model errors: "
                      + "; ".join(f"{s}: {r[0]} / {r[1]} / {r[2]}" + (f", skipped {r[3]}" if r[3] else "")
                                  + (f", errors {r[4]}" if r[4] else "") for s, r in ref.items()), ""]
            if bed == "fdb":
                L += ["With a picture (55 items) vs without (45 items), accuracy % (price):", "",
                      "| policy | typical: picture | typical: no picture | atypical: picture | atypical: no picture |",
                      "|---|---|---|---|---|"]
                pic = lambda k: PICTURE.get(k[1], False)  # noqa: E731
                nopic = lambda k: not PICTURE.get(k[1], False)  # noqa: E731

                def c2(x):
                    return f"{x['acc']:.1f} ({x['price']:.3f}; n {x['n']})" if x else "-"
                rows = [(f"fixed {s}", d) for s, d in fixed.items()]
                if orc:
                    rows.append(("oracle over fixed", orc))
                if fr:
                    rows.append(("free menu", fr))
                for nm, d in rows:
                    L.append(f"| {nm} | {c2(agg(d, keys_of(d, ['typical'], pic)))} | "
                             f"{c2(agg(d, keys_of(d, ['typical'], nopic)))} | {c2(agg(d, keys_of(d, ATYP, pic)))} | "
                             f"{c2(agg(d, keys_of(d, ATYP, nopic)))} |")
                L.append("")
                if fixed and fr:
                    L += [f"- free vs best fixed {best}, atypical: picture items {paired(fixed[best], fr, bed, ATYP, pic)}; "
                          f"no-picture items {paired(fixed[best], fr, bed, ATYP, nopic)}", ""]
        # cross-system comparisons

        def pick(label, which):
            fixed, fr = data.get(label, ({}, {}))
            if which == "free":
                return fr
            if which == "best":
                b = (summary.get((bed, label)) or {}).get("best")
                return fixed.get(b, {}) if b else {}
            if which == "oracle":
                return oracle(fixed) if fixed else {}
            if which == "oracle4":   # oracle over none / A / I / AI only (the cascade's states), for comparability
                return oracle({k: v for k, v in fixed.items() if k in ("none", "A", "I", "AI")}) if fixed else {}
            if which == "selfflag":
                return selfflag(fixed) if fixed else {}
            return fixed.get(which, {})
        Q3, CASC, NR = "Qwen3-Omni-30B (zero-shot)", "Cascade Whisper-v3 -> Qwen3.8-27B (zero-shot)", "No-request SFT v3nr (B2)"
        learned = (["SFT v3", "GRPO v3", "SFT v3c", "GRPO v3c"] if bed == "fdb"
                   else ["SFT v2 (joint)", "GRPO l0.02 v2 (joint)", "SFT ego4", "GRPO ego4"])
        zs = [(Q3, w) for w in ("none", "best", "oracle", "oracle4", "selfflag", "free")]
        if bed == "fdb":
            zs += [(CASC, w) for w in ("none", "best", "oracle", "selfflag", "free")] + [(NR, "free")]
        # B1-B3 summary block: b = the learned policy (free menu), a = the baseline
        L += [f"### {bed}: learned request policy (b, free menu) vs B2 / B3 baselines (a)", ""]
        for lb in learned:
            for la, wa in zs:
                da, db = pick(la, wa), pick(lb, "free")
                if da and db:
                    L.append(f"- b = {lb}, a = {la} [{wa}]: atypical pooled {paired(da, db, bed, ATYP)}; typical "
                             f"{paired(da, db, bed, ['typical'])}")
        L += ["", f"### {bed}: cross-system paired tests (b minus a)", ""]
        if bed == "fdb":
            comps = [("GRPO v3c", "free", "Qwen3-Omni-30B (zero-shot)", "best"),
                     ("GRPO v3c", "free", "Qwen3-Omni-30B (zero-shot)", "free"),
                     ("GRPO v3c", "free", "Qwen3-Omni-30B (zero-shot)", "none"),
                     ("GRPO v3c", "free", "Cascade Whisper-v3 -> Qwen3.8-27B (zero-shot)", "best"),
                     ("GRPO v3c", "free", "Cascade Whisper-v3 -> Qwen3.8-27B (zero-shot)", "none"),
                     ("GRPO v3", "free", "Qwen3-Omni-30B (zero-shot)", "best"),
                     ("GRPO v3", "free", "Cascade Whisper-v3 -> Qwen3.8-27B (zero-shot)", "best"),
                     ("Qwen2.5-Omni base (zero-shot), agent rendering", "none", "Qwen2.5-Omni base (zero-shot), menu hidden",
                      "none"),   # harness check: same model, audio, state; agent harness vs FDBEnv
                     ("Qwen2.5-Omni base (zero-shot), agent rendering", "none", "SFT v3", "none"),
                     ("Qwen2.5-Omni base (zero-shot), agent rendering", "none", "No-request SFT v3nr (B2)", "free"),
                     ("Qwen2.5-Omni base (zero-shot), agent rendering", "best", "SFT v3", "best"),
                     ("Qwen2.5-Omni base (zero-shot), with menu", "free", "SFT v3", "free"),
                     ("SFT v3", "none", "No-request SFT v3nr (B2)", "free"),
                     ("No-request SFT v3nr (B2)", "free", "SFT v3", "free"),
                     ("No-request SFT v3nr (B2)", "free", "GRPO v3", "free"),
                     ("No-request SFT v3nr (B2)", "free", "GRPO v3c", "free"),
                     ("SFT v3", "free", "GRPO v3", "free"), ("SFT v3c", "free", "GRPO v3c", "free"),
                     ("SFT v3", "best", "GRPO v3", "best"), ("SFT v3c", "best", "GRPO v3c", "best")]
        else:
            comps = [("GRPO ego4", "free", "Qwen3-Omni-30B (zero-shot)", "best"),
                     ("GRPO ego4", "free", "Qwen3-Omni-30B (zero-shot)", "free"),
                     ("GRPO l0.02 v2 (joint)", "free", "Qwen3-Omni-30B (zero-shot)", "best"),
                     ("Qwen2.5-Omni base (zero-shot)", "none", "SFT ego4", "none"),
                     ("Qwen2.5-Omni base (zero-shot)", "best", "SFT ego4", "best"),
                     ("Qwen2.5-Omni base (zero-shot)", "free", "SFT ego4", "free"),
                     ("SFT ego4", "free", "GRPO ego4", "free"), ("SFT v2 (joint)", "free", "GRPO l0.02 v2 (joint)", "free")]
        for la, wa, lb, wb in comps:
            da, db = pick(la, wa), pick(lb, wb)
            if not da or not db:
                continue
            na = f"{la} [{wa if wa != 'best' else 'best fixed ' + str(summary[(bed, la)]['best'])}]"
            nb = f"{lb} [{wb if wb != 'best' else 'best fixed ' + str(summary[(bed, lb)]['best'])}]"
            L.append(f"- a = {na}, b = {nb}: atypical pooled {paired(da, db, bed, ATYP)}; typical "
                     f"{paired(da, db, bed, ['typical'])}")
        L.append("")
    # headline
    L += ["## Headline: best fixed / oracle over fixed / free menu", "",
          "| bed | system | best fixed state | best fixed: typical | best fixed: atypical | oracle: typical | "
          "oracle: atypical | self-flag: typical | self-flag: atypical | free: typical | free: atypical |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (bed, label), s in summary.items():
        L.append(f"| {bed} | {label} | {s['best'] or '-'} | {cell(s['best_typ'])} | {cell(s['best_aty'])} | "
                 f"{cell(s['orc_typ'])} | {cell(s['orc_aty'])} | {cell(s['sf_typ'])} | {cell(s['sf_aty'])} | "
                 f"{cell(s['free_typ'])} | {cell(s['free_aty'])} |")
    text = "\n".join(L) + "\n"
    (REPO / a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
