# Failure analysis of the paper's results section. Run from the repo root: python analysis/failure_analysis.py
"""Failure analysis for sec:res-fail (read-only over existing result files; writes only next to this script).

    PYTHONPATH=. python analysis/failure_analysis.py [--out-dir <dir>]

FDB (photo-v2 test, audio v4; pooled atypical = mild + moderate + severe, 300 episodes, 79 scenario clusters):
  * episode outcome: pass / no tool call / wrong function set (FDB tool-selection check fails) / right functions but a
    wrong argument (judge rejects >= 1 call);
  * per expected argument: correct / wrong value / missing. The judge (gpt-oss-120b, FDB's llm_judge_argument) grades each
    CALL as a whole (tool_calls_llm.json details). An argument of a judge-passed call is correct; in a judge-failed call
    each argument is attributed with the round-5 rule matcher (hbf.grpo.reward_agentic.value_match / dynamic_ok): missing
    key -> missing, rule mismatch -> wrong; if every expected argument rule-matches, the failure is put on the invented
    extra argument(s) when there are any, otherwise ("judge-only" failures) on all non-dynamic arguments of the call
    (counted and reported);
  * argument types from the 12 FDB tool schemas (IDS, NAMES, CHOICES, NUMBERS/DATES, CHAINED = $RESULT references);
  * hallucinated argument = an emitted argument (key, value) of any logged call that is NOT correct (wrong value, an
    extra key the reference lacks, or any argument of an unexpected call) AND whose value occurs in none of: the
    reference text of the utterance (what the user said), the hypotheses of the four recognisers on that clip (what any
    transcript could have shown), the values printed on the item's picture (gold and decoy; user-choice values are never drawn), the values returned by the
    episode's earlier mock-API calls, or the tool's default. Spoken-form matching = oracle_agentic._said_arg (number
    words -> digits, closed-vocabulary patterns of the FDB generator).
Ego4D / VoiceCmd: qualitative episodes; VoiceCmd also invalid-entity calls (simulator rejects a named entity).
Paired tests: analysis/paired_agentic.clustered (scenario-clustered sign-flip p + cluster-bootstrap 95 % CI, 20000 draws).
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis"))
import numpy as np  # noqa: E402
import paired_agentic as PA  # noqa: E402

from hbf.envs.request_tools import ASRCache  # noqa: E402
from hbf.common.io_utils import DATA_DIR, read_jsonl  # noqa: E402
from hbf.grpo import reward_agentic as RA  # noqa: E402
from hbf.labels.oracle_agentic import _said, _said_arg  # noqa: E402

ATYP = ("mild", "moderate", "severe")
TIERS = ("typical",) + ATYP
ASRS = ["parakeet-sapc-soup", "parakeet-sapc12-syn", "parakeet-unified-en", "whisper-large-v3"]
FDB_TAGS = {
    "base_none": "agentic-baseft-fxnone",
    "base_AI": "agentic-baseft-fxAI",
    "sft_v3c": "agentic-sft_v3c",
    "sft_v3c_AI": "agentic-sft_v3c-fxAI",
    "grpo_v3c": "agentic-grpo_v3c",
    "grpo_v3c_AI": "agentic-grpo_v3c-fxAI",
    "r5b": "r5test-fdbsft_s60",      # final FDB policy (shared reward); dropped by --variant v3c
    "r5b_AI": "r5test-fdbsft_s60-fxAI",
}
MANI = {"typical": "manifests/conditions/fdb_v3_vc_typical_catts-exp025_v1.jsonl",
        "mild": "manifests/conditions/fdb_v3_vc_atypical_mild_catts-exp025_v3.jsonl",
        "moderate": "manifests/conditions/fdb_v3_vc_atypical_moderate_catts-exp025_v4.jsonl",
        "severe": "manifests/conditions/fdb_v3_vc_atypical_severe_catts-exp025_v4.jsonl"}
# Optional: items whose test audio changed after a tag was run (re-run rows live in <tag>-v4delta). Tags run on
# the released test sets need none of this.
_ROLL_F = REPO / "results/test_sets_v4_changed.jsonl"
ROLL = ({(r["tier"], r["item_id"]) for r in read_jsonl(_ROLL_F) if r["bed"] == "fdb" and r["rollout"]}
        if _ROLL_F.exists() else set())

IDS = {"order_id", "doc_number", "product_id"}
NAMES = {"passenger_name", "city", "destination", "destination_address", "origin_address", "query"}
CHOICES = {"card_type", "from_currency", "to_currency", "bill_type", "source_account", "doc_type", "mode",
           "filter_name", "pets_allowed", "category"}
NUMDATE = {"amount", "max_price", "bedrooms", "quantity", "date"}


def arg_type(fn: str, k: str, v) -> str:
    if isinstance(v, str) and v.startswith("$"):
        return "chained"
    if k in IDS:
        return "id"
    if k in NAMES:
        return "name"
    if k in CHOICES:
        return "choice"
    if k in NUMDATE:
        return "numdate"
    if fn == "update_search_filter" and k == "value":
        if isinstance(v, bool) or str(v).lower() in ("true", "false"):
            return "choice"
        return "numdate" if RA._num(v) is not None else "name"
    return "other"


# ----------------------------------------------------------------------------- FDB data
def fdb_items():
    recs = {}
    for t, m in MANI.items():
        for r in read_jsonl(REPO / m):
            recs[(t, r["item_id"])] = r
    photo = {r["item_id"]: r for r in read_jsonl(REPO / "manifests/images/fdb_v3_photo_v2.jsonl")}
    return recs, photo


_ASR = None


def hyps(audio_path: str) -> dict:
    global _ASR
    if _ASR is None:
        _ASR = {n: ASRCache(n) for n in ASRS}
    return {n: c.get(audio_path) for n, c in _ASR.items()}


def judged(tag: str) -> dict:
    """(cond_tag, folder) -> (tool_calls_llm scenario result, pass verdict)."""
    out = {}
    root = DATA_DIR / "rl_scores" / tag / "fdb_dn"
    for d in sorted(root.glob("*")):
        s, p, t = d / "summary.json", d / "pass_rate_llm.json", d / "tool_calls_llm.json"
        if not (s.exists() and p.exists() and t.exists()):
            continue
        summ = json.load(open(s))
        if not summ.get("judge_ok"):
            continue
        folders = summ["folders"]
        if isinstance(folders, str):
            raise SystemExit(f"folders not a list in {s}")
        pr = json.load(open(p))["scenario_results"]
        tc = json.load(open(t))["scenario_results"]
        assert len(folders) == len(pr) == len(tc), d
        for f, a, b in zip(folders, tc, pr):
            assert a["scenario_id"] == b["scenario_id"] == f.rsplit("_", 1)[0], (d, f)
            out[(d.name, f)] = (a, bool(b["passed"]), b)
    return out


def tier_of(r):
    return r.get("severity") or "typical"


def episodes(tag: str) -> dict:
    """(tier, item) -> {row, tc, passed, src}; with ROLL, changed items come from <tag>-v4delta (r5test tags are v4-native)."""
    def one(t):
        J = judged(t)
        out = {}
        for f in sorted((REPO / "results/raw" / f"rl-{t}").glob("fdb_*.jsonl")):
            for r in read_jsonl(f):
                k = (tier_of(r), r["item_id"])
                j = J.get((r["cond_tag"], r["item_id"]))
                if j is None:
                    if r.get("actual_tool_calls"):
                        continue   # unscored episode with calls: leave out (none expected)
                    out[k] = {"row": r, "tc": None, "passed": False, "pr": None, "src": "no_call_fallback"}
                    continue
                out[k] = {"row": r, "tc": j[0], "passed": j[1], "pr": j[2], "src": t}
        return out
    eps = one(tag)
    if ROLL and not tag.startswith("r5test"):
        dt = (tag.rsplit("-fx", 1)[0] + "-v4delta-fx" + tag.rsplit("-fx", 1)[1]) if "-fx" in tag else tag + "-v4delta"
        delta = one(dt)
        for k in ROLL:
            eps.pop(k, None)
            if k in delta:
                eps[k] = delta[k]
    return eps


def flat_values(objs) -> set:
    vals = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif o is not None:
            vals.add(RA._str(o))
    for o in objs:
        walk(o)
    return vals


def _sq(x) -> str:
    return re.sub(r"[^a-z0-9]", "", RA._str(_a2d(str(x))))


def _ratio(a: str, b: str) -> float:
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


_ORD = {"first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th", "fifth": "5th", "sixth": "6th",
        "seventh": "7th", "eighth": "8th", "ninth": "9th", "tenth": "10th"}


def _a2d(t: str) -> str:
    from text_to_num import alpha2digit
    try:
        return alpha2digit(t.lower(), "en")
    except Exception:  # noqa: BLE001
        return t


def lenient_match(e, a) -> bool:
    """value_match, or (strings) equal after number words -> digits and dropping street-type words
    ("coffee shop on 5th" == "coffee shop on Fifth Street")."""
    if RA.value_match(e, a):
        return True
    if not isinstance(e, str) or not isinstance(a, str):
        return False
    drop = {"street", "avenue", "road", "st", "ave", "rd"}
    f = lambda x: " ".join(w for w in RA._str(_a2d(x)).split() if w not in drop)  # noqa: E731
    return bool(f(e)) and f(e) == f(a)


def grounded(fn, k, v, texts, pic_vals, prior_vals, truths=()) -> str | None:
    """Name of the first source that contains value v, else None."""
    if v is None:
        return "none"
    dflt = RA_DEFAULTS().get(fn, {})
    if k in dflt and dflt[k] is not None and RA.value_match(dflt[k], v):
        return "default"
    for name, t in texts:
        if not t:
            continue
        try:
            if _said_arg(t, fn, k, v) or (isinstance(v, (int, float)) and not isinstance(v, bool) and _said(t, v)):
                return name
        except Exception:  # noqa: BLE001
            pass
        if isinstance(v, bool) or str(v).lower() in ("true", "false"):
            if re.search(r"\b(pet|pets|dog|cat|allow)", t.lower()):
                return name
        dv = RA._date(v) if isinstance(v, str) else None
        if dv:   # "2025-07-25" is grounded by "july twenty fifth" (month + day in the text, any year)
            mons = [m for m, i in RA.MONTHS.items() if i == dv[0] and len(m) > 3]
            t2 = _a2d(t)
            if any(re.search(rf"\b{m}\s+(the\s+)?{dv[1]}(st|nd|rd|th)?\b", t2) or
                   re.search(rf"\b{dv[1]}(st|nd|rd|th)?\s+of\s+{m}\b", t2) for m in mons):
                return name
    for pv in pic_vals:
        if RA.value_match(pv, v) or RA._str(pv).replace(" ", "") == RA._str(v).replace(" ", ""):
            return "picture"
    if RA._str(v) and RA._str(v) in prior_vals:
        return "tool_result"
    # near-miss (a mishearing / misreading, not an invention): character similarity >= 0.8 to the true value, a
    # picture value, or a same-length word window of a source text (strings of >= 4 characters only)
    sv = _sq(v)
    if isinstance(v, str) and len(sv) >= 4:
        for tv in truths + list(pic_vals):
            if _ratio(sv, _sq(tv)) >= 0.8:
                return "near"
        nw = max(1, len(RA._str(v).split()))
        for name, t in texts:
            w = RA._str(_a2d(t or "")).split()
            for s in range(0, max(1, len(w) - nw + 1)):
                if _ratio(sv, "".join(w[s:s + nw])) >= 0.8:
                    return "near"
    return None


_DEF = None


def RA_DEFAULTS():
    global _DEF
    if _DEF is None:
        from hbf.envs import fdb_access_tools as FA
        _DEF = FA.DEFAULTS
    return _DEF


def analyse_episode(tier, item, ep, rec, photo):
    row = ep["row"]
    calls = [{"function": c["function"], "args": {a: v for a, v in (c.get("args") or {}).items()
                                                 if v is not None and a not in ("timestamp_start", "timestamp_end")}}
             for c in row.get("actual_tool_calls") or []]
    expected = rec["reference"]
    res = RA.mock_results(calls) if calls else []
    # outcome
    if ep["passed"]:
        outcome = "pass"
    elif not calls:
        outcome = "no_call"
    else:
        exp_n = sorted(c["function"] for c in expected)
        act_n = sorted(c["function"] for c in calls)
        outcome = "wrong_function" if exp_n != act_n else "wrong_argument"
    # pairing expected -> actual (FIFO per function, as FDB's evaluators)
    by = collections.defaultdict(list)
    for j, c in enumerate(calls):
        by[c["function"]].append(j)
    pair = []
    for c in expected:
        pair.append(by[c["function"]].pop(0) if by[c["function"]] else None)
    tc_details = (ep["tc"] or {}).get("metrics", {}).get("argument_acc", {}).get("details") if ep["tc"] else None
    if ep["tc"] is not None:
        assert tc_details is not None and len(tc_details) == len(expected), (item, tier)
    args_out, judge_only = [], 0
    fail_kinds = collections.Counter()
    matched_actual = {}
    for i, c in enumerate(expected):
        j = pair[i]
        a_args = calls[j]["args"] if j is not None else None
        det = tc_details[i] if tc_details else None
        jpass = bool(det and det.get("score") == 1.0)
        if det is not None and j is not None:
            # sanity: the judge saw the same actual args (dropnone mirror)
            assert det.get("actual_args") is not None
        prior = [r for r in res[:j] if r is not None] if j is not None else []
        st = {}
        for k, e in c.get("args", {}).items():
            if j is None:
                st[k] = "missing_call"
            elif jpass:
                st[k] = "correct"
            elif k not in a_args:
                st[k] = "missing_key"
            elif isinstance(e, str) and e.startswith("$"):
                st[k] = "correct" if RA.dynamic_ok(e, a_args.get(k), prior) else "wrong"
            else:
                st[k] = "correct" if lenient_match(e, a_args.get(k)) else "wrong"
        extras = RA.extra_args(c["function"], c.get("args", {}), a_args) if a_args is not None else []
        if j is not None and not jpass:
            fail_kinds["judge_failed_calls"] += 1
            fail_kinds["rule_found_bad_arg" if any(s != "correct" for s in st.values())
                       else ("extra_only" if extras else "judge_only")] += 1
        if j is not None and jpass:
            fail_kinds["judge_passed_calls"] += 1
            fail_kinds["judge_passed_rule_disagrees"] += any(
                not (isinstance(e, str) and e.startswith("$")) and not lenient_match(e, a_args.get(k))
                for k, e in c.get("args", {}).items())
        if j is not None and not jpass and all(s == "correct" for s in st.values()) and not extras:
            judge_only += 1
            for k, e in c.get("args", {}).items():
                if not (isinstance(e, str) and e.startswith("$")):
                    st[k] = "wrong_judge_only"
        if j is not None:
            matched_actual[j] = (i, st, jpass, extras)
        for k, e in c.get("args", {}).items():
            args_out.append({"fn": c["function"], "k": k, "exp": e, "act": (a_args or {}).get(k),
                             "type": arg_type(c["function"], k, e), "status": st[k],
                             "ok": st[k] == "correct", "on_picture": k in ((photo.get(item) or {}).get("meta") or {}).get(
                                 "picture_args", []), "call": i})
    # emitted arguments + hallucination
    pmeta = (photo.get(item) or {}).get("meta") or {}
    pic_vals = [v["value"] for v in (pmeta.get("image_origin") or {}).get("values", [])
                if v["kind"] in ("gold", "distractor")] if photo.get(item, {}).get(
        "image_path") else []
    decoys = [v["value"] for v in (pmeta.get("image_origin") or {}).get("values", []) if v["kind"] == "distractor"]
    hy = hyps(rec["audio_path"])
    texts = [("said", rec["text"])] + [(f"asr:{n}", h) for n, h in hy.items()]
    emitted = []
    for j, c in enumerate(calls):
        prior_vals = flat_values([r for r in res[:j] if r is not None])
        m = matched_actual.get(j)
        for k, v in c["args"].items():
            if m is None:
                status = "unexpected_call"
            else:
                i, st, jpass, extras = m
                if k in st:
                    status = st[k]
                elif k in extras:
                    status = "extra"
                else:
                    status = "extra_default" if not jpass else "correct_extra"
            ok = status in ("correct", "correct_extra", "extra_default")
            truths = [x["args"].get(k) for x in expected if x["function"] == c["function"] and k in x.get("args", {})]
            src = grounded(c["function"], k, v, texts, pic_vals, prior_vals, [t for t in truths if t is not None])
            decoy = any(RA.value_match(d, v) for d in decoys) if decoys else False
            emitted.append({"fn": c["function"], "k": k, "v": v, "type": arg_type(c["function"], k, v), "status": status, "ok": ok, "source": src,
                            "decoy": decoy, "halluc": (not ok) and src is None})
    st_ = row.get("state") or "none"
    return {"tier": tier, "item": item, "outcome": outcome, "passed": ep["passed"], "args": args_out,
            "emitted": emitted, "judge_only": judge_only, "fail_kinds": fail_kinds, "state": st_, "picture": bool(photo.get(item, {}).get("image_path")),
            "pic_served": "I" in st_.replace("none", ""), "n_req": row.get("n_requests", 0)}


# ----------------------------------------------------------------------------- stats
def ci_rate(per_cluster_num, per_cluster_den, nb=20000, seed=0):
    num = np.array(per_cluster_num, float)
    den = np.array(per_cluster_den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(nb, len(num)))
    r = 100 * num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def paired(A: dict, B: dict, bed: str) -> dict:
    """b - a on shared keys; values are numbers (0/1 or counts) -> diff (points, i.e. x100 / n), CI, p."""
    keys = sorted(set(A) & set(B))
    if not keys:
        return {"n": 0}
    a = {k: (A[k], 0) for k in keys}
    b = {k: (B[k], 0) for k in keys}
    nc, p, lo, hi = PA.clustered(a, b, keys, bed)
    d = 100 * (sum(B[k] for k in keys) - sum(A[k] for k in keys)) / len(keys)
    return {"n": len(keys), "clusters": nc, "a": 100 * sum(A[k] for k in keys) / len(keys),
            "b": 100 * sum(B[k] for k in keys) / len(keys), "diff": d, "lo": lo, "hi": hi, "p": p}


def fmt_p(p):
    return f"{p:.3f}" if p >= 0.001 else "<.001"


# ----------------------------------------------------------------------------- main FDB
def fdb_main(out: dict):
    recs, photo = fdb_items()
    for (t, i), r in recs.items():
        PA.CLUSTER[("fdb", i)] = r["meta"]["example_id"]
    # cross-check the pass verdicts against the merged v4 rows (old tags) / the report numbers
    v4 = collections.defaultdict(dict)
    _v4f = REPO / "results/rl_baselines_round5_v4_rows.jsonl.gz"   # optional merged rows (see lit_compare.V4ROWS)
    if _v4f.exists():
        with gzip.open(_v4f, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["bed"] == "fdb":
                    v4[r["tag"]][(r["tier"], r["item_id"])] = bool(r["ok"])
    A = {}
    for name, tag in FDB_TAGS.items():
        eps = episodes(tag)
        an = {}
        for k, ep in eps.items():
            an[k] = analyse_episode(k[0], k[1], ep, recs[k], photo)
        A[name] = an
        ak = [k for k in an if k[0] in ATYP]
        acc = 100 * sum(an[k]["passed"] for k in ak) / len(ak)
        agree = None
        if tag in v4:
            sk = [k for k in ak if k in v4[tag]]
            agree = sum(an[k]["passed"] == v4[tag][k] for k in sk), len(sk)
        out.setdefault("fdb_check", {})[name] = {"tag": tag, "n_atyp": len(ak), "acc_atyp": round(acc, 2),
                                                 "agree_v4rows": agree,
                                                 "judge_only_calls": sum(an[k]["judge_only"] for k in ak),
                                                 "call_attribution": dict(sum((an[k]["fail_kinds"] for k in ak),
                                                                              collections.Counter()))}
        print(name, tag, len(ak), f"{acc:.1f}", agree, flush=True)
    return A, recs, photo


def summarise_fdb(A, out):
    res = {}
    for name, an in A.items():
        ak = [k for k in an if k[0] in ATYP]
        oc = collections.Counter(an[k]["outcome"] for k in ak)
        # per type
        types = collections.defaultdict(lambda: [0, 0])
        types_pic = collections.defaultdict(lambda: [0, 0])
        stat = collections.Counter()
        for k in ak:
            for a in an[k]["args"]:
                for key in (a["type"], "all_static" if a["type"] != "chained" else None):
                    if key:
                        types[key][0] += a["ok"]
                        types[key][1] += 1
                pk = ("pic" if an[k]["picture"] else "nopic") + ":" + a["type"]
                types_pic[pk][0] += a["ok"]
                types_pic[pk][1] += 1
                if a["type"] != "chained":
                    stat[a["status"]] += 1
        em = [e for k in ak for e in an[k]["emitted"]]
        n_em = len(em)
        n_h = sum(e["halluc"] for e in em)
        wrong = [e for e in em if not e["ok"]]
        wsrc = collections.Counter(("decoy" if e["decoy"] else (e["source"].split(":")[0] if e["source"] else "none"))
                                   for e in wrong)
        wstat = collections.Counter(e["status"] for e in wrong)
        hstat = collections.Counter(e["status"] for e in em if e["halluc"])
        # cluster CI of the hallucination rate
        cn, cd = collections.defaultdict(int), collections.defaultdict(int)
        for k in ak:
            c = PA.CLUSTER[("fdb", k[1])]
            cn[c] += sum(e["halluc"] for e in an[k]["emitted"])
            cd[c] += len(an[k]["emitted"])
        cl = sorted(cd)
        lo, hi = ci_rate([cn[c] for c in cl], [cd[c] for c in cl])
        res[name] = {
            "n_episodes": len(ak), "acc": 100 * oc["pass"] / len(ak),
            "outcomes": dict(oc), "outcomes_pct": {o: round(100 * v / len(ak), 1) for o, v in oc.items()},
            "arg_acc_by_type": {t: {"acc": round(100 * v[0] / v[1], 1), "n": v[1]} for t, v in types.items()},
            "arg_acc_by_picture_type": {t: {"acc": round(100 * v[0] / v[1], 1), "n": v[1]}
                                        for t, v in sorted(types_pic.items())},
            "static_arg_status": dict(stat),
            "emitted_args": n_em, "halluc_args": n_h, "halluc_rate_pct": round(100 * n_h / max(n_em, 1), 2),
            "halluc_rate_ci": [round(lo, 2), round(hi, 2)],
            "halluc_per_100_episodes": round(100 * n_h / len(ak), 1),
            "episodes_with_halluc": sum(any(e["halluc"] for e in an[k]["emitted"]) for k in ak),
            "wrong_emitted": len(wrong), "wrong_emitted_by_source": dict(wsrc), "wrong_emitted_by_status": dict(wstat),
            "halluc_by_status": dict(hstat),
            "emitted_by_type": dict(collections.Counter(e["type"] for e in em)),
            "halluc_by_type": dict(collections.Counter(e["type"] for e in em if e["halluc"])),
            "halluc_rate_open_pct": round(100 * sum(e["halluc"] for e in em if e["type"] != "choice") /
                                          max(1, sum(e["type"] != "choice" for e in em)), 2),
            "decoy_copies": sum(e["decoy"] and not e["ok"] for e in em),
            "decoy_copies_pic_served": sum(e["decoy"] and not e["ok"] for k in ak if an[k]["pic_served"]
                                           for e in an[k]["emitted"]),
        }
    out["fdb"] = res
    # paired comparisons
    comps = [("base_AI", "grpo_v3c"), ("base_AI", "r5b"), ("sft_v3c", "grpo_v3c"), ("grpo_v3c", "r5b"),
             ("base_AI", "grpo_v3c_AI"), ("base_none", "grpo_v3c"), ("base_AI", "sft_v3c"), ("grpo_v3c_AI", "grpo_v3c"),
             ("r5b_AI", "r5b"), ("sft_v3c_AI", "grpo_v3c_AI")]
    P = {}
    for a, b in comps:
        if a not in A or b not in A:
            continue
        ka = [k for k in A[a] if k[0] in ATYP]
        entry = {}
        # per-type argument accuracy: keys (tier, item, argindex)
        for typ in ("id", "name", "choice", "numdate", "chained", "all_static"):
            def argmap(an):
                d = {}
                for k in ka:
                    if k not in an:
                        continue
                    for idx, x in enumerate(an[k]["args"]):
                        if typ == x["type"] or (typ == "all_static" and x["type"] != "chained"):
                            d[(k[0], k[1], idx)] = int(x["ok"])
                return d
            entry[f"argacc_{typ}"] = paired(argmap(A[a]), argmap(A[b]), "fdb")
        h = lambda an: {k: sum(e["halluc"] for e in an[k]["emitted"]) for k in ka if k in an}  # noqa: E731
        hb = lambda an: {k: int(any(e["halluc"] for e in an[k]["emitted"])) for k in ka if k in an}  # noqa: E731
        entry["halluc_per_episode"] = paired(h(A[a]), h(A[b]), "fdb")
        entry["episodes_with_halluc"] = paired(hb(A[a]), hb(A[b]), "fdb")
        for o in ("no_call", "wrong_function", "wrong_argument", "pass"):
            om = lambda an: {k: int(an[k]["outcome"] == o) for k in ka if k in an}  # noqa: E731
            entry[f"outcome_{o}"] = paired(om(A[a]), om(A[b]), "fdb")
        P[f"{b} - {a}"] = entry
    out["fdb_paired"] = P


def ratio_paired(A: dict, B: dict, num, den, nb=20000, seed=0, bed="fdb") -> dict:
    """Paired, scenario-clustered test of a RATIO (sum num / sum den) between systems a and b on shared episodes:
    cluster-bootstrap 95 % CI of rate_b - rate_a, and a within-cluster label-swap permutation p."""
    keys = sorted(set(A) & set(B))
    cl = collections.defaultdict(lambda: [0, 0, 0, 0])
    for k in keys:
        c = cl[PA.CLUSTER[(bed, k[1])]]
        c[0] += num(A[k]); c[1] += den(A[k]); c[2] += num(B[k]); c[3] += den(B[k])
    x = np.array(list(cl.values()), float)
    rate = lambda m: 100 * (m[..., 2].sum(-1) / np.maximum(m[..., 3].sum(-1), 1) - m[..., 0].sum(-1) /  # noqa: E731
                            np.maximum(m[..., 1].sum(-1), 1))
    obs = float(rate(x))
    rng = np.random.default_rng(seed)
    bt = rate(x[rng.integers(0, len(x), size=(nb, len(x)))])
    sw = rng.integers(0, 2, size=(nb, len(x)))[..., None].astype(bool)
    xs = np.where(sw, x[:, [2, 3, 0, 1]][None], x[None])
    perm = rate(xs)
    p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-9) + 1) / (nb + 1))
    ra = 100 * x[:, 0].sum() / max(x[:, 1].sum(), 1)
    rb = 100 * x[:, 2].sum() / max(x[:, 3].sum(), 1)
    return {"n_episodes": len(keys), "clusters": len(x), "a": round(ra, 2), "b": round(rb, 2), "den_a": int(x[:, 1].sum()),
            "den_b": int(x[:, 3].sum()), "num_a": int(x[:, 0].sum()), "num_b": int(x[:, 2].sum()), "diff": round(obs, 2),
            "lo": round(float(np.percentile(bt, 2.5)), 2), "hi": round(float(np.percentile(bt, 97.5)), 2), "p": p}


def extra_fdb(A, recs, out):
    res = {}
    for name, an in A.items():
        ak = [k for k in an if k[0] in ATYP]
        tp = collections.defaultdict(lambda: [0, 0])
        served = collections.defaultdict(lambda: [0, 0])
        rb = collections.Counter()
        for k in ak:
            e = an[k]
            rd = (recs[k]["meta"].get("state_rollback_details") or {})
            orig = rd.get("original_param") or {}
            for a in e["args"]:
                key = f"{a['type']}:{'picture' if a['on_picture'] else 'speech_only'}"
                tp[key][0] += a["ok"]
                tp[key][1] += 1
                if a["on_picture"]:
                    sk = "pic_served" if e["pic_served"] else "pic_not_served"
                    served[sk][0] += a["ok"]
                    served[sk][1] += 1
                if a["k"] in orig:
                    rb["rollback_args"] += 1
                    rb["rollback_correct"] += a["ok"]
                    if a["act"] is not None and not a["ok"] and RA.value_match(orig[a["k"]], a["act"]):
                        rb["rollback_took_original"] += 1
        res[name] = {"by_type_and_source": {t: {"acc": round(100 * v[0] / v[1], 1), "n": v[1]} for t, v in sorted(tp.items())},
                     "picture_args_by_served": {t: {"acc": round(100 * v[0] / v[1], 1), "n": v[1]} for t, v in served.items()},
                     "self_correction": dict(rb)}
    out["fdb_extra"] = res
    R = {}
    for a, b in [("base_AI", "sft_v3c"), ("base_AI", "grpo_v3c"), ("base_AI", "r5b"), ("sft_v3c", "grpo_v3c"),
                 ("grpo_v3c", "r5b"), ("base_AI", "grpo_v3c_AI"), ("base_none", "grpo_v3c")]:
        if a not in A or b not in A:
            continue
        ka = {k: A[a][k] for k in A[a] if k[0] in ATYP}
        kb = {k: A[b][k] for k in A[b] if k[0] in ATYP}
        R[f"{b} - {a}"] = {
            "halluc_rate_per_emitted_arg": ratio_paired(ka, kb, lambda e: sum(x["halluc"] for x in e["emitted"]),
                                                        lambda e: len(e["emitted"])),
            "halluc_rate_open_values": ratio_paired(
                ka, kb, lambda e: sum(x["halluc"] for x in e["emitted"] if x["type"] != "choice"),
                lambda e: sum(x["type"] != "choice" for x in e["emitted"])),
            "wrong_rate_per_emitted_arg": ratio_paired(ka, kb, lambda e: sum(not x["ok"] for x in e["emitted"]),
                                                       lambda e: len(e["emitted"]))}
    out["fdb_ratio_paired"] = R


# ----------------------------------------------------------------------------- qualitative FDB
def fdb_qual(A, recs, photo, out):
    hy_cache = {}
    cands = {"success": [], "failure": []}
    an = A[QUAL_SYSTEM]
    for k, e in sorted(an.items()):
        if k[0] not in ("moderate", "severe"):
            continue
        rec = recs[k]
        h = hy_cache.setdefault(rec["audio_path"], hyps(rec["audio_path"]))
        sapc = h.get("parakeet-sapc-soup")
        row_tc = e
        base = A["base_AI"].get(k)
        info = {"tier": k[0], "item": k[1], "said": rec["text"], "sapc": sapc, "state": e["state"],
                "outcome": e["outcome"], "picture": e["picture"],
                "picture_args": (photo[k[1]]["meta"] or {}).get("picture_args"),
                "decoys": [v["value"] for v in ((photo[k[1]]["meta"] or {}).get("image_origin") or {}).get("values", [])
                           if v["kind"] == "distractor"],
                "expected": rec["reference"],
                "emitted": [(x["fn"], x["k"], x["v"], x["status"], x["source"], x["decoy"]) for x in e["emitted"]],
                "base_AI_outcome": base["outcome"] if base else None,
                "grpo_v3c_outcome": A["grpo_v3c"][k]["outcome"] if k in A["grpo_v3c"] else None}
        # success: picture served, passed, and the sapc transcript lacks some picture arg value
        if e["passed"] and e["pic_served"] and e["picture"]:
            miss = [a for a in e["args"] if a["on_picture"] and not _said_arg(sapc or "", a["fn"], a["k"], a["exp"])]
            if miss:
                info["picture_fixed"] = [(a["k"], a["exp"]) for a in miss]
                cands["success"].append(info)
        if not e["passed"] and e["picture"]:
            if any(x["decoy"] and not x["ok"] for x in e["emitted"]) or not e["pic_served"]:
                info["decoy_or_skip"] = "decoy" if any(x["decoy"] and not x["ok"] for x in e["emitted"]) else "skipped"
                cands["failure"].append(info)
    out["fdb_qual_candidates"] = cands


# ----------------------------------------------------------------------------- Ego4D
def ego_qual(out):
    tag = "agentic-grpo_r5ego4"
    rows = read_jsonl(DATA_DIR / "rl_scores" / tag / "ego4d_scored.jsonl")
    man = {}
    for f in glob.glob(str(REPO / "manifests/conditions/ego4d_cmd_test_*_v4.jsonl")) + \
            glob.glob(str(REPO / "manifests/conditions/ego4d_cmd_test_*_v3.jsonl")):
        for r in read_jsonl(f):
            man.setdefault((r.get("severity") or "typical", r["item_id"]), r)
    sapc = ASRCache("parakeet-sapc-soup")
    cands = {"success": [], "failure": []}
    for r in rows:
        t = r.get("severity") or "typical"
        if t not in ("moderate", "severe") or r.get("v_judge") is None:
            continue
        m = man.get((t, r["item_id"]))
        h = sapc.get(m["audio_path"]) if m else None
        info = {"tier": t, "item": r["item_id"], "said": r["text"], "sapc": h, "state": r["state"],
                "prediction": r["prediction"], "reference": r["reference"], "ok": r["v_judge"],
                "reply_type": r.get("v_reply_type"), "stratum": r.get("stratum"), "audio": bool(m)}
        if r["v_judge"] and "I" in r["state"]:
            cands["success"].append(info)
        if not r["v_judge"] and "I" in r["state"]:
            cands["failure"].append(info)
    out["ego_qual_candidates"] = {k: v[:400] for k, v in cands.items()}
    out["ego_qual_n"] = {k: len(v) for k, v in cands.items()}


# ----------------------------------------------------------------------------- VoiceCmd synthetic
ENTITY_ERR = re.compile(r"no installed app named|no single contact|no single file named|no email address for|"
                        r"no single device matches|not in the medication list|no single item titled|no list named|"
                        r"no single meeting matches|no single event matches|no speaker or TV named|no open app named|"
                        r"is not open|no single open window matches|unknown tool|unknown argument")


def vcmd(out):
    tags = {"base_AI": "vcmd-test-base-fxAI", "base_best_IK": "vcmd-test-base-fxIK", "sft": "vcmd-test-sft",
            "grpo_v3g20": "vcmd-test-v3g20", "grpo_v3g20_AI": "vcmd-test-v3g20-fxAI", "sft_AI": "vcmd-test-sft-fxAI"}
    if VARIANT == "v3c":   # paper without the confirm tool K: base = best fixed among none / A / I / AI (= AI, 25.9)
        tags.pop("base_best_IK")
    man = {}
    for f in glob.glob(str(REPO / "manifests/voicecmd/voicecmd_syn_test_vc_*_v1.jsonl")):
        for r in read_jsonl(f):
            man[(r.get("severity") or "typical", r["item_id"])] = r
    state_txt = {}

    def stxt(rec):
        p = rec["meta"]["state_path"]
        if p not in state_txt:
            state_txt[p] = json.dumps(json.load(open(p))).lower()
        return state_txt[p]
    data = {}
    for name, tag in tags.items():
        d = {}
        for f in sorted((REPO / "results/raw" / f"rl-{tag}").glob("voicecmd_vcsyntest_*.jsonl")):
            for r in read_jsonl(f):
                if r.get("error"):
                    continue
                PA.CLUSTER[("vsyn", r["item_id"])] = r.get("item_key") or r["item_id"]
                d[(r["level"], r["item_id"])] = r
        data[name] = d
    res = {}
    for name, d in data.items():
        ak = [k for k in d if k[0] in ATYP]
        n_calls = n_ent = n_ent_absent = 0
        ep_bad = {}
        ep_cnt = {}
        ep_pair = {}
        for k in ak:
            r = d[k]
            rec = man[k]
            st = stxt(rec)
            bad = 0
            for c, cr in zip(r.get("actual_calls") or [], r.get("call_results") or []):
                n_calls += 1
                if cr and not cr.get("ok") and ENTITY_ERR.search(str(cr.get("error"))):
                    n_ent += 1
                    vals = [v for v in (c.get("arguments") or {}).values() if isinstance(v, str)]
                    m = re.findall(r"'([^']*)'", str(cr.get("error")))
                    ent = (m[0] if m else (vals[0] if vals else "")).lower()
                    if ent and ent not in st:
                        n_ent_absent += 1
                        bad += 1
            ep_bad[k] = int(bad > 0)
            ep_cnt[k] = bad
            ep_pair[k] = (bad, len(r.get("actual_calls") or []))
        oc = collections.Counter()
        for k in ak:
            r = d[k]
            if r["success"]:
                oc["pass"] += 1
            elif not r.get("actual_calls"):
                oc["no_call"] += 1
            elif not r.get("tool_match"):
                oc["wrong_tool"] += 1
            else:
                oc["wrong_argument_or_state"] += 1
        cn, cdn = collections.defaultdict(int), collections.defaultdict(int)
        for k in ak:
            c = PA.CLUSTER[("vsyn", k[1])]
            cn[c] += ep_cnt[k]
            cdn[c] += len(d[k].get("actual_calls") or [])
        cl = sorted(cdn)
        lo, hi = ci_rate([cn[c] for c in cl], [cdn[c] for c in cl])
        res[name] = {"tag": tags[name], "n_episodes": len(ak), "acc": round(100 * oc["pass"] / len(ak), 2),
                     "outcomes": dict(oc), "calls": n_calls, "entity_rejected_calls": n_ent,
                     "entity_absent_calls": n_ent_absent,
                     "entity_absent_rate_pct": round(100 * n_ent_absent / max(n_calls, 1), 2),
                     "entity_absent_rate_ci": [round(lo, 2), round(hi, 2)],
                     "episodes_with_absent_entity": sum(ep_bad.values()),
                     "_ep": ep_cnt, "_pair": ep_pair}
    P = {}
    for a, b in [("base_AI", "sft"), ("sft", "grpo_v3g20"), ("base_AI", "grpo_v3g20"), ("sft_AI", "grpo_v3g20_AI"),
                 ("base_best_IK", "sft"), ("base_best_IK", "grpo_v3g20"),
                 ("base_AI", "grpo_v3g20_AI")]:
        if a not in res or b not in res:
            continue
        A_ = {k: v for k, v in res[a]["_ep"].items()}
        B_ = {k: v for k, v in res[b]["_ep"].items()}
        P[f"{b} - {a}"] = {"absent_entity_calls_per_episode": paired(A_, B_, "vsyn"),
                           "episodes_with_absent_entity": paired({k: int(v > 0) for k, v in A_.items()},
                                                                 {k: int(v > 0) for k, v in B_.items()}, "vsyn"),
                           "absent_entity_rate_per_call": ratio_paired(res[a]["_pair"], res[b]["_pair"], lambda e: e[0],
                                                                       lambda e: e[1], bed="vsyn"),
                           "success": paired({k: int(data[a][k]["success"]) for k in A_},
                                             {k: int(data[b][k]["success"]) for k in B_}, "vsyn")}
    for v in res.values():
        v.pop("_ep")
        v.pop("_pair")
    out["vcmd"] = res
    out["vcmd_paired"] = P
    # qualitative candidates (final policy, moderate / severe)
    sapc = ASRCache("parakeet-sapc-soup")
    cands = {"success": [], "failure": []}
    for k, r in sorted(data["grpo_v3g20"].items()):
        if k[0] not in ("moderate", "severe"):
            continue
        rec = man[k]
        info = {"tier": k[0], "item": k[1], "said": rec["text"], "sapc": sapc.get(rec["audio_path"]), "state": r["state"],
                "calls": r.get("actual_calls"), "results": r.get("call_results"), "ref": rec["reference"],
                "confounds": rec["meta"].get("confounds"), "arg_errors": r.get("arg_errors"),
                "sft_success": data["sft"].get(k, {}).get("success"), "success": r["success"]}
        (cands["success"] if r["success"] else cands["failure"]).append(info)
    out["vcmd_qual_candidates"] = {k: v[:600] for k, v in cands.items()}


VARIANT = "v4"
QUAL_SYSTEM = "r5b"


def vcmd_base_fixed(out):
    """Pooled atypical accuracy of the VoiceCmd-syn base under each fixed state (to pick the best K-free state)."""
    acc = {}
    for s in ("none", "A", "I", "AI", "K", "IK", "AK", "AIK"):
        rows = [r for f in glob.glob(str(REPO / "results/raw" / f"rl-vcmd-test-base-fx{s}" /
                                         "voicecmd_vcsyntest_vc_atypical-*.jsonl"))
                for r in read_jsonl(f) if not r.get("error")]
        if rows:
            acc[s] = {"n": len(rows), "acc": round(100 * sum(r["success"] for r in rows) / len(rows), 2)}
    out["vcmd_base_fixed_states"] = acc


def main():
    global VARIANT, QUAL_SYSTEM
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None, help="default results/failure_v4 (v4) or results/failure_v4/v3c (v3c)")
    ap.add_argument("--variant", choices=["v4", "v3c"], default="v4",
                    help="v4: final FDB policy = r5test-fdbsft_s60 (key r5b). v3c: GRPO v3c (an earlier FDB policy, not trained by this repo) is the FDB "
                         "policy, r5b dropped, FDB qualitative candidates from GRPO v3c, VoiceCmd base = best fixed "
                         "among none/A/I/AI; outputs gzipped")
    a = ap.parse_args()
    VARIANT = a.variant
    if VARIANT == "v3c":
        for k in ("r5b", "r5b_AI"):
            FDB_TAGS.pop(k)
        QUAL_SYSTEM = "grpo_v3c"
    od = Path(a.out_dir or (REPO / "results" / "failure_v4" / ("v3c" if VARIANT == "v3c" else "")))
    od.mkdir(parents=True, exist_ok=True)
    out = {}
    A, recs, photo = fdb_main(out)
    summarise_fdb(A, out)
    extra_fdb(A, recs, out)
    fdb_qual(A, recs, photo, out)
    ego_qual(out)
    vcmd(out)
    vcmd_base_fixed(out)
    cand = {k: out.pop(k) for k in list(out) if k.endswith("_qual_candidates")}
    out["variant"] = VARIANT
    (od / "numbers.json").write_text(json.dumps(out, indent=1, default=str))
    gz = VARIANT == "v3c"
    opener = (lambda p: gzip.open(str(p) + ".gz", "wt")) if gz else (lambda p: open(p, "w"))
    with opener(od / "qual_candidates.json") as f:
        f.write(json.dumps(cand, indent=1, default=str))
    # per-argument dump for auditing
    with opener(od / "fdb_args.jsonl") as f:
        for name, an in A.items():
            for k, e in sorted(an.items()):
                f.write(json.dumps({"system": name, **{x: e[x] for x in ("tier", "item", "outcome", "state", "picture")},
                                    "args": e["args"], "emitted": e["emitted"]}, default=str) + "\n")
    print("done")


if __name__ == "__main__":
    main()
