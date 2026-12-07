"""Round-5 GRPO reward aimed at the oracle gap.

Counterfactual labels: per train task, the CURRENT adapter's greedy outcome under every fixed request state
(hbf.labels.cf_labels: none, A, I, K, AI, AK, IK, AIK; requests forced, later requests refused, train reward). From them:
  P(task)        the passing states (served letters, canonical);
  cheapest(task) the passing states of the lowest price (prices of the reward; "none" = 0);
  needed(task)   the letters every passing state contains (empty when P is empty or "none" passes);
  voi(task)      "none" passes: every request on the task is unnecessary (the round-3 mu charge, now defined by the
                 adapter's own no-request outcome instead of the base model's).
Variants (config key r5.variant):
  r0      round-3 reward form: correct - prices - mu * [voi] * requests - eta * WER(CORRECTED)   (the control)
  shape   r0 + beta if the episode's served state is in cheapest(task) - gamma if a needed letter was not served
  inject  r0, and per group one of the G episodes starts from cheapest(task) (its request turns forced, then the
          policy continues at T=1); only when cheapest(task) is not "none" and P is not empty
A regret reward (outcome - cost - best achievable) is r0 minus a per-task constant: with group-mean advantages it is
the same gradient as r0, so it is not a separate variant (design doc §3).
"""
from __future__ import annotations

import json
from pathlib import Path

LETTERS = "AIK"


def canon(state: str) -> str:
    s = "".join(x for x in "AICK" if x in (state or "").replace("none", ""))
    return s or "none"


def price(state: str, prices: dict) -> float:
    return round(sum(prices.get(x, 0.0) for x in canon(state).replace("none", "")), 6)


def letters(state: str) -> set:
    return set(canon(state).replace("none", ""))


def load_labels(path: str | Path) -> dict:
    """task_id -> {served state: correct}; the last row of a (task, served state) wins. Rows whose forced state lost a
    letter (not servable) are stored under the served state, so two forced states can map to one served state; the
    outcome is then True if any of them passed (they are the same episode prefix; greedy differences are noise)."""
    out: dict = {}
    p = Path(path)
    # the file and its per-writer siblings <stem>.<tag>.jsonl (hbf.labels.cf_labels run --file-tag)
    files = (([p] if p.exists() else []) + sorted(p.parent.glob(p.stem + ".*" + p.suffix))) if p.parent.exists() else []
    for line in (ln for q in files for ln in open(q)):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("error"):
            continue
        st = canon(r["served"])
        d = out.setdefault(r["task_id"], {})
        d[st] = bool(d.get(st)) or bool(r["correct"])
    return out


def summarize_task(lab: dict | None, prices: dict) -> dict:
    """-> {passing, cheapest, needed, voi, p_star} for one task's labels (None / {} -> nothing known)."""
    if not lab:
        return {"passing": [], "cheapest": [], "needed": "", "voi": False, "p_star": None, "known": False}
    passing = sorted((s for s, ok in lab.items() if ok), key=lambda s: (price(s, prices), len(s), s))
    if not passing:
        return {"passing": [], "cheapest": [], "needed": "", "voi": False, "p_star": None, "known": True}
    p_star = price(passing[0], prices)
    cheapest = [s for s in passing if price(s, prices) <= p_star + 1e-9]
    if "none" in passing:
        needed = ""
    else:
        common = set(LETTERS)
        for s in passing:
            common &= letters(s)
        needed = "".join(x for x in LETTERS if x in common)
    return {"passing": passing, "cheapest": cheapest, "needed": needed, "voi": "none" in passing, "p_star": p_star,
            "known": True}


def shaping(served_state: str, summ: dict, beta: float, gamma: float) -> float:
    """beta if the served state is a cheapest passing state; - gamma if a needed letter was not served."""
    if not summ.get("known"):
        return 0.0
    s = canon(served_state)
    out = 0.0
    if s in summ["cheapest"]:
        out += beta
    if summ["needed"] and not set(summ["needed"]) <= letters(s):
        out -= gamma
    return out


def inject_state(summ: dict) -> str | None:
    """The forced prefix of the injected episode: the first cheapest passing state that makes a request."""
    for s in summ.get("cheapest") or []:
        if s != "none":
            return s
    return None


def voi_tasks(labels: dict) -> set:
    return {t for t, lab in labels.items() if lab.get("none")}


def label_stats(labels: dict, prices: dict, tier_of=None) -> dict:
    """Counts for the design doc / logs: oracle accuracy and price, share needing each letter, voi share."""
    import collections
    by = collections.defaultdict(collections.Counter)
    for t, lab in labels.items():
        s = summarize_task(lab, prices)
        k = tier_of(t) if tier_of else "all"
        for kk in ((k, "all") if k != "all" else ("all",)):
            c = by[kk]
            c["n"] += 1
            c["oracle_pass"] += bool(s["passing"])
            c["oracle_price"] += s["p_star"] or 0.0
            c["oracle_requests"] += len(letters(s["cheapest"][0])) if s["cheapest"] else 0
            c["voi"] += s["voi"]
            for x in LETTERS:
                c[f"needs_{x}"] += x in s["needed"]
            for st, ok in lab.items():
                c[f"pass_{st}"] += ok
                c[f"n_{st}"] += 1
    out = {}
    for k, c in by.items():
        n = c["n"]
        d = {"n": n, "oracle_acc": round(100 * c["oracle_pass"] / n, 1),
             "oracle_requests": round(c["oracle_requests"] / n, 3), "oracle_price": round(c["oracle_price"] / n, 4),
             "voi_share": round(100 * c["voi"] / n, 1)}
        d.update({f"needs_{x}": round(100 * c[f"needs_{x}"] / n, 1) for x in LETTERS})
        d.update({f"acc_{st[5:]}": round(100 * c[st] / max(1, c["n_" + st[5:]]), 1) for st in c if st.startswith("pass_")})
        out[k] = d
    return out
