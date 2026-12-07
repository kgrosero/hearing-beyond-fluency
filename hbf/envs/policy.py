"""Request policies of the voice agent and the accuracy-vs-requests curve.

Confidence = token log-probabilities of the model's FIRST assistant message in a state (its first
answer or tool call), from vLLM's `logprobs`. Measures (all computed; `PRIMARY` was fixed before any
result was seen):
  mean_lp       mean token log-prob of the first message (length-normalised sequence log-likelihood)
  min_lp        lowest token log-prob in it
  args_mean_lp  mean over the tokens of the tool-call argument VALUES (falls back to mean_lp when the
                message has no argument values, e.g. a spoken reply without a tool call)
  args_min_lp   min over the same tokens

Policies over a *state table* (one row per item: state -> {conf, pass}); states are written as in
hbf/envs/request_tools.py ("none", "A", "AR", ...):
  never                 stay in "none"
  always:<chain>        make every request of the chain, e.g. always:ARI, always:A
  threshold:<chain>     the controller walks the chain (e.g. A -> R -> I): while the confidence in
                        the current state is below tau and the chain has a next request that this
                        item can serve, make it; requests the item cannot serve (no take) are
                        skipped at no cost
  selfflag:<chain>      request while the model's own reply flags trouble (no call + "could not
                        understand" / asks back); nocall:<chain> while it makes no tool call;
                        hybrid:<chain> while flagged or confidence < tau
  oracle[:<chain>]      the cheapest state (fewest requests) whose outcome passes, if any, among
                        all computed states (or only the chain's prefixes)
Because decoding is greedy and every tool output is a fixed lookup, the episode of a threshold
policy is fully determined by the per-state runs, so a whole threshold sweep needs each state run
once (hbf/envs/loop.py runs the states; `episode_online` there runs the same policy live).
"""
from __future__ import annotations

import math
import re

from hbf.envs.request_tools import canon, counts, n_requests

MEASURES = ("mean_lp", "min_lp", "args_mean_lp", "args_min_lp")
PRIMARY = "mean_lp"

# Argument values in the two tool-call formats our models emit:
#   hermes JSON  <tool_call>{"name": "f", "arguments": {"a": "v", "n": 3}}</tool_call>  (Qwen omni)
#   qwen3_coder  <tool_call><function=f><parameter=a>v</parameter></function></tool_call> (Qwen3.8)
_JSON_VAL = re.compile(r'"[^"]+"\s*:\s*(?:"((?:[^"\\]|\\.)*)"|(-?\d+(?:\.\d+)?|true|false|null))')
_XML_VAL = re.compile(r"<parameter=[^>]+>\s*(.*?)\s*</parameter>", re.S)


def value_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    i = text.find('"arguments"')
    if i >= 0:
        for m in _JSON_VAL.finditer(text, i + len('"arguments"')):
            g = 1 if m.group(1) is not None else 2
            if m.end(g) > m.start(g):
                spans.append(m.span(g))
    for m in _XML_VAL.finditer(text):
        spans.append(m.span(1))
    return spans


def confidence(tokens: list) -> dict:
    """tokens: [[token, logprob, ...], ...] of one assistant message."""
    lps = [t[1] for t in tokens if t[1] is not None and math.isfinite(t[1])]
    if not lps:
        return {m: float("-inf") for m in MEASURES} | {"n_tokens": 0, "n_value_tokens": 0}
    text, offs = "", []
    for t in tokens:
        offs.append((len(text), len(text) + len(t[0])))
        text += t[0]
    spans = value_spans(text)
    val = [t[1] for t, (a, b) in zip(tokens, offs)
           if t[1] is not None and math.isfinite(t[1]) and any(a < e and b > s for s, e in spans)]
    out = {"mean_lp": sum(lps) / len(lps), "min_lp": min(lps), "n_tokens": len(lps), "n_value_tokens": len(val)}
    out["args_mean_lp"] = sum(val) / len(val) if val else out["mean_lp"]
    out["args_min_lp"] = min(val) if val else out["min_lp"]
    return out


# ----------------------------------------------------------------------------- policies
def parse(policy: str) -> tuple[str, str]:
    kind, _, chain = policy.partition(":")
    return kind, chain  # confirmthen keeps "pre:C:K" as its chain


def chain_states(row: dict, chain: str) -> list[str]:
    """States visited when every request of `chain` is made in order, skipping unservable ones."""
    states, cur = ["none"], "none"
    for a in chain:
        nxt = canon(cur + a)
        if nxt in row:
            cur = nxt
            states.append(cur)
    return states


def episode(row: dict, policy: str, tau: float | None = None, measure: str = PRIMARY,
            metric: str = "exact") -> dict:
    """Run one policy on one item's state table row. Returns the visited steps and the final state."""
    kind, chain = parse(policy)
    if kind == "never":
        path = ["none"]
    elif kind == "always":
        path = chain_states(row, chain)
    elif kind == "threshold":
        full, path = chain_states(row, chain), []
        for s in full:
            path.append(s)
            if row[s]["conf"][measure] >= tau:
                break
    elif kind in ("selfflag", "nocall", "hybrid"):
        # selfflag: request while the model itself signals trouble (no tool call and it says it could
        #   not understand, or asks the user back; the evaluation code's regexes) -- the model's own
        #   unprompted clarification used as a free trigger;
        # nocall: request while the session ends without any tool call (adds the silent failures);
        # hybrid: request while flagged OR confidence < tau (threshold sweep on top of selfflag).
        key = "no_call" if kind == "nocall" else "flag"
        full, path = chain_states(row, chain), []
        for s in full:
            path.append(s)
            ask = row[s][key] or (kind == "hybrid" and row[s]["conf"][measure] < tau)
            if not ask:
                break
    elif kind == "confirmthen":
        # confirmthen:<pre>:<confirm letter>:<on-no letter>, e.g. confirmthen:I:C:K = request the image,
        # read back; on "yes" act, on "no" offer the other candidates (state ICK)
        pre, cl, nxt = chain.split(":")
        path = chain_states(row, pre)
        s = canon(path[-1] + cl)
        if s in row:
            path.append(s)
            if row[s].get("confirm_reply") == "no" and canon(s + nxt) in row:
                path.append(canon(s + nxt))
    elif kind == "oracle":
        cands = chain_states(row, chain) if chain else list(row)
        ok = [s for s in cands if row[s]["pass"].get(metric)]
        best = min(ok, key=lambda s: (n_requests(s), s)) if ok else "none"
        path = [best] if best == "none" else ["none", best]
    else:
        raise ValueError(policy)
    final = path[-1]
    return {"path": path, "final": final, "requests": counts(final), "n_requests": n_requests(final),
            "turns": 1 + n_requests(final), "passed": row[final]["pass"].get(metric)}


def thresholds(table: dict, chain: str, measure: str) -> list[float]:
    """One tau just above every distinct confidence value on the chain's states, plus -inf (stop at
    once = never ask) and +inf (walk the whole chain = always ask)."""
    vals = set()
    for row in table.values():
        for s in chain_states(row, chain):
            vals.add(row[s]["conf"][measure])
    finite = sorted(v for v in vals if math.isfinite(v))
    # AGENT_MAX_TAUS (unset = every value, as for FDB): an evenly spaced subset of the observed values, for the
    # 2,300-item QA tiers where a full sweep is quadratic (OpenAudioBench curves only)
    import os
    cap = int(os.environ.get("AGENT_MAX_TAUS", "0"))
    if cap and len(finite) > cap:
        finite = sorted({finite[round(i * (len(finite) - 1) / (cap - 1))] for i in range(cap)})
    # tau just above each value: items at exactly that value ask
    return [float("-inf")] + [math.nextafter(v, math.inf) for v in finite] + [float("inf")]


def summarize(table: dict, policy: str, tau=None, measure=PRIMARY, metric="exact") -> dict:
    eps = [episode(row, policy, tau, measure, metric) for row in table.values()]
    eps = [e for e in eps if e["passed"] is not None]
    n = len(eps)
    if not n:
        return {"n": 0}
    by_tool = {}
    for e in eps:
        for k, v in e["requests"].items():
            by_tool[k] = by_tool.get(k, 0) + v
    return {"n": n, "acc": 100 * sum(bool(e["passed"]) for e in eps) / n,
            "requests_per_item": sum(e["n_requests"] for e in eps) / n,
            "turns_per_item": sum(e["turns"] for e in eps) / n,
            "asked_rate": 100 * sum(e["n_requests"] > 0 for e in eps) / n,
            "requests_by_tool": {k: v / n for k, v in by_tool.items()}}


def curve(table: dict, chain: str, measure=PRIMARY, metric="exact", kind: str = "threshold") -> list[dict]:
    """Accuracy vs requests/item for every threshold; points sorted by requests."""
    pts = []
    for tau in thresholds(table, chain, measure):
        s = summarize(table, f"{kind}:{chain}", tau, measure, metric)
        s["tau"] = tau
        pts.append(s)
    pts.sort(key=lambda p: (p["requests_per_item"], -p["acc"]))
    return pts


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """P(score of a passing item > score of a failing item), ties count half."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return wins / (len(pos) * len(neg))


def acc_at_budget(pts: list[dict], budget: float) -> float | None:
    """Best accuracy among sweep points that use at most `budget` requests per item."""
    ok = [p["acc"] for p in pts if p["requests_per_item"] <= budget + 1e-9]
    return max(ok) if ok else None


def area_under_curve(pts: list[dict], max_req: float) -> float | None:
    """Mean accuracy of the upper envelope over requests/item in [0, max_req] (step interpolation)."""
    if not pts or max_req <= 0:
        return None
    xs = sorted({0.0, max_req} | {p["requests_per_item"] for p in pts if p["requests_per_item"] <= max_req})
    total = 0.0
    for a, b in zip(xs, xs[1:]):
        acc = acc_at_budget(pts, a)
        total += (acc if acc is not None else 0.0) * (b - a)
    return total / max_req


def gap_recovered(acc: float, acc_speech: float, acc_text: float) -> float | None:
    d = acc_text - acc_speech
    return None if abs(d) < 1e-9 else (acc - acc_speech) / d
