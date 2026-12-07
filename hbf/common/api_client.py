"""OpenAI-compatible client for the runners: local vLLM servers (default, api_key "local") or a hosted API
(used for the frontier-LLM cascade baseline).

    LLM_API_KEY=...            hosted API key (unset -> "local", the vLLM servers)
    LLM_DROP_PARAMS=logprobs,top_logprobs,top_p   request kwargs the hosted model rejects (e.g. no logprobs;
                               Kimi-K3.1-Pro fixes top_p at 0.95)
    LLM_USAGE_LOG=<path.jsonl> one row per call: model, prompt / cached / completion tokens, est. USD
    LLM_BUDGET_USD=100         SOFT threshold: once the usage log's running total passes it, write
                               <log stem>.BUDGET_REACHED (once) and KEEP GOING (runs are never killed at the budget)
    LLM_HARD_STOP_USD=...      optional hard ceiling (unset by default): raise once passed

Prices: USD per 1M tokens of the provider used for the paper runs (read 2026-11-07); edit PRICES for yours.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

PRICES = {  # model: (input, cached input, output) USD / 1M tokens
    "moonshotai/Kimi-K3.1-Pro": (1.50, 0.20, 10.00),
    "moonshotai/Kimi-K3": (1.50, 0.20, 10.00),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.09, 0.006, 0.30),
    "deepseek-ai/DeepSeek-V4-Pro-0813": (0.92, 0.04, 2.77),
    "google/gemma-4-31B-it": (0.15, 0.03, 0.60),  # not verified on the pricing page
}
_LOCK = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


def _cost(model: str, usage) -> float:
    p_in, p_cache, p_out = PRICES.get(model, (0.0, 0.0, 0.0))
    pt = getattr(usage, "prompt_tokens", 0) or 0
    det = getattr(usage, "prompt_tokens_details", None)
    cached = (getattr(det, "cached_tokens", 0) or 0) if det else 0
    ct = getattr(usage, "completion_tokens", 0) or 0
    return ((pt - cached) * p_in + cached * p_cache + ct * p_out) / 1e6, pt, cached, ct


def spent(log: Path) -> float:
    if not log.exists():
        return 0.0
    return sum(json.loads(l).get("usd", 0.0) for l in open(log) if l.strip())


class _Completions:
    def __init__(self, inner, drop, log, budget, hard=0.0):
        self.inner, self.drop, self.log, self.budget, self.hard = inner, drop, log, budget, hard
        self.total = spent(log) if log else 0.0

    def create(self, **kw):
        for k in self.drop:
            kw.pop(k, None)
        if self.hard and self.total > self.hard:
            raise BudgetExceeded(f"LLM_HARD_STOP_USD={self.hard} reached ({self.total:.2f} spent per {self.log})")
        if self.budget and self.total > self.budget and self.log:
            mark = self.log.with_name(self.log.stem + ".BUDGET_REACHED")
            if not mark.exists():  # notify only (runs are never killed at the budget)
                mark.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} spent {self.total:.2f} > LLM_BUDGET_USD "
                                f"{self.budget}\n")
        resp = self.inner.create(**kw)
        if self.log and getattr(resp, "usage", None) is not None:
            usd, pt, cached, ct = _cost(kw.get("model", ""), resp.usage)
            with _LOCK:
                self.total += usd
                with open(self.log, "a") as f:
                    f.write(json.dumps({"t": round(time.time(), 1), "model": kw.get("model"), "prompt": pt,
                                        "cached": cached, "completion": ct, "usd": round(usd, 6)}) + "\n")
        return resp


class _Chat:
    def __init__(self, completions):
        self.completions = completions


class _Client:
    def __init__(self, inner, completions):
        self._inner = inner
        self.chat = _Chat(completions)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def make_client(base_url: str, timeout: float = 900):
    from openai import OpenAI
    key = os.environ.get("LLM_API_KEY")
    client = OpenAI(base_url=base_url, api_key=key or "local", timeout=timeout)
    if not key:
        return client
    drop = [k for k in os.environ.get("LLM_DROP_PARAMS", "").split(",") if k]
    log = Path(os.environ["LLM_USAGE_LOG"]) if os.environ.get("LLM_USAGE_LOG") else None
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
    budget = float(os.environ.get("LLM_BUDGET_USD", "0") or 0)
    hard = float(os.environ.get("LLM_HARD_STOP_USD", "0") or 0)
    return _Client(client, _Completions(client.chat.completions, drop, log, budget, hard))
