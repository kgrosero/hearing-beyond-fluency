"""LLM backend for the VoiceCmd text steps (synthetic scenarios and utterances).

These steps run on a hosted OpenAI-compatible API (backend "api") or a local vLLM server (backend "vllm").

Environment (keys are never printed):
    HBF_LLM_BASE_URL   OpenAI-compatible endpoint
    HBF_LLM_MODEL      model id, e.g. deepseek-ai/DeepSeek-V4.1-Flash-1017 (utterances)
    HBF_LLM_API_KEY    key; handed to hbf/common/api_client.make_client as LLM_API_KEY
    LLM_USAGE_LOG      usage / est. USD log (default: $DATA_DIR/api_usage/voicecmd.jsonl)
    LLM_DROP_PARAMS    request kwargs the endpoint rejects (default: logprobs,top_logprobs,seed; + top_p for Kimi, whose
                       top_p is fixed). Without a seed, outputs record the prompt and the sampling parameters instead.
Per-model chat_template_kwargs (configs/voicecmd/voicecmd_v1.yaml, api.chat_template_kwargs): Kimi {"thinking": false}.

JSON: the prompt asks for JSON only; replies are parsed leniently (code fences, text around the object). Set
api.response_format in the config to "json_object" to also send response_format={"type": "json_object"}.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from hbf.common.io_utils import DATA_DIR as DATA


def parse_json(text: str):
    """First JSON object in a model reply (handles ```json fences and text / <think> blocks around it)."""
    if text is None:
        raise ValueError("empty reply")
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, flags=re.S)
    if m:
        return json.loads(m.group(1))
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    if "\\'" in t:   # invalid JSON escape some models emit ("Let\'s")
        try:
            return parse_json(t.replace("\\'", "'"))
        except ValueError:
            pass
    start = t.find("{")
    while start >= 0:
        depth, instr, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if instr:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    instr = False
            elif ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    raise ValueError(f"no JSON object in reply: {t[:120]!r}")


class Backend:
    """chat_json(system, user, temperature, top_p, max_tokens, schema=None, seed=None) -> (dict, sampling meta)."""

    def __init__(self, client, model: str, kind: str, chat_template_kwargs: dict | None = None,
                 response_format: str = "none", dropped: tuple = ()):
        self.client, self.model, self.kind = client, model, kind
        self.ctk = chat_template_kwargs or {}
        self.response_format = response_format
        self.dropped = set(dropped)

    def chat_json(self, system: str, user: str, temperature: float, top_p: float | None, max_tokens: int,
                  schema: dict | None = None, seed: int | None = None):
        kw = dict(model=self.model, temperature=temperature, max_tokens=max_tokens,
                  messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if top_p is not None:
            kw["top_p"] = top_p
        if seed is not None:
            kw["seed"] = seed
        if self.kind == "vllm" and schema is not None:
            kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
        elif self.response_format == "json_object":
            kw["response_format"] = {"type": "json_object"}
        if self.ctk:
            kw["extra_body"] = {"chat_template_kwargs": self.ctk}
        r = self.client.chat.completions.create(**kw)
        out = parse_json(r.choices[0].message.content)
        meta = {"backend": self.kind, "model": self.model, "temperature": temperature,
                "top_p": None if "top_p" in self.dropped else top_p,
                "seed": None if "seed" in self.dropped else seed, "max_tokens": max_tokens,
                "chat_template_kwargs": self.ctk or None}
        return out, meta


def make_backend(cfg: dict, task: str, backend: str = "api", base_url: str | None = None) -> Backend:
    """task: 'scenarios' (picks the default model from cfg['api']['models'])."""
    from hbf.common import api_client
    api = cfg.get("api", {})
    if backend == "vllm":
        client = api_client.make_client(base_url) if base_url else None
        return Backend(client, cfg["llm"]["served_name"], "vllm", {"enable_thinking": bool(cfg[task].get("thinking"))})
    model = os.environ.get("HBF_LLM_MODEL") or api["models"][task]
    url = base_url or os.environ.get("HBF_LLM_BASE_URL")
    key = os.environ.get("HBF_LLM_API_KEY")
    if not url or not key:
        raise SystemExit("set HBF_LLM_BASE_URL / HBF_LLM_API_KEY")
    drop = ["logprobs", "top_logprobs", "seed"]
    if "kimi" in model.lower():
        drop.append("top_p")
    os.environ["LLM_API_KEY"] = key
    os.environ.setdefault("LLM_DROP_PARAMS", ",".join(drop))
    os.environ.setdefault("LLM_USAGE_LOG", str(DATA / "api_usage/voicecmd.jsonl"))
    dropped = tuple(os.environ["LLM_DROP_PARAMS"].split(","))
    client = api_client.make_client(url)
    ctk = next((v for k, v in (api.get("chat_template_kwargs") or {}).items() if k.lower() in model.lower()), None)
    print(f"[voicecmd.api] model={model} dropped={','.join(dropped)} chat_template_kwargs={ctk} "
          f"usage_log={os.environ['LLM_USAGE_LOG']}", flush=True)
    return Backend(client, model, "api", ctk, api.get("response_format", "none"), dropped)


def usage_summary(log: str | None = None) -> str:
    p = Path(log or os.environ.get("LLM_USAGE_LOG", DATA / "api_usage/voicecmd.jsonl"))
    if not p.exists():
        return "[usage] no log"
    by = {}
    for line in open(p):
        if line.strip():
            r = json.loads(line)
            b = by.setdefault(r["model"], [0, 0, 0, 0, 0.0])
            b[0] += 1
            b[1] += r["prompt"]
            b[2] += r["cached"]
            b[3] += r["completion"]
            b[4] += r["usd"]
    return "\n".join(f"[usage] {k}: calls {n} prompt {p_} cached {c} completion {o} est ${u:.2f}"
                     for k, (n, p_, c, o, u) in by.items())
