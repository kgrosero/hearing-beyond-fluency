"""Counting proxy between the FDB-v3 evaluators (or any judge client) and the local vLLM judge.

The FDB-v3 evaluators call `OpenAI().chat.completions.create(model="gpt-4o", max_tokens=200)` and
silently fall back to exact match (arguments) or 0.0 (responses) on *any* exception or unparseable
reply. This proxy sits at OPENAI_BASE_URL so that

  1. every judge call is counted and logged (request prompt + reply) to a JSONL file;
  2. every reply is checked the way the evaluators parse it (strip ``` fences, json.loads, needs
     "correct"); failures are counted, so the caller can fail the run instead of reporting
     fallback numbers;
  3. `max_tokens` is raised to a floor (default 4096): the evaluators' 200-token budget was sized
     for gpt-4o and is too small for a reasoning judge (gpt-oss spends tokens on its analysis
     channel first, which would truncate the JSON and trigger the silent fallback). Optionally a
     `reasoning_effort` is injected. Nothing else in the request changes (same prompt, temperature 0).

    proxy = JudgeProxy(upstream="http://127.0.0.1:8001/v1", log_path=...).start()
    os.environ["OPENAI_BASE_URL"] = proxy.base_url
    ... run evaluators ...
    proxy.stats  # {"calls": n, "ok": n, "parse_fail": 0, "http_fail": 0}
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def strip_fences(text: str) -> str:
    """Same as FDB-v3 `_strip_json_fences`."""
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_verdict(content: str | None):
    """Return the parsed {"correct", "explanation"} dict exactly as the evaluators would, or None."""
    try:
        obj = json.loads(strip_fences(content))
        if isinstance(obj, dict) and "correct" in obj:
            return obj
    except Exception:
        pass
    return None


class JudgeProxy:
    def __init__(self, upstream: str, log_path: str | Path, min_max_tokens: int = 4096,
                 reasoning_effort: str | None = None, port: int = 0):
        self.upstream = upstream.rstrip("/")
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_max_tokens = min_max_tokens
        self.reasoning_effort = reasoning_effort
        self.stats = {"calls": 0, "ok": 0, "parse_fail": 0, "http_fail": 0}
        self.explanations: list[str] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self.port = self._server.server_address[1]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self):
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self):
        self._server.shutdown()

    def reset(self):
        with self._lock:
            self.stats = {k: 0 for k in self.stats}
            self.explanations = []

    def _record(self, entry: dict, key: str):
        with self._lock:
            self.stats["calls"] += 1
            self.stats[key] += 1
            if key == "ok":
                self.explanations.append(str(entry["verdict"].get("explanation", "")))
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _handler(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _forward(self, method: str, body: bytes | None):
                path = self.path[3:] if self.path.startswith("/v1") else self.path
                req = urllib.request.Request(proxy.upstream + path, data=body, method=method,
                                             headers={"Content-Type": "application/json",
                                                      "Authorization": "Bearer local"})
                try:
                    with urllib.request.urlopen(req, timeout=600) as r:
                        return r.status, r.read()
                except urllib.error.HTTPError as e:
                    return e.code, e.read()
                except Exception as e:
                    return 502, json.dumps({"error": repr(e)}).encode()

            def _reply(self, status: int, data: bytes):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._reply(*self._forward("GET", None))

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    self._reply(*self._forward("POST", body))
                    return
                req = json.loads(body)
                orig_max = req.get("max_tokens")
                req["max_tokens"] = max(int(orig_max or 0), proxy.min_max_tokens)
                if proxy.reasoning_effort:
                    req["reasoning_effort"] = proxy.reasoning_effort
                status, data = self._forward("POST", json.dumps(req).encode())
                entry = {"prompt": req.get("messages"), "orig_max_tokens": orig_max, "status": status}
                if status != 200:
                    entry["error"] = data.decode(errors="replace")[:2000]
                    proxy._record(entry, "http_fail")
                else:
                    try:
                        resp = json.loads(data)
                        msg = resp["choices"][0]["message"]
                        entry["content"] = msg.get("content")
                        entry["reasoning"] = (msg.get("reasoning_content") or msg.get("reasoning") or "")[:4000]
                        entry["finish_reason"] = resp["choices"][0].get("finish_reason")
                        entry["usage"] = resp.get("usage")
                    except Exception as e:
                        entry["content"], entry["error"] = None, repr(e)
                    verdict = parse_verdict(entry.get("content"))
                    entry["verdict"] = verdict
                    proxy._record(entry, "ok" if verdict is not None else "parse_fail")
                self._reply(status, data)

        return Handler
