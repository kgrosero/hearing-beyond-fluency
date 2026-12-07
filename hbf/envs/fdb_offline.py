"""FDB-v3 without LiveKit: input.wav -> (Whisper + text LLM | omni model on audio) with the 12 tool
schemas -> tool loop executed by FDB-v3's MockAPIRegistry -> result_{provider}.json in a mirror
directory -> scored later by the unchanged FDB-v3 evaluator CLIs (hbf/evaluate/fdb_score.py).

    python -m hbf.envs.fdb_offline --config configs/eval/fdb_v3/qwen3-omni-30b-a3b-instruct_original.yaml [--limit 20]

`--limit N` is a dry run: the mirror goes to $DATA_DIR/dryrun/fdb_v3_runs/<run>/ and the rows to
results/dryrun/<model>/<condition>.jsonl. Without it: $DATA_DIR/fdb_v3_runs/<run>/ and
results/raw/<model>/<condition>.jsonl (append-only; items already present are skipped).

Conversation (replaces the LiveKit AgentSession, see the paper):
  * `turns: 1` (used for FDB-v3): input.wav holds only the request turn (ASR pass, the paper
    §2), so the whole speech region (first Whisper word - 0.3 s .. last word + 0.5 s; trailing silence
    dropped) is one user turn. `turns: 2` would split at the first > 2 s gap between Whisper words
    (the original pipeline's turn-1 rule); on this release that gap falls inside the request;
  * per user turn the model may call tools for up to `max_tool_rounds` rounds; every call to one
    of the 12 tools is executed by MockAPIRegistry("instant") and logged like AssistantFnc does
    (all exposed args, optional ones filled with their defaults, types coerced as in the signature);
  * `transcript` = all assistant text of the session joined (the original transcribes the whole
    agent output audio, turn-1 reply included); no TTS->ASR round trip offline.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import copy
import json
import re
import os
import sys
import time
import traceback
from pathlib import Path

from hbf.common.schema import read_manifest
from hbf.envs import fdb_tools
from hbf.common.io_utils import (DATA_DIR, FDB_V3, REPO, ResultWriter, config_hash, git_commit, is_rerendered,
                             load_audio_16k, load_config, read_jsonl, results_path, wav_bytes)
from hbf.envs.fdb_asr_check import split_turns

sys.path.insert(0, str(FDB_V3))
from mock_apis import MockAPIRegistry  # noqa: E402  (read-only FDB-v3 clone)

PAD_S = 0.3


# ----------------------------------------------------------------------------- segmentation
_VAD = None


def vad_span(wav):
    """Speech region from Silero VAD (the original cascade's VAD; min silence 0.55 s as in
    cascaded_agent.py): (first speech start - 0.3 s, last speech end + 0.5 s). Whisper word
    timestamps are not used for this: Whisper hallucinates words ("you", "Thank you") in the long
    trailing silence of these files, which would drag the end into the silence."""
    global _VAD
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    if _VAD is None:
        _VAD = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(wav), _VAD, sampling_rate=16000, min_silence_duration_ms=550,
                               min_speech_duration_ms=250, return_seconds=True)
    dur = len(wav) / 16000
    if not ts:
        return (0.0, dur), []
    return (max(0.0, ts[0]["start"] - PAD_S), min(dur, ts[-1]["end"] + 0.5)), [(t["start"], t["end"]) for t in ts]


def segment(wav, chunks: list[dict], turns: int, segmenter: str = "vad"):
    """Return [(start_s, end_s), ...] user-turn spans. turns=1: Silero VAD speech region (or the whole
    file with segmenter="whole_file"); turns=2: split at the first > 2 s gap between Whisper words
    (original pipeline's turn-1 rule).

    Generated conditions use segmenter="whole_file": the renders hold only the utterance (no trailing
    silence), and Silero VAD truncates atypical synthetic speech (measured
    2026-10-27: span < 50 % of the file for 15 moderate / 29 severe CATTS v2 items)."""
    if segmenter == "whole_file":
        return [(0.0, len(wav) / 16000)]
    if turns == 1:
        return [vad_span(wav)[0]]
    dur = len(wav) / 16000
    if not chunks:
        return [(0.0, dur)]
    first = max(0.0, (chunks[0]["timestamp"][0] or 0.0) - PAD_S)
    last_end = chunks[-1]["timestamp"][1] or chunks[-1]["timestamp"][0] or dur
    end = min(dur, last_end + 0.5)
    if turns == 1:
        return [(first, end)]
    seg1, seg2, split_t = split_turns(chunks)
    if split_t is None or not seg2:
        return [(first, end)]
    t2_start = seg2[0]["timestamp"][0]
    return [(first, min(dur, split_t + PAD_S)), (max(0.0, t2_start - PAD_S), end)]


def cut(wav, span):
    return wav[int(span[0] * 16000): int(span[1] * 16000)]


# ----------------------------------------------------------------------------- tool execution
def coerce_args(name: str, raw: dict) -> dict:
    """Mimic AssistantFnc: all exposed args, defaults for missing optional ones, signature types."""
    types, defaults = fdb_tools.ARG_TYPES[name], fdb_tools.DEFAULTS[name]
    out = {}
    for arg, typ in types.items():
        if arg in raw and raw[arg] is not None:
            v = raw[arg]
            if typ == "number":
                v = float(v)
            elif typ == "integer":
                v = int(float(v))
            elif typ == "string":
                v = v if isinstance(v, str) else json.dumps(v) if isinstance(v, (dict, list)) else str(v)
            out[arg] = v
        elif arg in defaults:
            out[arg] = defaults[arg]
        else:
            raise ValueError(f"missing required argument {arg!r}")
    return out


# ----------------------------------------------------------------------------- lenient tool parsing
_TAGGED = re.compile(r"<(tool_call|tools)>\s*(.*?)\s*</\1>", re.S)


def lenient_tool_calls(text: str, turn: int, rnd: int):
    """For models without native tool calling (Qwen2.5-Omni, config `lenient_tool_parse: true`):
    accept {"name": ..., "arguments": {...}} JSON objects wrapped in <tool_call>...</tool_call> or
    <tools>...</tools> (Qwen2.5-Omni echoes the schema block's tag) when vLLM's hermes parser found
    none. Returns (tool calls, remaining spoken text)."""
    from types import SimpleNamespace
    calls = []
    for m in _TAGGED.finditer(text):
        for line in [m.group(2)] + m.group(2).splitlines():
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", obj.get("parameters", {}))
                calls.append(SimpleNamespace(id=f"lenient-{turn}-{rnd}-{len(calls)}", function=SimpleNamespace(
                    name=obj["name"], arguments=json.dumps(args) if not isinstance(args, str) else args)))
                break
    if not calls:
        return [], text
    return calls, _TAGGED.sub("", text).strip()


# ----------------------------------------------------------------------------- one session
class Session:
    def __init__(self, client, cfg: dict):
        self.client, self.cfg = client, cfg
        self.gen = cfg.get("generation", {})
        self.tools = fdb_tools.openai_tools()

    def chat(self, messages):
        g = self.gen
        extra = {}
        if g.get("chat_template_kwargs"):
            extra["chat_template_kwargs"] = g["chat_template_kwargs"]
        for k in ("top_k", "repetition_penalty"):
            if k in g:
                extra[k] = g[k]
        for attempt in range(3):
            try:
                return self.client.chat.completions.create(
                    model=self.cfg["llm"]["served_name"], messages=messages, tools=self.tools,
                    tool_choice="auto", temperature=g.get("temperature", 0.0),
                    top_p=g.get("top_p", 1.0), max_tokens=g.get("max_tokens", 1024),
                    seed=self.cfg["seed"], extra_body=extra or None)
            except Exception as e:
                if attempt == 2:
                    raise
                print(f"  retry chat ({e!r})", flush=True)
                time.sleep(5)

    def run(self, user_turns: list) -> dict:
        """user_turns: list of OpenAI user-message content (str or list of parts)."""
        registry = MockAPIRegistry(latency_profile="instant")
        t0 = time.time()
        messages = [{"role": "system", "content": fdb_tools.SYSTEM_PROMPT}]
        actual_calls, spoken, trace = [], [], []
        max_rounds = self.cfg.get("max_tool_rounds", 6)
        for ti, content in enumerate(user_turns):
            messages.append({"role": "user", "content": content})
            for rnd in range(max_rounds + 1):
                resp = self.chat(messages)
                msg = resp.choices[0].message
                text = (msg.content or "").strip()
                reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
                tcs = msg.tool_calls or []
                if not tcs and self.cfg.get("lenient_tool_parse") and text:
                    tcs, text = lenient_tool_calls(text, ti, rnd)
                step = {"turn": ti, "round": rnd, "text": text, "finish_reason": resp.choices[0].finish_reason,
                        "tool_calls": [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                                       for tc in tcs],
                        "usage": resp.usage.model_dump() if resp.usage else None}
                if reasoning:
                    step["reasoning"] = reasoning[:4000]
                trace.append(step)
                if text:
                    spoken.append(text)
                if not tcs or rnd == max_rounds:
                    messages.append({"role": "assistant", "content": text})
                    break
                messages.append({"role": "assistant", "content": text or None,
                                 "tool_calls": [{"id": tc.id, "type": "function",
                                                 "function": {"name": tc.function.name,
                                                              "arguments": tc.function.arguments}}
                                                for tc in tcs]})
                for tc in tcs:
                    name = tc.function.name
                    ts = round(time.time() - t0, 3)
                    try:
                        if name not in fdb_tools.TOOL_NAMES:
                            raise ValueError(f"unknown tool {name!r}")
                        raw = json.loads(tc.function.arguments or "{}")
                        if not isinstance(raw, dict):
                            raise ValueError("arguments are not a JSON object")
                        args = coerce_args(name, raw)
                        result = registry.call(name, **args)
                        te = round(time.time() - t0, 3)
                        actual_calls.append({"function": name, "args": args,
                                             "timestamp_start": ts, "timestamp_end": te})
                        out = json.dumps(result)
                    except Exception as e:  # the LiveKit agent would not log a failed call either
                        out = json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"})
                        step.setdefault("tool_errors", []).append({"name": name, "error": repr(e)})
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
        return {"actual_tool_calls": actual_calls, "transcript": " ".join(spoken), "trace": trace,
                "elapsed_s": round(time.time() - t0, 2)}


# ----------------------------------------------------------------------------- main
def audio_part(wav):
    return {"type": "audio_url",
            "audio_url": {"url": "data:audio/wav;base64," + base64.b64encode(wav_bytes(wav)).decode()}}


def prepare(cfg_path: str, limit: int | None) -> dict | None:
    """Phase 1 for one config: select items, run the Whisper/VAD pass (cached in the mirror)."""
    cfg = load_config(cfg_path)
    chash, commit = config_hash(cfg), git_commit()
    dry = limit is not None
    run = cfg["run"] + ("" if not dry else f"_limit{limit}")
    mirror = (DATA_DIR / "dryrun" / "fdb_v3_runs" / run) if dry else (DATA_DIR / "fdb_v3_runs" / run)
    rows_path = results_path(cfg, dry)
    provider = cfg["provider"]
    mirror.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(mirror / f"config_{provider}.json", "w"), indent=1)

    recs = [r for r in read_manifest(REPO / cfg["input_manifest"])
            if r["condition"] == cfg["condition"] and r["source"] == "fdb_v3"
            and r["severity"] == cfg.get("severity") and r["vc_model"] == cfg.get("vc_model")
            and (not cfg.get("rerun_only_rerendered") or is_rerendered(r))]  # v3: unchanged items are copied in
    recs.sort(key=lambda r: r["item_id"])
    if limit:
        recs = recs[:limit]
    # rows are keyed by manifest (+ segmenter): the whole-file reruns share manifest and item keys with the VAD runs
    mtag = Path(cfg["input_manifest"]).name + (f"|{cfg['segmenter']}" if cfg.get("segmenter") else "")
    writer = ResultWriter(rows_path, cfg["model"], chash, commit, manifest=mtag)
    todo = [r for r in writer.todo(recs) if not (mirror / r["item_id"] / f"result_{provider}.json").exists()]
    print(f"run={run} provider={provider} items={len(recs)} todo={len(todo)} mirror={mirror} rows={rows_path}",
          flush=True)
    if not todo:
        return None

    # Whisper pass: transcripts (+ per-turn transcripts for the cascade); turn spans from Silero VAD
    asr_cache = mirror / "_asr.jsonl"
    cached = {r["item_id"]: r for r in read_jsonl(asr_cache)}
    need = [r for r in todo if r["item_id"] not in cached]
    wavs = {r["item_id"]: load_audio_16k(r["audio_path"]) for r in todo}
    cascade = cfg["mode"] == "cascade"
    if need:
        global _ASR
        if _ASR is None:
            from hbf.asr.whisper_asr import WhisperASR
            _ASR = WhisperASR(batch_size=8)
        for i in range(0, len(need), 16):
            chunk = need[i:i + 16]
            hyps = _ASR([wavs[r["item_id"]] for r in chunk], word_timestamps=True)
            for r, h in zip(chunk, hyps):
                spans = segment(wavs[r["item_id"]], h["asr_chunks"], cfg.get("turns", 2), cfg.get("segmenter", "vad"))
                h.update(item_id=r["item_id"], spans=spans)
                if cascade:
                    h["turn_texts"] = [x["asr_text"] for x in _ASR([cut(wavs[r["item_id"]], s) for s in spans])]
                cached[r["item_id"]] = h
                with open(asr_cache, "a") as f:
                    f.write(json.dumps(h, ensure_ascii=False) + "\n")
    return dict(cfg=cfg, chash=chash, commit=commit, mirror=mirror, provider=provider, writer=writer,
                todo=todo, cached=cached, wavs=wavs, cascade=cascade)


_ASR = None


def converse(st: dict, client) -> int:
    """Phase 2 for one prepared config: run every session against the model server."""
    cfg, cached, wavs, mirror, provider = st["cfg"], st["cached"], st["wavs"], st["mirror"], st["provider"]
    sess = Session(client, cfg)

    def one(r):
        a = cached[r["item_id"]]
        wav = wavs[r["item_id"]]
        if st["cascade"]:
            turns = [t if t.strip() else "..." for t in a["turn_texts"]]
        else:
            turns = [[audio_part(cut(wav, s))] for s in a["spans"]]
        out = sess.run(turns)
        meta = r["meta"]
        result = {
            "example_id": meta["example_id"], "pid": meta["speaker_id"], "provider": provider,
            "status": "completed", "model": cfg["model"], "condition": r["condition"],
            "severity": r["severity"], "vc_model": r["vc_model"],
            "actual_tool_calls": out["actual_tool_calls"], "transcript": out["transcript"], "asr_chunks": [],
            "input_transcript": a["asr_text"], "input_asr_chunks": a["asr_chunks"], "turn_spans_s": a["spans"],
            "turn_texts": a.get("turn_texts"), "trace": out["trace"], "elapsed_s": out["elapsed_s"],
            "config_hash": st["chash"], "git_commit": st["commit"],
        }
        d = mirror / r["item_id"]
        d.mkdir(exist_ok=True)
        tmp = d / f".result_{provider}.json.tmp"
        json.dump(result, open(tmp, "w"), indent=1, ensure_ascii=False)
        tmp.rename(d / f"result_{provider}.json")
        return r, result

    n_ok = n_err = 0
    todo = st["todo"]
    with cf.ThreadPoolExecutor(max_workers=cfg.get("concurrency", 8)) as ex:
        futs = {ex.submit(one, r): r for r in todo}
        for fut in cf.as_completed(futs):
            r = futs[fut]
            try:
                r, res = fut.result()
                st["writer"].write(r, {"actual_tool_calls": res["actual_tool_calls"], "transcript": res["transcript"]},
                                   source=r["source"], provider=provider, mirror=str(mirror / r["item_id"]))
                n_ok += 1
                calls = [c["function"] for c in res["actual_tool_calls"]]
                print(f"[{n_ok + n_err}/{len(todo)}] {r['item_id']} calls={calls} "
                      f"said={res['transcript'][:100]!r}", flush=True)
            except Exception:
                n_err += 1
                print(f"ERROR {r['item_id']}:\n{traceback.format_exc()}", flush=True)
    print(f"done {st['mirror'].name} ok={n_ok} err={n_err}", flush=True)
    return n_err


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, nargs="+",
                    help="one or more configs; with several, all must share the same `llm` block and one "
                         "server serves them all (Whisper passes run first, before the server starts)")
    ap.add_argument("--limit", type=int, default=None, help="dry run on the first N items")
    ap.add_argument("--base-url", default=None, help="use an already running server")
    args = ap.parse_args(argv)

    llms = {json.dumps(load_config(c)["llm"], sort_keys=True) for c in args.config}
    if len(llms) != 1:
        raise SystemExit("all configs passed together must share the same llm block")
    states = [st for st in (prepare(c, args.limit) for c in args.config) if st]
    global _ASR
    if _ASR is not None:
        _ASR = None
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    if not states:
        return 0

    from openai import OpenAI
    server = None
    if args.base_url:
        base_url = args.base_url
    else:
        from hbf.common.vllm_server import VLLMServer
        llm = states[0]["cfg"]["llm"]
        server = VLLMServer(llm["hf_id"], llm.get("vllm_args", []), served_name=llm["served_name"]).start()
        base_url = server.base_url
    client = OpenAI(base_url=base_url, api_key="local", timeout=900)
    n_err = 0
    try:
        for st in states:
            n_err += converse(st, client)
    finally:
        if server:
            server.stop()
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
