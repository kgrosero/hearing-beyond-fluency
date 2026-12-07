"""Precompute the fixed C/K tool outputs for QA (confirm / choose with text replies).

    python -m hbf.envs.precompute readback --config configs/rl/<cfg>.yaml [--limit 20] [--out <jsonl>]

Per (cond_tag, item): the BASE model (no LoRA) hears take 1 and is asked to repeat the question word for word,
once greedy and n=6 times sampled (T=1, fixed seed). Fixed for the whole run, never from the policy.
  prompt        system "You are a helpful assistant. The user speaks English." + REPEAT_PROMPT (English stated
                explicitly, a design choice; the first dry run gave wrong-language readings at severe)
  greedy        the greedy reading (what confirm reads back)
  candidates    the greedy reading + up to 2 more distinct sampled readings (normalised dedup), in that order
  confirm_reply "yes" iff reply_rule(greedy)
  pick          index of the first candidate with reply_rule true, else None ("None of them.")
reply_rule(reading): word error rate of the normalised reading against the normalised reference question
  (manifest `text`) <= 0.20, and the reading is in Latin script (script guard: any non-Latin character makes a
  reading unreadable: never a "yes", never offered as a choose candidate). The simulated user knows what they asked, so this is ground truth, not a judge.
The ASR/image/description outputs need no step here: they come from hbf.asr.transcripts (cache) and the image pipeline.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from hbf.common.io_utils import DATA_DIR, REPO, load_config, now, read_jsonl
from hbf.grpo.reward import normalize

REPEAT_PROMPT = ("The speaker is speaking English. Write exactly what they said, in English, word for word. "
                 "Reply with the words only.")  # all speech is English
SYSTEM = "You are a helpful assistant. The user speaks English."
_LATIN_OK = re.compile(r"^[\x00-\x7F\u00A0-\u024F\u1E00-\u1EFF\u2000-\u206F\u20A0-\u20CF]*$")


def non_latin(text: str) -> bool:
    """Script guard: a reading with any character outside Latin (+ common punctuation) is unreadable."""
    return not _LATIN_OK.match(text or "")
WER_MAX = 0.20
N_SAMPLES = 6


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).split(), normalize(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def reply_rule(question: str, reading: str) -> bool:
    """WER <= 0.20 against the reference question; a non-Latin (unreadable) reading is never a match."""
    return not non_latin(reading) and wer(question, reading) <= WER_MAX


def decide(question: str, greedy: str, samples: list[str]) -> dict:
    cands, seen = [], set()
    for c in [greedy] + samples:
        c = (c or "").strip()
        k = normalize(c)
        if c and k not in seen and not non_latin(c):  # unreadable readings are not offered
            seen.add(k)
            cands.append(c)
        if len(cands) == 3:
            break
    pick = next((i for i, c in enumerate(cands) if reply_rule(question, c)), None)
    return {"greedy": greedy.strip(), "candidates": cands, "pick": pick,
            "confirm_reply": "yes" if reply_rule(question, greedy) else "no",
            "greedy_wer": round(wer(question, greedy), 3), "greedy_non_latin": non_latin(greedy),
            "samples_non_latin": sum(non_latin(x) for x in samples)}


async def _readback(cfg, tasks, envs, base_url, served, out: Path, concurrency=64):
    from openai import AsyncOpenAI

    from hbf.envs.env import to_openai
    # a cached reading counts only for the same audio (re-rendered clips get a new row; the loader keeps the last)
    done = {(r["cond_tag"], r["item_id"], r.get("audio_path")) for r in read_jsonl(out)}
    todo = [t for t in tasks if (t["cond_tag"], t["rec"]["item_id"], t["rec"]["audio_path"]) not in done]
    print(f"[readback] {len(todo)} to do ({len(done)} cached) -> {out}", flush=True)
    client = AsyncOpenAI(base_url=base_url, api_key="local", timeout=900)
    sem = asyncio.Semaphore(concurrency)
    out.parent.mkdir(parents=True, exist_ok=True)
    f = open(out, "a")
    n = 0

    async def one(t):
        nonlocal n
        env, rec = envs[t["cond_tag"]], t["rec"]
        content = env.user_speech(rec)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": (content if isinstance(content, list) else [{"type": "text", "text": content}])
                 + [{"type": "text", "text": REPEAT_PROMPT}]}]
        msgs = to_openai(msgs)
        async with sem:
            g = await client.chat.completions.create(model=served, messages=msgs, temperature=0.0, max_tokens=96,
                                                     seed=cfg["seed"])
            s = await client.chat.completions.create(model=served, messages=msgs, temperature=1.0, top_p=1.0,
                                                     max_tokens=96, n=N_SAMPLES, seed=cfg["seed"])
        d = decide(rec["text"], g.choices[0].message.content or "", [c.message.content or "" for c in s.choices])
        row = {"cond_tag": t["cond_tag"], "item_id": rec["item_id"], "audio_path": rec["audio_path"], **d, "samples": [c.message.content for c in s.choices],
               "question": rec["text"], "model": cfg["llm"]["hf_id"], "prompt": REPEAT_PROMPT, "seed": cfg["seed"],
               "timestamp": now()}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        n += 1
        if n <= 3 or n % 1000 == 0:
            print(f"  [{n}/{len(todo)}] {rec['item_id']} {t['cond_tag']}: {d['greedy'][:70]!r} wer={d['greedy_wer']} "
                  f"pick={d['pick']}", flush=True)

    await asyncio.gather(*[one(t) for t in todo])
    f.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["readback"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    ap.add_argument("--base-url")
    args = ap.parse_args(argv)
    from hbf.envs import data
    cfg = load_config(args.config)
    tasks, envs = data.build(cfg, limit=args.limit)
    out = Path(args.out) if args.out else (DATA_DIR / ("dryrun/rl" if args.limit else "rl_cache") / "readback" /
                                           f"{cfg['name']}.jsonl")
    server = None
    base_url = args.base_url
    if not base_url:
        from hbf.common.vllm_server import VLLMServer
        server = VLLMServer(cfg["llm"]["hf_id"], cfg["llm"]["vllm_args"], served_name=cfg["llm"]["served_name"]).start()
        base_url = server.base_url
    try:
        asyncio.run(_readback(cfg, tasks, envs, base_url, cfg["llm"]["served_name"], out))
    finally:
        if server:
            server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
