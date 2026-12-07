"""Does tool use improve the policy's own recognition?

For every test episode of an evaluated policy (rows of `hbf.evaluate.eval_agentic run`, tag T), three transcripts of the user's
spoken request are scored against its reference text:
  listen  the policy itself, from the audio only: the episode's first two messages (system prompt + audio) + PROBE_LISTEN
  asr     the transcript tool's output (parakeet-SAPC, what the A request returns), whether or not the episode asked for it
  after   the policy at the end of its own episode: the episode is rebuilt turn by turn from the saved turns through the
          env (same fixed tool outputs, deterministic), then PROBE_AFTER is appended. The probe turn comes after the last
          action, so it cannot change the episode.
Both probes pre-fill the answer with 'The user said: "' (the trained policies otherwise reply with a request tag).
Metrics per transcript: WER (S+D+I)/N and key-word recall (FDB: the expected tool-call argument values; Ego4D: action,
object, attribute/location; in both, only values that occur verbatim in the reference text), both after digit
verbalisation + tier normalisation.

    python -m hbf.asr.probe_transcript run   --config configs/rl/agentic_test.yaml --adapter <dir>/vllm --tag <eval tag> [--limit 20]
    python -m hbf.asr.probe_transcript table --tags <eval tag> ...        # CPU
-> $DATA_DIR/rl_probe/<tag>.jsonl (dry runs: $DATA_DIR/dryrun/rl_probe/)
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os

import jiwer

from hbf.common.io_utils import DATA_DIR, load_config, read_jsonl
from hbf.common.text import tier_norm
from hbf.common.text import verbalize
from hbf.envs import env_agentic as EA
from hbf.envs.env import to_openai
from hbf.evaluate.eval_agentic import rows_root, tier_of

PROBE_LISTEN = ("Before doing anything else, write down exactly what the user said in their spoken message, word for word. "
                "Reply with only those words: no tool call, no request, no command.")
PROBE_AFTER = ("Now write down exactly what the user said in their first spoken message, word for word, using everything "
               "you have learned in this conversation. Reply with only those words: no tool call, no request, no command.")


def out_path(tag, dry):
    return DATA_DIR / ("dryrun" if dry else "") / "rl_probe" / f"{tag}.jsonl"


def norm(s: str) -> str:
    return tier_norm(verbalize(s or ""))


def wer(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    if not r:
        return float("nan")
    o = jiwer.process_words(r, h or "<empty>")
    return (o.substitutions + o.deletions + o.insertions) / len(r.split())


def keywords(bed: str, rec: dict) -> list[str]:
    ref = rec["reference"]
    out = []
    if bed == "fdb":
        for c in ref or []:
            for v in (c.get("args") or {}).values():
                if isinstance(v, (str, int, float)) and not isinstance(v, bool) and "$RESULT" not in str(v):
                    out.append(str(v))
    else:
        out = [ref.get("action"), ref.get("object")]
        a = ref.get("attribute_or_location")
        if a and norm(a) and norm(a) in norm(rec["text"]):
            out.append(a)
    # only values the user actually SAID (verbatim in the reference text after normalisation): codes such as "usd" or
    # slot labels such as "set timer" are not words a recogniser can get right
    said = f" {norm(rec.get('meta', {}).get('gen_text') or rec['text'])} "
    return [k for k in dict.fromkeys(norm(x) for x in out if x) if k and f" {k} " in said]


def kw_recall(kws: list[str], hyp: str):
    if not kws:
        return None
    h = f" {norm(hyp)} "
    hs = h.replace(" ", "")
    return sum(1 for k in kws if f" {k} " in h or k.replace(" ", "") in hs) / len(kws)


def replay(env, task, row):
    ep = env.reset(task)
    for t in row["turns"]:
        if ep.done:
            break
        env.step(ep, task, t["text"])
    return ep


PREFILL = 'The user said: "'


def strip_prefill(text: str) -> str:
    t = (text or "").strip()
    return t.split('"')[0].strip() if '"' in t else t


async def _ask(client, sem, model, msgs, max_tokens=128):
    """The answer is forced to be a transcript: the assistant turn is pre-filled with PREFILL and continued (the trained
    policies otherwise answer the probe with a request tag), and cut at the closing quote."""
    msgs = msgs + [{"role": "assistant", "content": PREFILL}]
    for attempt in range(3):
        try:
            async with sem:
                r = await client.chat.completions.create(
                    model=model, messages=msgs, temperature=0.0, max_tokens=max_tokens,
                    extra_body={"continue_final_message": True, "add_generation_prompt": False})
            return strip_prefill(r.choices[0].message.content or "")
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return f"__error__ {type(e).__name__}: {e}"[:200]
            await asyncio.sleep(3)


def cmd_run(a):
    if os.environ.get("AGENT_CACHE"):
        raise SystemExit("run without AGENT_CACHE (the test beds' real caches)")
    cfg = load_config(a.config)
    dry = a.limit is not None
    tasks, envs = EA.build(cfg, beds=a.beds)
    rows = {}
    for f in rows_root(a.tag, False).glob("*.jsonl"):
        for r in read_jsonl(f):
            rows[(r["bed"], r["cond_tag"], r["item_id"])] = r
    jobs, n_mismatch = [], 0
    for t in tasks:
        r = rows.get((t["bed"], t["cond_tag"], t["rec"]["item_id"]))
        if r is None or r.get("error"):
            continue
        env = envs[(t["bed"], t["cond_tag"])]
        ep = replay(env, t, r)
        if ep.state != r["state"] or not ep.done:
            n_mismatch += 1
            continue
        first = to_openai(ep.messages[:2])
        jobs.append((t, r, env, first + [{"role": "user", "content": PROBE_LISTEN}],
                     to_openai(ep.messages) + [{"role": "user", "content": PROBE_AFTER}]))
    if dry:
        jobs = jobs[: a.limit]
    print(f"[probe] {len(jobs)} episodes rebuilt ({n_mismatch} did not replay to the saved state, skipped)", flush=True)
    from openai import AsyncOpenAI
    from hbf.common.vllm_server import VLLMServer
    va = list(cfg["llm"]["vllm_args"])
    if a.adapter:
        os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
        va += ["--enable-lora", "--max-lora-rank", str(cfg["lora"]["r"]), "--lora-modules", f"policy={a.adapter}"]
    server = VLLMServer(cfg["llm"]["hf_id"], va, served_name=cfg["llm"]["served_name"]).start()
    model = "policy" if a.adapter else cfg["llm"]["served_name"]

    async def go():
        client = AsyncOpenAI(base_url=server.base_url, api_key="local", timeout=900)
        sem = asyncio.Semaphore(64)
        res = await asyncio.gather(*[asyncio.gather(_ask(client, sem, model, l), _ask(client, sem, model, af))
                                     for _, _, _, l, af in jobs])
        await client.close()
        return res
    try:
        outs = asyncio.run(go())
    finally:
        server.stop()
    p = out_path(a.tag, dry)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for (t, r, env, _, _), (listen, after) in zip(jobs, outs):
            rec = t["rec"]
            ref = (rec.get("meta") or {}).get("gen_text") or rec["text"]
            asr = env.store.asr_text(rec) if rec.get("audio_path") else None
            kws = keywords(t["bed"], rec)
            row = {"bed": t["bed"], "cond_tag": t["cond_tag"], "tier": tier_of(rec), "item_id": rec["item_id"],
                   "state": r["state"], "correct": r["train_reward_correct"], "reference": ref, "keywords": kws}
            for name, hyp in (("listen", listen), ("asr", asr), ("after", after)):
                row[name] = hyp
                row[f"wer_{name}"] = wer(ref, hyp) if hyp is not None else None
                row[f"kw_{name}"] = kw_recall(kws, hyp) if hyp is not None else None
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[probe] -> {p}", flush=True)
    cmd_table(argparse.Namespace(tags=[a.tag], dry=dry))


def cmd_table(a):
    import math
    print("| policy | bed | tier | n | WER listen | WER ASR tool | WER after | key words listen | ASR tool | after |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for tag in a.tags:
        R = read_jsonl(out_path(tag, getattr(a, "dry", False)))
        by = collections.defaultdict(list)
        for r in R:
            by[(r["bed"], r["tier"])].append(r)
            if r["tier"] != "typical":
                by[(r["bed"], "atypical pooled")].append(r)
        for bed in ("fdb", "ego4d"):
            for t in ("typical", "mild", "moderate", "severe", "atypical pooled"):
                rs = by.get((bed, t))
                if not rs:
                    continue

                def m(k):
                    v = [r[k] for r in rs if r.get(k) is not None and not (isinstance(r[k], float) and math.isnan(r[k]))]
                    return f"{100 * sum(v) / len(v):.1f}" if v else "–"
                print(f"| {tag} | {bed} | {t} | {len(rs)} | {m('wer_listen')} | {m('wer_asr')} | {m('wer_after')} | "
                      f"{m('kw_listen')} | {m('kw_asr')} | {m('kw_after')} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--adapter")
    r.add_argument("--tag", required=True)
    r.add_argument("--beds", nargs="+", default=["fdb", "ego4d"])
    r.add_argument("--limit", type=int)
    t = sp.add_parser("table")
    t.add_argument("--tags", nargs="+", required=True)
    t.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "table": cmd_table}[a.cmd](a)
