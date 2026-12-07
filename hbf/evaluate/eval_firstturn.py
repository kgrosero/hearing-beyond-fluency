"""Round 5b: fixed request policies for the ZERO-SHOT base
model in a harness where it can act under every state, plus per-episode log-prob features (the B6 threshold score).

    python -m hbf.evaluate.eval_firstturn run --config C --tag T --beds fdb [--adapter D] [--limit 20] \
        --harness firstturn|env [--prefix-state none A I AI ... | --free]

harness firstturn (the base model): FDBEnv / Ego4DEnv with the request menu removed from the system prompt and the
  forced state's information placed in the FIRST USER TURN, with no assistant request turns in the context (in FDBEnv
  the base model imitates the forced `<request>` turns and keeps emitting request tags: dry runs 11153781, 11195965):
    FDB    [audio] + A: the ASR caption (hbf.envs.request_tools.ASR_ATTACH, as the agent harness) + I: the picture and
           FT_PICTURE (nothing when the item has no picture; the request is still charged, as in every fixed row)
           + K: the choose exchange as text (FT_CHOOSE; the same judge-decided decision the env serves)
    Ego4D  the Ego4D test bed's own first turn (hbf.envs.ego4d_run.Session.messages): I: frame + CAMERA_NOTE BEFORE the
           audio, then the audio, then A: the ASR caption; K: FT_CHOOSE text; system prompt = the test bed's prompt
           (no request menu).
  A reply that is only a request tag is refused (not served, not charged, counted in `refused`; the context gets
  FT_REFUSED); after max_requests refusals the episode ends unanswered. Request tags inside a longer reply are
  stripped before the reply is parsed (a tool call next to a stray tag still counts).
harness env: the unchanged hbf.envs.env_agentic episode (fixed states as hbf.evaluate.eval_agentic --prefix-state
  --lock-requests; --free = the learned / prompted request menu), used for the adapters on FDB dev and for the
  log-prob re-runs. Same rows / mirrors / tags as hbf.evaluate.eval_agentic, so `hbf.evaluate.eval_agentic judge --tags` and
  analysis/baselines_round5.py read them; rows add `lp` (per model call: n tokens, sum / mean / min log-prob, mean
  top-5 entropy, whether the reply was a request tag) for the threshold policies.
Test configs run without AGENT_CACHE (the test beds' real caches); dev configs (configs/rl/agentic_dev_v1*.yaml) read the
dev VAD spans / transcripts from whichever cache holds them (an AGENT_CACHE also reads the real cache first).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import math
import os
import re
import time

from hbf.common.io_utils import config_hash, git_commit, load_config, now
from hbf.envs import env_agentic as EA
from hbf.envs.env import NOT_AVAILABLE, media_image, parse_action, to_openai
from hbf.evaluate.eval_agentic import PROVIDER, T_canon, mirror_root, rows_root

FT_PICTURE = "[The user also sent this picture of what they mean.]"
FT_CHOOSE = '[Before this, you asked the user: "{question}" The user replied: "{reply}"]'
FT_REFUSED = NOT_AVAILABLE
ANY_REQUEST_RE = re.compile(r"<request>\s*[A-Za-z_]*\s*</request>")
MAX_MODEL_CALLS = 16


# ----------------------------------------------------------------------------- first-turn harness
def firstturn_env(env):
    """A first-turn copy of an FDBEnv / Ego4DEnv: same store, caches and servability; no request menu."""
    from hbf.envs import fdb_tools
    if isinstance(env, EA.FDBEnv):
        ft = FirstTurnFDB.__new__(FirstTurnFDB)
        ft.__dict__ = dict(env.__dict__)
        ft.system = fdb_tools.SYSTEM_PROMPT + EA.FDB_NO_REQUESTS + EA.tools_block()
        from hbf.envs import fdb_access_tools
        ft.system_access = fdb_access_tools.SYSTEM_PROMPT_ACCESS + EA.FDB_NO_REQUESTS + EA.tools_block(access=True)
        if getattr(env, "corrected_eta", None) is not None:
            raise SystemExit("firstturn harness: no CORRECTED-line prompt (base model only)")
        return ft
    from hbf.envs.ego4d_run import SYSTEM_PROMPT
    ft = FirstTurnEgo.__new__(FirstTurnEgo)
    ft.__dict__ = dict(env.__dict__)
    ft.system = SYSTEM_PROMPT
    return ft


class _FirstTurn:
    def forced_first(self, task: dict, state: str):
        """-> (episode, letters skipped): the servable letters of `state` (env order A, I, K) rendered into the first
        user turn; ep.letters / n_requests / cost as if they had been requested; ep.locked (later requests refused)."""
        rec = task["rec"]
        ep = self.reset(task)
        missing, parts = [], {}
        for letter in EA._order(state):
            if not self.servable(ep, letter, rec):
                missing.append(letter)
                continue
            parts[letter] = self.first_part(ep, rec, letter)   # the K view depends on the letters so far (base state)
            ep.letters += letter
            ep.n_requests += 1
            ep.turns.append({"text": None, "action": EA.LETTER_TAG[letter], "served": True, "first_turn": True})
            if getattr(self, "prices", None):
                self.charge(ep, task, EA.LETTER_TAG[letter])
        ep.messages[1] = {"role": "user", "content": self.compose(ep.messages[1]["content"], parts)}
        ep.locked, ep.refused, ep.forced_missing = True, 0, "".join(missing)
        return ep, missing

    def refuse(self, ep, text: str):
        ep.messages.append({"role": "assistant", "content": text})
        ep.refused += 1
        over = ep.refused > self.max_requests
        ep.turns.append(dict({"text": text, "action": parse_action(text), "served": False, "locked": True},
                             **({"over_budget": True} if over else {})))
        if over:
            ep.done = True
        else:
            ep.messages.append({"role": "user", "content": FT_REFUSED})
        return ep


def _speech_parts(content) -> list:
    return list(content) if isinstance(content, list) else [{"type": "text", "text": content}]


class FirstTurnFDB(_FirstTurn, EA.FDBEnv):
    def first_part(self, ep, rec, letter):
        from hbf.envs import request_tools as T
        if letter == "A":
            return [{"type": "text", "text": T.ASR_ATTACH.format(transcript=self.store.asr_text(rec))}]
        if letter == "I":
            p = self.store.image(rec)
            return [media_image(p), {"type": "text", "text": FT_PICTURE}] if p else []
        if letter == "K":
            if getattr(self, "choose_asr", None):
                v = EA.asr_choice(rec, self.choose_asr)
            else:
                v = self.store.choose_view(rec, T.canon(ep.letters))
            return [{"type": "text", "text": FT_CHOOSE.format(question=v["question"], reply=v["reply"])}]
        raise ValueError(f"firstturn harness: letter {letter} not supported")

    def compose(self, speech, parts: dict):
        out = _speech_parts(speech)
        for letter in ("A", "I", "K"):
            out += parts.get(letter, [])
        return out

    def step(self, ep, task, text):
        text = (text or "").strip()
        if parse_action(text) is not None:
            return self.refuse(ep, text)
        stripped = ANY_REQUEST_RE.sub(" ", text).strip()
        if stripped != text:
            ep.n_stripped = getattr(ep, "n_stripped", 0) + 1
        locked, ep.locked = ep.locked, False
        try:
            return EA.FDBEnv.step(self, ep, task, stripped)
        finally:
            ep.locked = locked


class FirstTurnEgo(_FirstTurn, EA.Ego4DEnv):
    def first_part(self, ep, rec, letter):
        from hbf.envs import request_tools as T
        from hbf.envs.ego4d_run import CAMERA_NOTE, choose_question, choose_reply
        if letter == "A":
            return [{"type": "text", "text": T.ASR_ATTACH.format(transcript=self.store.asr_text(rec))}]
        if letter == "I":
            return [media_image(self.frames[rec["item_id"]]), {"type": "text", "text": CAMERA_NOTE}]
        if letter == "K":
            r = self.reading(ep.cond_tag, rec["item_id"])
            return [{"type": "text", "text": FT_CHOOSE.format(question=choose_question(r["candidates"]),
                                                               reply=choose_reply(r["pick"]))}]
        raise ValueError(f"firstturn harness: letter {letter} not supported")

    def compose(self, speech, parts: dict):
        # the Ego4D test bed's order: frame + camera note, audio, ASR caption (hbf.envs.ego4d_run.Session.messages)
        return parts.get("I", []) + _speech_parts(speech) + parts.get("A", []) + parts.get("K", [])

    def step(self, ep, task, text):
        text = (text or "").strip()
        if parse_action(text) is not None:
            return self.refuse(ep, text)
        stripped = ANY_REQUEST_RE.sub(" ", text).strip()
        if stripped != text:
            ep.n_stripped = getattr(ep, "n_stripped", 0) + 1
        locked, ep.locked = ep.locked, False
        try:
            return EA.Ego4DEnv.step(self, ep, task, stripped)
        finally:
            ep.locked = locked


# ----------------------------------------------------------------------------- episodes with log-prob features
def lp_features(ch, text: str) -> dict:
    toks = (ch.logprobs.content or []) if ch.logprobs else []
    lps = [t.logprob for t in toks]
    ents = []
    for t in toks:
        tops = [x.logprob for x in (t.top_logprobs or [])]
        if tops:
            ps = [math.exp(x) for x in tops]
            z = sum(ps)
            ents.append(-sum(p / z * math.log(p / z) for p in ps if p > 0))
    return {"n": len(lps), "sum": float(sum(lps)), "mean": float(sum(lps) / len(lps)) if lps else None,
            "min": float(min(lps)) if lps else None, "ent": float(sum(ents) / len(ents)) if ents else None,
            "request": parse_action(text or "") is not None, "finish": ch.finish_reason}


async def run_episode(client, model, env, task, gen, seed, sem, harness: str, state: str | None):
    from hbf.grpo.rollout import reply_text
    if harness == "firstturn":
        ep, _ = env.forced_first(task, state or "none")
    elif state is not None:
        ep, missing = EA.forced_subset(env, task, state)
        ep.locked, ep.refused, ep.forced_missing = True, 0, "".join(missing)
    else:
        ep = env.reset(task)
    ep.lp, ep.error = [], None
    while not ep.done:
        if len(ep.lp) >= MAX_MODEL_CALLS:
            ep.done = True
            break
        msgs = to_openai(ep.messages)
        for attempt in range(3):
            try:
                async with sem:
                    resp = await client.chat.completions.create(
                        model=model, messages=msgs, temperature=gen["temperature"], top_p=gen.get("top_p", 1.0),
                        max_tokens=gen["max_tokens"], seed=seed, logprobs=True, top_logprobs=5,
                        extra_body=gen.get("extra_body"))
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    ep.error = f"{type(e).__name__}: {e}"[:300]
                    ep.done = True
                    break
                await asyncio.sleep(3)
        if ep.error:
            break
        ch = resp.choices[0]
        text = reply_text(ch.message)
        ep.lp.append(lp_features(ch, text))
        env.step(ep, task, text)
    ep.correct = bool(not ep.error and env.correct(ep, task))
    return ep


async def run_many(base_url, model, envs, jobs, gen, harness, concurrency=64):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=base_url, api_key="local", timeout=900)
    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()
    eps = await asyncio.gather(*[run_episode(client, model, envs[(t["bed"], t["cond_tag"])], t, gen, 0, sem, harness, s)
                                 for t, s in jobs])
    await client.close()
    print(f"[rollout] {len(eps)} episodes in {time.time() - t0:.0f}s ({sum(e.error is not None for e in eps)} errors)",
          flush=True)
    return eps


def write_rows(tag, dry, tasks, eps, envs, chash, commit, fixed, harness):
    """hbf.evaluate.eval_agentic.write_rows + harness / lp / n_stripped fields."""
    rroot, mroot = rows_root(tag, dry), mirror_root(tag, dry)
    by = collections.defaultdict(list)
    for e, t in zip(eps, tasks):
        rec = t["rec"]
        meta = rec.get("meta") or {}
        row = {"bed": t["bed"], "item_id": rec["item_id"], "condition": rec["condition"], "severity": rec["severity"],
               "vc_model": rec["vc_model"], "model": f"rl-{tag}", "prediction": e.answer or "",
               "config_hash": chash, "git_commit": commit, "timestamp": now(), "cond_tag": t["cond_tag"],
               "state": e.state, "n_requests": e.n_requests, "train_reward_correct": e.correct, "turns": e.turns,
               "error": e.error, "harness": harness, "lp": e.lp, "n_stripped": getattr(e, "n_stripped", 0)}
        if fixed is not None:
            row.update(forced_state=fixed, forced_missing=getattr(e, "forced_missing", ""),
                       refused=getattr(e, "refused", 0))
        if t["bed"] == "fdb":
            row["has_picture"] = bool(envs[(t["bed"], t["cond_tag"])].store.image(rec))
            calls = [dict(c, timestamp_start=0.0, timestamp_end=0.0) for c in getattr(e, "actual_calls", [])]
            row.update(actual_tool_calls=calls, example_id=meta.get("example_id"), tool_errors=e.tool_errors)
            res = {"example_id": meta.get("example_id"), "pid": meta.get("speaker_id"), "provider": PROVIDER,
                   "status": "completed", "model": f"rl-{tag}", "condition": rec["condition"],
                   "severity": rec["severity"], "vc_model": rec["vc_model"], "cond_tag": t["cond_tag"],
                   "item_id": rec["item_id"], "actual_tool_calls": calls, "transcript": e.answer or "", "asr_chunks": [],
                   "state": e.state, "n_requests": e.n_requests, "turns": e.turns, "config_hash": chash,
                   "git_commit": commit}
            d = mroot / t["cond_tag"] / rec["item_id"]
            d.mkdir(parents=True, exist_ok=True)
            json.dump(res, open(d / f"result_{PROVIDER}.json", "w"), indent=1, ensure_ascii=False)
        else:
            from hbf.envs.ego4d_run import parse_reply
            row.update(parsed=parse_reply(e.answer or ""), reference=rec["reference"], text=rec["text"],
                       stratum=meta.get("condition"), video_uid=meta.get("video_uid"))
        by[(t["bed"], t["cond_tag"])].append(row)
    for (bed, ctag), rows in by.items():
        with open(rroot / f"{bed}_{ctag}.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = len(rows)
        print(f"[eval] {tag} {bed} {ctag}: n={n} rule acc={sum(r['train_reward_correct'] for r in rows) / n:.3f} "
              f"req/item={sum(r['n_requests'] for r in rows) / n:.2f} "
              f"states={dict(collections.Counter(r['state'] for r in rows))} "
              f"refused/item={sum(r.get('refused', 0) for r in rows) / n:.2f} "
              f"stripped={sum(r['n_stripped'] for r in rows)} "
              f"skipped={dict(collections.Counter(r.get('forced_missing') for r in rows if r.get('forced_missing')))} "
              f"errors={sum(1 for r in rows if r['error'])}", flush=True)


def cmd_run(args):
    cfg = load_config(args.config)
    if os.environ.get("AGENT_CACHE") and cfg.get("split") == "test":
        raise SystemExit("run the test evaluation without AGENT_CACHE (the test beds' real caches)")
    if args.harness == "firstturn" and (args.free or args.adapter):
        raise SystemExit("firstturn harness: fixed states of the base model only")
    if bool(args.free) == bool(args.prefix_state):
        raise SystemExit("give --prefix-state STATES or --free")
    dry = args.limit is not None
    all_tasks, envs = EA.build(cfg, limit=args.limit, beds=args.beds)
    if args.harness == "firstturn":
        envs = {k: firstturn_env(v) for k, v in envs.items()}
    plans = [(f"{args.tag}-fx{T_canon(s)}", T_canon(s)) for s in args.prefix_state] if args.prefix_state \
        else [(args.tag, None)]
    todo = []
    for tag, ps in plans:
        rroot = rows_root(tag, dry)
        rroot.mkdir(parents=True, exist_ok=True)
        from hbf.common.io_utils import read_jsonl
        done = set()
        for f in rroot.glob("*.jsonl"):
            done |= {(r.get("bed"), r["cond_tag"], r["item_id"]) for r in read_jsonl(f)}
        tasks = [t for t in all_tasks if (t["bed"], t["cond_tag"], t["rec"]["item_id"]) not in done]
        print(f"[eval] {tag}: {len(tasks)} episodes to run -> {rroot}", flush=True)
        if tasks:
            todo.append((tag, ps, tasks))
    if not todo:
        return 0
    from hbf.common.vllm_server import VLLMServer
    va = list(cfg["llm"]["vllm_args"])
    if args.adapter:
        os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
        va += ["--enable-lora", "--max-lora-rank", str(cfg["lora"]["r"]), "--lora-modules", f"policy={args.adapter}"]
    server = VLLMServer(cfg["llm"]["hf_id"], va, served_name=cfg["llm"]["served_name"]).start()
    model = "policy" if args.adapter else cfg["llm"]["served_name"]
    commit = git_commit()
    gen = {"temperature": 0.0, "top_p": 1.0, "max_tokens": cfg.get("eval_max_tokens", 512)}
    try:
        for tag, ps, tasks in todo:
            ecfg = {**cfg, "adapter": args.adapter, "tag": tag, "harness": args.harness}
            if ps is not None:
                ecfg.update(prefix_state=ps, lock_requests=True)
            eps = asyncio.run(run_many(server.base_url, model, envs, [(t, ps) for t in tasks], gen, args.harness,
                                       cfg.get("eval_concurrency", 64)))
            write_rows(tag, dry, tasks, eps, envs, config_hash(ecfg), commit, ps, args.harness)
    finally:
        server.stop()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--beds", nargs="*", default=None)
    ap.add_argument("--harness", choices=["firstturn", "env"], required=True)
    ap.add_argument("--prefix-state", nargs="+", default=None)
    ap.add_argument("--free", action="store_true")
    args = ap.parse_args(argv)
    return {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
