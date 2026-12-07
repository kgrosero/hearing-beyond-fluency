"""RL environments for the agentic test beds: FDB-v3-style tool calling and Ego4D grounded
commands, over PRECOMPUTED tool outputs, with the same request protocol as the QA env (hbf/envs/env.py):
the policy makes a request by replying with only `<request>NAME</request>`; the env answers with the fixed tool output.

FDB (bed "fdb"): FDB-v3's 12 tools against FDB's MockAPIRegistry, as the test harness (hbf.envs.fdb_offline.Session):
  system  FDB-v3 SYSTEM_PROMPT + the request menu + the 12 tool schemas (rendered as the Qwen2.5 tools template does)
  user    audio of take 1
  assistant `<request>transcript|picture|confirm|choose</request>` -> user: the tool output     (before any tool call)
  assistant text with <tool_call>{"name": .., "arguments": {..}}</tool_call> blocks -> user: <tool_response> blocks
            (executed by MockAPIRegistry; arguments coerced like the harness: hbf.envs.fdb_offline.coerce_args)
  ...       up to `max_tool_rounds` (6, as the harness); a reply without a tool call ends the episode.
  Tool outputs: A = SAPC transcript (hbf.envs.request_tools.ASR_ATTACH wording), I = the item's image + "Here you go.",
  C / K = the voice agent's confirm / choose for the BASE state (the requests made so far without C/K), i.e. the base
  model's greedy proposal read back / its <= 3 sampled first calls (hbf.envs.request_tools.ToolStore.confirm_decision /
  choose_view; test = the voice agent's judge-decided caches, train = hbf/labels/oracle_agentic.py, rule-decided).
  Servability = ToolStore.available (one image, one ASR, confirm -> choose only after a "no").
  Tool calls are kept as the raw text the model wrote (assistant content), tool results as a user message of
  <tool_response> blocks: byte-identical to how the Qwen2.5 tools template renders an assistant tool call with no text
  and a tool message, so the HF trainer and vLLM see the same tokens with the plain chat template.
  Correct = hbf.grpo.reward_agentic.fdb_correct(expected calls, harness-logged calls).
Ego4D (bed "ego4d"): the Ego4D test bed's task (hbf.envs.ego4d_run SYSTEM_PROMPT: one COMMAND:/QUESTION: line):
  A = SAPC transcript, I = the clean frame + CAMERA_NOTE, K = choose among <= 3 readings of the audio (the base model's
  own greedy + sampled word-for-word readings; the simulated user picks the first within 20 % WER, else "None of
  them."). Correct = hbf.grpo.reward_agentic.ego4d_correct (F items: a which-object question).
Episode reward = correct - lam * requests (hbf.grpo.reward.episode_reward).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from hbf.envs import request_tools as T
from hbf.envs.env import Episode, NOT_AVAILABLE, media_audio, media_image, parse_action

LETTER_TAG = {"A": "transcript", "I": "picture", "C": "confirm", "K": "choose"}
TAGS = {v: k for k, v in LETTER_TAG.items()}

FDB_MENU = {
    "A": "<request>transcript</request>: get a transcript of the user's speech from a speech recognizer for atypical "
         "speech (it may contain errors)",
    "I": "<request>picture</request>: ask the user for a picture of what they mean (for example a photo of the "
         "document, card or screen with the details)",
    "C": "<request>confirm</request>: read the first action you understood back to the user, who answers yes or no",
    "K": "<request>choose</request>: offer the user up to three possible first actions to choose from",
}
# round 4: K = "did you say...?" over several speech recognizers (bed option choose_asr)
FDB_MENU_K_ASR = ("<request>choose</request>: read back to the user up to four different transcripts of their speech "
                  "(from several speech recognizers); the user says which one is what they said, or none")
ASR_CHOICE_ORDINALS = ["The first one.", "The second one.", "The third one.", "The fourth one."]
ASR_CHOICE_NONE = "None of these."
ASR_CHOICE_MAX_WER = 0.5
_ASR_CACHES: dict = {}


def asr_cache(name: str):
    if name not in _ASR_CACHES:
        _ASR_CACHES[name] = T.ASRCache(name)
    return _ASR_CACHES[name]


def asr_choice(rec: dict, names: list[str]) -> dict | None:
    """The "did you say...?" view of an FDB item: the distinct transcripts of its audio from the recognizers `names`
    (deduplicated after normalisation), in a fixed per-item order (sha256 of item id + text, so an option's position
    does not reveal its recognizer). The simulated user picks the option with the lowest WER against what they said
    (meta.gen_text, else text) if that WER <= ASR_CHOICE_MAX_WER, else none. One option -> a yes/no question."""
    import hashlib

    from hbf.asr.probe_transcript import norm
    if not rec.get("audio_path"):
        return None
    hyps, seen = [], set()
    for n in names:
        h = asr_cache(n).get(rec["audio_path"])
        if h and norm(h) and norm(h) not in seen:
            seen.add(norm(h))
            hyps.append({"asr": n, "text": h.strip()})
    if not hyps:
        return None
    hyps.sort(key=lambda x: hashlib.sha256(f"{rec['item_id']}|{norm(x['text'])}".encode()).hexdigest())
    ref = (rec.get("meta") or {}).get("gen_text") or rec["text"]
    wers = [wer_capped(ref, x["text"]) for x in hyps]
    best = min(range(len(hyps)), key=lambda i: (wers[i], i))
    pick = best if wers[best] <= ASR_CHOICE_MAX_WER else None
    if len(hyps) == 1:
        q = f'Did you say: "{hyps[0]["text"]}"?'
        reply = "Yes." if pick == 0 else "No."
    else:
        q = ("Did you say: " + ", ".join(f'{i + 1}) "{x["text"]}"' for i, x in enumerate(hyps))
             + "? Or none of these?")
        reply = ASR_CHOICE_NONE if pick is None else ASR_CHOICE_ORDINALS[pick]
    return {"options": hyps, "wers": wers, "pick": pick, "question": q, "reply": reply}


FDB_REQUESTS = ("\n\nThe user speaks to you by voice, and their speech may be hard to understand. Before your first tool "
                "call you may make a request, one per turn, by replying with only the request tag:\n{menu}\n"
                "Each request costs the user time, so make one only when you need it. Then call the tools.")
FDB_CORRECTED = ("\nBefore your first tool call, write one line \"CORRECTED: <exactly what the user said, word for word>\", "
                 "using everything you learned from your requests.")
CORRECTED_RE = re.compile(r"CORRECTED:\s*(.*?)\s*(?:\n|<tool_call>|<tools>|$)", re.S)
# round 5 baselines: a bed with actions "" has no request menu; the prompt keeps
# only the sentence about the user's speech (the no-request SFT model and its test config)
FDB_NO_REQUESTS = "\n\nThe user speaks to you by voice, and their speech may be hard to understand."


def fdb_requests(table: dict, actions: str) -> str:
    return FDB_REQUESTS.format(menu=menu(table, actions)) if actions else FDB_NO_REQUESTS


def locked_request(env, ep, text: str, tag: str, appended: bool = False) -> bool:
    """Round 5 baselines (B1/B3, fixed request policies; hbf.evaluate.eval_agentic --lock-requests): on an episode marked
    ep.locked every request of the policy is refused with NOT_AVAILABLE. It is not served, not part of the state and
    not counted in n_requests / cost (the fixed policy defines the requests); it is counted in ep.refused. After more
    than max_requests refusals the episode ends unanswered. -> True when the episode ended."""
    if not appended:
        ep.messages.append({"role": "assistant", "content": text})
    ep.refused = getattr(ep, "refused", 0) + 1
    over = ep.refused > env.max_requests
    ep.turns.append(dict({"text": text, "action": tag, "served": False, "locked": True},
                         **({"over_budget": True} if over else {})))
    if over:
        ep.done = True
    else:
        ep.messages.append({"role": "user", "content": NOT_AVAILABLE})
    return over


def forced_subset(env, task: dict, state: str):
    """Round 5 baselines: the episode prefix of a fixed request policy `state`. Each request of the state (in the
    env's order) is made if the env can serve it for this item, else skipped (e.g. no K decision for the item's base
    state, no Ego4D frame). An FDB picture request is always served, with "no picture" when the item has none, as for
    the learned policy. -> (episode, [letters skipped])."""
    ep = env.reset(task)
    missing = []
    for letter in _order(state):
        if env.servable(ep, letter, task["rec"]):
            ep = env.step(ep, task, f"<request>{LETTER_TAG[letter]}</request>")
            assert ep.turns[-1]["served"], (task["task_id"], state, letter)
        else:
            missing.append(letter)
    return ep, missing


def wer_capped(ref: str, hyp: str | None) -> float:
    """(S+D+I)/N after digit verbalisation + tier normalisation (as hbf.asr.probe_transcript), capped at 1; None -> 1."""
    if not hyp:
        return 1.0
    from hbf.asr.probe_transcript import wer
    w = wer(ref, hyp)
    return 1.0 if w != w else min(1.0, w)


EGO_MENU = {
    "A": "<request>transcript</request>: get a transcript of the user's speech from a speech recognizer for atypical "
         "speech (it may contain errors)",
    "I": "<request>picture</request>: look through the camera at what the user is looking at",
    "K": "<request>choose</request>: offer the user up to three readings of what they said to choose from",
}
EGO_REQUESTS = ("\nBefore your COMMAND or QUESTION line you may make a request, one per turn, by replying with only the "
                "request tag:\n{menu}\nEach request costs the user time, so make one only when you need it.")
CONFIRM_TURN = '[You read back to the user: "{readback}"] The user replies: "{reply}"'
CHOOSE_TURN = '[You asked the user: "{question}"] The user replies: "{reply}"'


def is_access(rec: dict) -> bool:
    """Round 4: an FDB-Access "B" scenario (meta.tool_set == "access20") uses the 20-tool prompt and registry."""
    return ((rec.get("meta") or {}).get("tool_set")) == "access20"


def tools_block(access: bool = False) -> str:
    """The tool block of configs/eval/chat_templates/qwen2.5-omni-7b-tools.jinja (HF tojson = json.dumps).
    access=True (round 4): the 20 tools of hbf.envs.fdb_access_tools (the 12 FDB-v3 tools first)."""
    from hbf.envs import fdb_tools
    tools = fdb_tools.openai_tools()
    if access:
        from hbf.envs import fdb_access_tools
        tools = fdb_access_tools.openai_tools(access=True)
    return ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
            "function signatures within <tools></tools> XML tags:\n<tools>"
            + "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools)
            + "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
              "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
              "<args-json-object>}\n</tool_call>")


def menu(table: dict, actions: str) -> str:
    return "\n".join("- " + table[a] for a in actions if a in table)


def tool_call_text(name: str, args) -> str:
    """Canonical rendering of one call (as the tools template renders an assistant tool call)."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            pass
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


def tool_response_text(outs: list[str]) -> str:
    return "\n".join(f"<tool_response>\n{o}\n</tool_response>" for o in outs)


def parse_tool_calls(text: str) -> tuple[list, str]:
    """Tool calls in a raw reply: <tool_call>/<tools> JSON blocks (hbf.envs.fdb_offline.lenient_tool_calls) or a bare
    leading JSON call (hbf.envs.loop.wrap_bare_json), exactly the test harness's Qwen2.5-Omni settings."""
    from hbf.envs.loop import wrap_bare_json
    from hbf.envs.fdb_offline import lenient_tool_calls
    t = wrap_bare_json(text) or text
    return lenient_tool_calls(t, 0, 0)


def execute(registry, tcs, access: bool = False) -> tuple[list[dict], list[str], list]:
    """Run tool calls like Session.run: -> (logged calls, response strings, errors). access=True (round 4): the 8
    accessibility tools are also known (coerced by hbf.envs.fdb_access_tools; the 12 FDB-v3 tools as before)."""
    from hbf.envs import fdb_tools
    from hbf.envs.fdb_offline import coerce_args
    names = fdb_tools.TOOL_NAMES
    if access:
        from hbf.envs import fdb_access_tools as FA
        names = names + [n for n in FA.TOOL_NAMES if n not in fdb_tools.TOOL_NAMES]
    logged, outs, errs = [], [], []
    for tc in tcs:
        name = tc.function.name
        try:
            if name not in names:
                raise ValueError(f"unknown tool {name!r}")
            raw = json.loads(tc.function.arguments or "{}")
            if not isinstance(raw, dict):
                raise ValueError("arguments are not a JSON object")
            args = coerce_args(name, raw) if name in fdb_tools.TOOL_NAMES else FA.coerce_args(name, raw)
            result = registry.call(name, **args)
            logged.append({"function": name, "args": args})
            outs.append(json.dumps(result))
        except Exception as e:  # noqa: BLE001  (the harness does not log a failed call either)
            outs.append(json.dumps({"status": "error", "message": f"{type(e).__name__}: {e}"}))
            errs.append({"name": name, "error": repr(e)})
    return logged, outs, errs


# ----------------------------------------------------------------------------- FDB
class FDBEnv:
    bed = "fdb"

    def __init__(self, store: T.ToolStore, actions: str = "AICK", max_requests: int = 3, max_tool_rounds: int = 6,
                 prices: dict | None = None, voi_tasks: set | None = None, voi_mu: float = 0.0,
                 corrected_eta: float | None = None, choose_asr: list[str] | None = None,
                 speech_asr: str | None = None, hide_menu: bool = False):
        """prices / voi (round 3): with `prices` ({letter: price}) every request turn adds its
        price to ep.cost (an unknown or unservable request is charged as attempted: its letter's price, else the highest
        price; a picture request answered "no picture" costs the full picture price), plus `voi_mu` per request when the
        task is in `voi_tasks` (the base model solves it with no request). The episode reward is then correct - ep.cost
        (hbf.grpo.rollout). Without `prices`, ep.cost stays None and the reward is the old correct - lam * requests."""
        from hbf.envs import fdb_tools
        self.store, self.actions, self.max_requests, self.max_tool_rounds = store, actions, max_requests, max_tool_rounds
        self.prices, self.voi_tasks, self.voi_mu = prices, voi_tasks or set(), voi_mu
        # round-3 variant 2: a CORRECTED transcript line before the first tool call, rewarded
        # by -eta * WER (capped at 1; missing line = 1) through ep.cost; the line is not part of what the agent says
        self.corrected_eta = corrected_eta
        # round 4: K = "did you say...?" over the recognizers `choose_asr` (asr_choice); None = the rounds 2-3 choose
        self.choose_asr = choose_asr
        # round 5 baselines (B3 cascade): the user's speech is shown as the transcript of the recognizer `speech_asr`
        # (hbf.envs.request_tools.ASRCache) instead of the audio; None = audio (every round 2-4 system)
        self.speech_asr = speech_asr
        # round 5 baselines (B1, zero-shot base model): hide_menu renders the no-request prompt (FDB_NO_REQUESTS) while
        # the actions stay servable, so fixed request policies can still be forced (the base model, shown the menu,
        # answers with <request>TOOL_NAME</request> instead of a tool call; dry run 11153781)
        menu_actions = "" if hide_menu else actions
        table = dict(FDB_MENU, K=FDB_MENU_K_ASR) if choose_asr else FDB_MENU
        self.system = (fdb_tools.SYSTEM_PROMPT + fdb_requests(table, menu_actions)
                       + (FDB_CORRECTED if corrected_eta is not None else "") + tools_block())
        from hbf.envs import fdb_access_tools
        self.system_access = (fdb_access_tools.SYSTEM_PROMPT_ACCESS + fdb_requests(table, menu_actions)
                              + (FDB_CORRECTED if corrected_eta is not None else "") + tools_block(access=True))

    def reset(self, task: dict) -> Episode:
        rec = task["rec"]
        ep = Episode(task_id=task["task_id"], item_id=rec["item_id"], cond_tag=task["cond_tag"], severity=rec["severity"])
        system = self.system_access if (getattr(self, "system_access", None) and is_access(rec)) else self.system
        ep.messages = [{"role": "system", "content": system}, {"role": "user", "content": self.user_speech(rec)}]
        ep.actual_calls, ep.spoken, ep.tool_rounds, ep.tool_errors = [], [], 0, []
        ep.registry = None
        ep.cost = 0.0 if getattr(self, "prices", None) else None
        ep.corrected, ep.corrected_wer = None, None
        return ep

    def charge(self, ep: Episode, task: dict, tag: str):
        if not getattr(self, "prices", None):
            return
        letter = TAGS.get(tag)
        ep.cost += self.prices.get(letter, max(self.prices.values()))
        if task["task_id"] in self.voi_tasks:
            ep.cost += self.voi_mu

    def charge_corrected(self, ep: Episode, rec: dict):
        if getattr(self, "corrected_eta", None) is None or ep.corrected_wer is not None:
            return
        ref = (rec.get("meta") or {}).get("gen_text") or rec["text"]
        ep.corrected_wer = wer_capped(ref, ep.corrected)
        if ep.cost is not None:
            ep.cost += self.corrected_eta * ep.corrected_wer

    def user_speech(self, rec: dict):
        if rec["condition"] == "text":
            return rec["text"]
        if getattr(self, "speech_asr", None):  # cascade: the recognizer's transcript stands for the audio
            t = asr_cache(self.speech_asr).get(rec["audio_path"])
            if t is None:
                raise KeyError(f"no {self.speech_asr} transcript for {rec['audio_path']} (run hbf.asr.transcripts)")
            return t if t.strip() else "..."   # as hbf.envs.request_tools.ToolStore.user_content (cascade mode)
        span = self.store.spans.get(rec["audio_path"])
        if span is None:
            raise KeyError(f"no VAD span for {rec['audio_path']} (run hbf.asr.transcripts)")
        return [media_audio(rec["audio_path"], span)]

    def servable(self, ep: Episode, letter: str, rec: dict) -> bool:
        if letter not in self.actions or letter in ep.letters or ep.tool_rounds:
            return False
        if letter == "A" and (not rec.get("audio_path") or self.store.asr is None
                              or self.store.asr.get(rec["audio_path"]) is None):
            return False
        if letter == "K" and getattr(self, "choose_asr", None):
            return asr_choice(rec, self.choose_asr) is not None
        return self.store.available(rec, T.canon(ep.letters + letter))

    def step(self, ep: Episode, task: dict, text: str) -> Episode:
        import hbf.envs.fdb_offline  # noqa: F401  (puts the read-only FDB-v3 clone on sys.path)
        from mock_apis import MockAPIRegistry
        rec = task["rec"]
        text = (text or "").strip()
        tag = parse_action(text)
        if tag is not None and getattr(ep, "locked", False):  # fixed request policy: refused, not counted
            if locked_request(self, ep, text, tag):
                self.charge_corrected(ep, rec)
            return ep
        if tag is not None:
            ep.messages.append({"role": "assistant", "content": text})
            ep.n_requests += 1
            self.charge(ep, task, tag)
            if ep.n_requests > self.max_requests:
                ep.done = True
                ep.turns.append({"text": text, "action": tag, "served": False, "over_budget": True})
                self.charge_corrected(ep, rec)
                return ep
            letter = TAGS.get(tag)
            ok = letter is not None and self.servable(ep, letter, rec)
            ep.turns.append({"text": text, "action": tag, "served": bool(ok)})
            if not ok:
                ep.messages.append({"role": "user", "content": NOT_AVAILABLE})
                return ep
            ep.letters += letter
            ep.messages.append({"role": "user", "content": self.tool_turn(ep, rec, letter)})
            return ep
        tcs, spoken = parse_tool_calls(text)
        # the raw reply is kept as the assistant turn (what the model wrote is what it is trained on)
        ep.messages.append({"role": "assistant", "content": text})
        if getattr(self, "corrected_eta", None) is not None:
            if ep.tool_rounds == 0 and ep.corrected is None:
                m = CORRECTED_RE.search(text)
                ep.corrected = m.group(1).strip() if m else ""
            spoken = CORRECTED_RE.sub(" ", spoken or "").strip() if spoken else spoken
        if spoken:
            ep.spoken.append(spoken)
        ep.turns.append({"text": text, "action": None, "n_calls": len(tcs), "round": ep.tool_rounds})
        if not tcs or ep.tool_rounds >= self.max_tool_rounds:
            ep.answer, ep.done = " ".join(ep.spoken), True
            self.charge_corrected(ep, rec)
            return ep
        if ep.registry is None:
            if is_access(rec):
                from hbf.envs.fdb_access_tools import AccessMockAPIRegistry
                ep.registry = AccessMockAPIRegistry(latency_profile="instant")
            else:
                ep.registry = MockAPIRegistry(latency_profile="instant")
            # FDB's per-API latency defaults override "instant" for some tools (real sleeps); results do not depend
            # on it, and a sleep here would block the rollout event loop
            ep.registry.injector.enabled = False
        logged, outs, errs = execute(ep.registry, tcs, access=is_access(rec))
        ep.actual_calls += logged
        ep.tool_errors += errs
        ep.tool_rounds += 1
        ep.messages.append({"role": "user", "content": tool_response_text(outs)})
        return ep

    def tool_turn(self, ep: Episode, rec: dict, letter: str):
        s = self.store
        state = T.canon(ep.letters)
        if letter == "A":
            return T.ASR_ATTACH.format(transcript=s.asr_text(rec))
        if letter == "I":
            p = s.image(rec)
            return [media_image(p), {"type": "text", "text": T.USER_IMAGE_TEXT}] if p else T.USER_NO_IMAGE
        if letter == "C":
            d = s.confirm_decision(rec, state)
            return CONFIRM_TURN.format(readback=d["readback"], reply="Yes." if d["reply"] == "yes" else "No.")
        if getattr(self, "choose_asr", None):
            v = asr_choice(rec, self.choose_asr)
            return CHOOSE_TURN.format(question=v["question"], reply=v["reply"])
        v = s.choose_view(rec, state)
        return CHOOSE_TURN.format(question=v["question"], reply=v["reply"])

    def correct(self, ep: Episode, task: dict) -> bool:
        from hbf.grpo.reward_agentic import fdb_correct
        return ep.answer is not None and fdb_correct(task["rec"]["reference"], ep.actual_calls)

    def forced(self, task: dict, state: str) -> Episode:
        ep = self.reset(task)
        for letter in _order(state):
            ep = self.step(ep, task, f"<request>{LETTER_TAG[letter]}</request>")
            assert ep.turns[-1]["served"], (task["task_id"], state, letter)
        return ep

    def state_servable(self, task: dict, state: str) -> bool:
        ep = self.reset(task)
        for letter in _order(state):
            if not self.servable(ep, letter, task["rec"]):
                return False
            ep.letters += letter
        return True


def _order(state: str) -> str:
    """Request order of a state in the env: ORDER (A, I, then C/K), the voice agent's canonical order."""
    return T.canon(state).replace("none", "")


# ----------------------------------------------------------------------------- Ego4D
class Ego4DEnv:
    bed = "ego4d"

    def __init__(self, store: T.ToolStore, frames: dict, readings: dict, meta: dict, actions: str = "AIK",
                 max_requests: int = 3, prices: dict | None = None, voi_tasks: set | None = None, voi_mu: float = 0.0):
        """prices / voi as in FDBEnv (round 4: the round-3 reward for the Ego4D specialist and
        the joint system). No CORRECTED line on Ego4D."""
        from hbf.envs.ego4d_run import SYSTEM_PROMPT
        self.store, self.frames, self.readings, self.meta = store, frames, readings, meta
        self.actions, self.max_requests = actions, max_requests
        self.prices, self.voi_tasks, self.voi_mu = prices, voi_tasks or set(), voi_mu
        self.corrected_eta = None
        self.system = SYSTEM_PROMPT + EGO_REQUESTS.format(menu=menu(EGO_MENU, actions))

    reset = FDBEnv.reset
    charge = FDBEnv.charge
    user_speech = FDBEnv.user_speech
    forced = FDBEnv.forced
    state_servable = FDBEnv.state_servable

    def reading(self, ep_or_task_cond: str, item_id: str):
        r = self.readings.get((ep_or_task_cond, item_id))
        return r if r and r.get("candidates") else None

    def servable(self, ep: Episode, letter: str, rec: dict) -> bool:
        if letter not in self.actions or letter in ep.letters:
            return False
        if letter == "A":
            return bool(rec.get("audio_path")) and self.store.asr is not None \
                and self.store.asr.get(rec["audio_path"]) is not None
        if letter == "I":
            return rec["item_id"] in self.frames
        if letter == "K":
            return self.reading(ep.cond_tag, rec["item_id"]) is not None
        return False

    def step(self, ep: Episode, task: dict, text: str) -> Episode:
        rec = task["rec"]
        text = (text or "").strip()
        ep.messages.append({"role": "assistant", "content": text})
        tag = parse_action(text)
        if tag is None:
            ep.answer, ep.done = text, True
            ep.turns.append({"text": text, "action": None, "served": None})
            return ep
        if getattr(ep, "locked", False):  # fixed request policy: refused, not counted
            locked_request(self, ep, text, tag, appended=True)
            return ep
        ep.n_requests += 1
        self.charge(ep, task, tag)
        if ep.n_requests > self.max_requests:
            ep.done = True
            ep.turns.append({"text": text, "action": tag, "served": False, "over_budget": True})
            return ep
        letter = TAGS.get(tag)
        ok = letter is not None and self.servable(ep, letter, rec)
        ep.turns.append({"text": text, "action": tag, "served": bool(ok)})
        if not ok:
            ep.messages.append({"role": "user", "content": NOT_AVAILABLE})
            return ep
        ep.letters += letter
        ep.messages.append({"role": "user", "content": self.tool_turn(ep, rec, letter)})
        return ep

    def tool_turn(self, ep: Episode, rec: dict, letter: str):
        from hbf.envs.ego4d_run import CAMERA_NOTE, choose_question, choose_reply
        if letter == "A":
            return T.ASR_ATTACH.format(transcript=self.store.asr_text(rec))
        if letter == "I":
            return [media_image(self.frames[rec["item_id"]]), {"type": "text", "text": CAMERA_NOTE}]
        r = self.reading(ep.cond_tag, rec["item_id"])
        return CHOOSE_TURN.format(question=choose_question(r["candidates"]), reply=choose_reply(r["pick"]))

    def correct(self, ep: Episode, task: dict) -> bool:
        from hbf.grpo.reward_agentic import ego4d_correct
        rec = task["rec"]
        return ep.answer is not None and ego4d_correct(ep.answer, rec["reference"], rec["text"],
                                                       self.meta.get(rec["item_id"]) or rec.get("meta") or {})


# ----------------------------------------------------------------------------- frames + images
from hbf.common.io_utils import DATA_DIR as _DATA_DIR  # noqa: E402
CLEAN_FRAMES = _DATA_DIR / "ego4d_frames"  # Ego4D frames, named by the image manifests' frame_file


def ego4d_frames(image_manifests: list[str]) -> dict:
    """item_id -> clean frame path (image pipeline manifests; never frames_boxed, checked like hbf.envs.ego4d_run)."""
    from hbf.common.schema import read_manifest
    from hbf.common.io_utils import REPO
    out = {}
    for m in image_manifests:
        for r in read_manifest(REPO / m):
            p = r.get("image_path")
            if not p:
                continue
            real = os.path.realpath(p)
            ff = (r.get("meta") or {}).get("frame_file")
            if "frames_boxed" in real or "boxed" in Path(real).name or Path(real).name != ff:
                raise RuntimeError(f"refusing frame {p} for {r['item_id']} (not the clean frame {ff})")
            clean = CLEAN_FRAMES / ff
            if clean.exists() and os.path.getsize(clean) != os.path.getsize(real):
                raise RuntimeError(f"{p} differs from the clean frame {clean}")
            out[r["item_id"]] = p
    return out


def fdb_image_mix(photo: str, labelled: str, labelled_share: float, out: Path) -> Path:
    """Per item: the realistic photo (main image tool, D12) or, for a fixed hash share, the labelled document image
    (the test bed's style). Written once as a manifest-format file outside manifests/ (rl cache) for ToolStore."""
    import hashlib

    from hbf.common.schema import read_manifest
    from hbf.common.io_utils import REPO
    ph = {r["item_id"]: r for r in read_manifest(REPO / photo)}
    lb = {r["item_id"]: r for r in read_manifest(REPO / labelled)}
    rows = []
    for iid in sorted(set(ph) | set(lb)):
        h = int(hashlib.sha256(("img|" + iid).encode()).hexdigest(), 16) % 1000 / 1000
        pick = lb.get(iid) if h < labelled_share else ph.get(iid)
        pick = pick or ph.get(iid) or lb.get(iid)
        if pick and pick.get("image_path"):
            r = dict(pick)
            r["meta"] = dict(r.get("meta") or {}, rl_image_variant="labelled" if pick is lb.get(iid) else "photo")
            rows.append(r)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(out)
    return out


# ----------------------------------------------------------------------------- tasks + envs from a config
def _globs(pats) -> list[str]:
    from hbf.envs.data import _globs as g
    return g(pats)


def _resolve(p: str) -> str:
    from hbf.common.io_utils import DATA_DIR
    return str(p).replace("$DATA_DIR", str(DATA_DIR))


def load_readings(path) -> dict:
    """(cond_tag, item_id) -> reading row; the last row wins (re-rendered clips get a new row)."""
    from hbf.common.io_utils import read_jsonl
    out = {}
    for r in read_jsonl(_resolve(path)) if path else []:
        out[(r["cond_tag"], r["item_id"])] = r
    return out


def build(cfg: dict, limit: int | None = None, beds: list[str] | None = None):
    """-> (tasks, envs). tasks = [{task_id, bed, cond_tag, rec}], envs = {(bed, cond_tag): env}. `limit` keeps the same
    `limit` items per bed in every condition (Ego4D: spread over the strata as the Ego4D test bed's dry runs)."""
    import hashlib

    from hbf.asr.transcripts import ASR_MODELS
    from hbf.common.schema import read_manifest
    from hbf.common.io_utils import DATA_DIR, REPO
    if limit and cfg.get("split") == "train":  # train dry runs read the dry-run C/K decisions (oracle_agentic --limit)
        import hbf.envs.confirm as C
        C.CACHE = DATA_DIR / "dryrun/rl/agent_cache_ck"
    tasks, envs = [], {}
    for bed, b in cfg["beds"].items():
        if beds and bed not in beds:
            continue
        if bed == "fdb":
            if b.get("image_mix"):
                mx = b["image_mix"]
                imgs = [str(fdb_image_mix(mx["photo"], mx["labelled"], mx["labelled_share"],
                                          DATA_DIR / "rl_cache" / f"{cfg['name']}_fdb_image_mix.jsonl"))]
            else:
                imgs = b["image_manifests"]
        else:
            frames = ego4d_frames(b["image_manifests"])
            readings = load_readings(b.get("readings"))
            meta = {r["item_id"]: r.get("meta") or {} for m in b.get("source_manifests", [])
                    for r in read_manifest(REPO / m)}
        btasks = []
        for c in b["conditions"]:
            mans = _globs(c["manifests"])
            if not mans:
                print(f"[agentic] WARNING no manifests for {bed} {c['cond_tag']}: {c['manifests']}", flush=True)
                continue
            scfg = {"input_manifests": mans, "condition": c["condition"], "severity": c.get("severity"),
                    "image_manifests": imgs if bed == "fdb" else [], "desc_manifests": [], "mode": "omni",
                    "model": cfg["model"], "cond_tag": c["cond_tag"], "takes": [],
                    "asr_tool": {"name": cfg["asr_tool"], "hf_id": ASR_MODELS[cfg["asr_tool"]]}}
            store = T.ToolStore(scfg)
            if bed == "fdb":
                env = FDBEnv(store, b.get("actions", "AICK"), b.get("max_requests", 3), b.get("max_tool_rounds", 6),
                             prices=b.get("prices"), voi_mu=float((b.get("voi") or {}).get("mu", 0.0)),
                             corrected_eta=(b.get("corrected") or {}).get("eta"), choose_asr=b.get("choose_asr"),
                             speech_asr=b.get("speech_asr"), hide_menu=bool(b.get("hide_menu")))
            else:
                env = Ego4DEnv(store, frames, readings, meta, b.get("actions", "AIK"), b.get("max_requests", 3),
                               prices=b.get("prices"), voi_mu=float((b.get("voi") or {}).get("mu", 0.0)))
            envs[(bed, c["cond_tag"])] = env
            recs = []
            for m in mans:
                for r in read_manifest(REPO / m):
                    if r["condition"] != c["condition"] or r["severity"] != c.get("severity"):
                        continue
                    if cfg.get("split") and r["split"] != cfg["split"]:
                        continue
                    recs.append(r)
            recs.sort(key=lambda r: r["item_id"])
            btasks += [{"task_id": f"{bed}:{c['cond_tag']}/{r['item_id']}", "bed": bed, "cond_tag": c["cond_tag"],
                        "rec": r} for r in recs]
        if limit:
            ids = sorted({t["rec"]["item_id"] for t in btasks}, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
            if bed == "ego4d":
                from hbf.envs.ego4d_run import spread
                one = {}
                for t in btasks:
                    one.setdefault(t["rec"]["item_id"], t["rec"])
                keep = {r["item_id"] for r in spread(list(one.values()), limit)}
            else:
                keep = set(ids[:limit])
            btasks = [t for t in btasks if t["rec"]["item_id"] in keep]
        if b.get("voi"):
            vs = voi_tasks(b["voi"], btasks, bed)
            for c in b["conditions"]:
                if (bed, c["cond_tag"]) in envs:
                    envs[(bed, c["cond_tag"])].voi_tasks = vs
            print(f"[agentic] {bed} charge for unnecessary requests: {len(vs)} of {len(btasks)} tasks solved with no "
                  f"request by the base model (mu {b['voi'].get('mu')})", flush=True)
        tasks += btasks
    return tasks, envs


def voi_tasks(voi: dict, btasks: list, bed: str = "fdb") -> set:
    """Task ids the base model (Qwen2.5-Omni, state none) solves with no request, from the oracle states of
    `voi['oracle']` (a config name under $DATA_DIR/rl_oracle). FDB rows are re-scored with the current train reward;
    Ego4D rows keep their stored verdict (the Ego4D train reward is unchanged since round 2)."""
    from hbf.common.io_utils import DATA_DIR, read_jsonl
    from hbf.grpo.reward_agentic import fdb_correct
    p = DATA_DIR / "rl_oracle" / voi["oracle"] / bed / "qwen2.5" / "states.jsonl"
    if not p.exists():  # round 4: the oracle that defines the charge has not run yet (e.g. the oracle's own dry run)
        print(f"[agentic] WARNING no oracle states at {p}: no charge for unnecessary requests", flush=True)
        return set()
    cur = {t["task_id"]: t["rec"] for t in btasks}
    out = set()
    for r in read_jsonl(p):
        rec = cur.get(r["task_id"])
        if r["state"] != "none" or rec is None or r.get("audio_path") != rec["audio_path"]:
            continue
        if (fdb_correct(rec["reference"], r["actual_tool_calls"]) if bed == "fdb" else r["correct"]):
            out.add(r["task_id"])
    return out


def env_of(envs: dict, task: dict):
    return envs[(task["bed"], task["cond_tag"])]
