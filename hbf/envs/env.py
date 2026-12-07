"""RL environment for spoken QA with requests, over PRECOMPUTED tool outputs.

Design: the env owns the request budget and marks the episode done; the agent's reply is
parsed for exactly one action per turn. The conversation keeps audio/image parts, so it is kept
as chat messages with media *references* (path + span) and rendered to the OpenAI format (vLLM rollouts) or
to raw arrays (HF trainer) only when needed.

Every tool output is the voice agent's fixed lookup, imported from `hbf/envs/request_tools.py` (ToolStore):
  A  transcript    SAPC parakeet transcript of take 1 (hbf.asr.transcripts cache), shown with tools.ASR_ATTACH
  I  picture       the item's image (manifests/images/*), "Here you go." / tools.USER_NO_IMAGE
  D  description   desc_full of the item's image (manifests/images/*_desc_v1), tools.USER_DESC
  E  description   desc_content (leak-checked); D and E share the tag; the config picks which one is served
  C  confirm       read-back of the base model's transcription of the question (hbf/envs/precompute.py)
  K  choose        <= 3 candidate transcriptions of the question; the user names the right one
C/K are QA versions of the voice agent's confirm/choose: in QA the user knows the QUESTION (not the
answer), so the read-back / candidates are readings of the question, and the user's reply is decided from
the reference question text (hbf/envs/precompute.py: `reply_rule`). Fixed per (item, condition), never from the
policy's own hypothesis.

Episode:
  system  SYSTEM_PROMPT (+ the request menu of the configured actions)
  user    audio of take 1
  assistant  `<request>NAME</request>`   -> user: the tool output          (repeat, <= max_requests)
  assistant  the answer                   -> done
A request that is unknown, not in the action set, already used, or not servable (one image-type request per
episode; choose after confirm only after a "no") gets NOT_AVAILABLE and still costs one request. A request
after the budget is spent ends the episode unanswered (reward = -lam * requests).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from hbf.envs import request_tools as T

TAGS = {"transcript": "A", "picture": "I", "description": "D", "confirm": "C", "choose": "K"}
LETTER_TAG = {"A": "transcript", "I": "picture", "D": "description", "E": "description", "C": "confirm",
              "K": "choose"}
MENU = {
    "A": "<request>transcript</request>: get a transcript of the user's speech from a speech recognizer for "
         "atypical speech (it may contain errors)",
    "I": "<request>picture</request>: ask the user for a picture of what they mean",
    "D": "<request>description</request>: ask the user for a picture of what they mean, described to you in text",
    "E": "<request>description</request>: ask the user for a picture of what they mean, described to you in text",
    "C": "<request>confirm</request>: read your understanding of the question back to the user, who answers "
         "yes or no",
    "K": "<request>choose</request>: offer the user up to three readings of the question to choose from",
}
# BASE_SYSTEM is shared word for word by the policy prompt and every fixed-state baseline / oracle run (oracle.py),
# so the only prompt difference between the learned policy and its baselines is the request menu.
BASE_SYSTEM = "You are a helpful assistant. The user speaks English."  # 
SYSTEM_PROMPT = (
    BASE_SYSTEM + " The user asks you a question by voice, and their speech may be hard to "
    "understand. Before answering, you may make a request, one per turn, by replying with only the request tag:\n"
    "{menu}\n"
    "Each request costs the user time, so make one only when you need it. When you are ready, answer the "
    "question directly and briefly.")
REQUEST_RE = re.compile(r"<request>\s*([A-Za-z_]+)\s*</request>")
NOT_AVAILABLE = "[That request is not available here. Please answer the question.]"
CONFIRM_TURN = '[You read back to the user: "Did you ask: {reading}?"] The user replies: "{reply}"'
CHOOSE_TURN = "[The user was shown these readings of their question: {opts}] The user replies: \"{reply}\""


def system_prompt(actions: str) -> str:
    seen, lines = set(), []
    for a in actions:
        if LETTER_TAG[a] not in seen:
            seen.add(LETTER_TAG[a])
            lines.append("- " + MENU[a])
    return SYSTEM_PROMPT.format(menu="\n".join(lines))


def parse_action(text: str) -> str | None:
    """Tag name of the request in a reply, or None for an answer. A reply counts as a request only if the
    request tag is its whole content (surrounding whitespace allowed); a tag inside a longer answer is
    an answer (the reward then fails it: hbf.grpo.reward.correct rejects '<request')."""
    t = text.strip()
    if t.startswith("- "):  # the base model sometimes copies the menu's bullet (dry run 10975820)
        t = t[2:].strip()
    m = REQUEST_RE.fullmatch(t)
    return m.group(1).lower() if m else None


@dataclass
class Episode:
    task_id: str
    item_id: str
    cond_tag: str
    severity: str | None
    messages: list = field(default_factory=list)   # neutral format, see media()
    letters: str = ""                             # served requests in order, e.g. "IA"
    n_requests: int = 0                           # incl. unavailable / repeated ones
    answer: str | None = None
    done: bool = False
    turns: list = field(default_factory=list)     # per assistant turn: {text, action, served}

    @property
    def state(self) -> str:
        return T.canon(self.letters)


def media_audio(path: str, span) -> dict:
    return {"type": "audio", "path": path, "span": list(span) if span else None}


def media_image(path: str) -> dict:
    return {"type": "image", "path": path}


class QAEnv:
    """One environment over a ToolStore (one condition) plus the C/K cache."""

    def __init__(self, store: T.ToolStore, readback: dict | None, actions: str = "AI", max_requests: int = 2,
                 desc_letter: str = "D"):
        self.store, self.readback = store, readback or {}
        self.actions = "".join(a for a in actions if a != ("E" if desc_letter == "D" else "D"))
        self.max_requests = max_requests
        self.desc_letter = desc_letter
        self.system = system_prompt(self.actions)

    # -- episode --
    def reset(self, task: dict) -> Episode:
        rec = task["rec"]
        ep = Episode(task_id=task["task_id"], item_id=rec["item_id"], cond_tag=task["cond_tag"],
                     severity=rec["severity"])
        ep.messages = [{"role": "system", "content": self.system},
                       {"role": "user", "content": self.user_speech(rec)}]
        return ep

    def user_speech(self, rec: dict):
        if rec["condition"] == "text":
            return rec["text"]
        span = self.store.spans.get(rec["audio_path"])
        if span is None:
            raise KeyError(f"no VAD span for {rec['audio_path']} (run hbf.asr.transcripts)")
        return [media_audio(rec["audio_path"], span)]

    def servable(self, ep: Episode, letter: str, rec: dict) -> bool:
        if letter not in self.actions or letter in ep.letters:
            return False
        if letter in T.IMAGES and any(x in T.IMAGES for x in ep.letters):
            return False
        if letter == "A" and (not rec.get("audio_path") or self.store.asr is None
                              or self.store.asr.get(rec["audio_path"]) is None):
            return False
        if letter in "CK":
            rb = self.readback.get((ep.cond_tag, rec["item_id"]))
            if rb is None:
                return False
            if letter == "K" and "C" in ep.letters and rb["confirm_reply"] == "yes":
                return False
            if letter == "K" and not self._choose_view(rb, "C" in ep.letters)[0]:
                return False
        return True

    def step(self, ep: Episode, task: dict, text: str) -> Episode:
        """Apply one assistant reply. Appends the assistant message (+ the tool output) to ep.messages."""
        assert not ep.done
        rec = task["rec"]
        text = (text or "").strip()
        ep.messages.append({"role": "assistant", "content": text})
        tag = parse_action(text)
        if tag is None:
            ep.answer, ep.done = text, True
            ep.turns.append({"text": text, "action": None, "served": None})
            return ep
        ep.n_requests += 1
        if ep.n_requests > self.max_requests:
            ep.done = True
            ep.turns.append({"text": text, "action": tag, "served": False, "over_budget": True})
            return ep
        letter = TAGS.get(tag)
        if letter == "D":
            letter = self.desc_letter
        ok = letter is not None and self.servable(ep, letter, rec)
        ep.turns.append({"text": text, "action": tag, "served": bool(ok)})
        if not ok:
            ep.messages.append({"role": "user", "content": NOT_AVAILABLE})
            return ep
        ep.letters += letter
        ep.messages.append({"role": "user", "content": self.tool_turn(ep, rec, letter)})
        return ep

    # -- tool outputs (fixed lookups) --
    def tool_turn(self, ep: Episode, rec: dict, letter: str):
        s = self.store
        if letter == "A":
            return T.ASR_ATTACH.format(transcript=s.asr_text(rec))
        if letter == "I":
            p = s.image(rec)
            return [media_image(p), {"type": "text", "text": T.USER_IMAGE_TEXT}] if p else T.USER_NO_IMAGE
        if letter in "DE":
            d = s.description(rec, letter)
            return T.USER_DESC.format(desc=d) if d else T.USER_NO_IMAGE
        rb = self.readback[(ep.cond_tag, rec["item_id"])]
        if letter == "C":
            return CONFIRM_TURN.format(reading=rb["greedy"], reply="Yes." if rb["confirm_reply"] == "yes" else "No.")
        cands, reply = self._choose_view(rb, "C" in ep.letters)
        opts = " ".join(f'{i + 1}. "{c}"' for i, c in enumerate(cands))
        return CHOOSE_TURN.format(opts=opts, reply=reply)

    @staticmethod
    def _choose_view(rb: dict, after_no: bool):
        """Candidates as shown (after a confirm 'no' the read-back reading is not offered again) + reply."""
        from hbf.envs.confirm import NONE_OF_THEM, ORDINALS
        cands, pick = list(rb["candidates"]), rb["pick"]
        if after_no:
            cands = [c for c in cands if c != rb["greedy"]]
            pick = next((i for i, c in enumerate(cands) if c == rb["candidates"][pick]), None) \
                if pick is not None else None
        return cands, (NONE_OF_THEM if pick is None else ORDINALS[pick])

    def forced(self, task: dict, state: str, system: str | None = None) -> Episode:
        """The episode prefix of a fixed request state (used for oracle state runs and SFT targets):
        the canonical request replies in ORDER, each followed by its tool output. Returns the episode
        ready for the answer turn. `system` overrides the system prompt (oracle runs use the plain one)."""
        ep = self.reset(task)
        if system is not None:
            ep.messages[0] = {"role": "system", "content": system}
        for letter in T.canon(state).replace("none", ""):
            ep = self.step(ep, task, f"<request>{LETTER_TAG[letter]}</request>")
            assert ep.turns[-1]["served"], (task["task_id"], state, letter)
        return ep

    def state_servable(self, task: dict, state: str) -> bool:
        ep = self.reset(task)
        for letter in T.canon(state).replace("none", ""):
            if not self.servable(ep, letter, task["rec"]):
                return False
            ep.letters += letter
        return True


# ----------------------------------------------------------------------------- rendering
def _audio_array(part: dict):
    from hbf.common.io_utils import load_audio_16k
    from hbf.envs.fdb_offline import cut
    wav = load_audio_16k(part["path"])
    return cut(wav, part["span"]) if part.get("span") else wav


def to_openai(messages: list) -> list:
    """Neutral messages -> OpenAI chat messages with base64 media (vLLM)."""
    from hbf.envs.fdb_offline import audio_part
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            parts = []
            for p in c:
                if p["type"] == "audio":
                    parts.append(audio_part(_audio_array(p)))
                elif p["type"] == "image":
                    parts.append(T.image_part(p["path"]))
                else:
                    parts.append(p)
            c = parts
        out.append({"role": m["role"], "content": c})
    return out


def to_hf(messages: list):
    """Neutral messages -> (chat messages for the processor's chat template, audios, images) in order."""
    from PIL import Image
    out, audios, images = [], [], []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            parts = []
            for p in c:
                if p["type"] == "audio":
                    audios.append(_audio_array(p))
                    parts.append({"type": "audio"})
                elif p["type"] == "image":
                    images.append(Image.open(p["path"]).convert("RGB"))
                    parts.append({"type": "image"})
                else:
                    parts.append(p)
            c = parts
        out.append({"role": m["role"], "content": c})
    return out, audios, images
