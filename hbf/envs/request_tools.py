"""Tools of the voice agent: atypical-speech ASR, ask the user to repeat, request an image.

Every tool output is a deterministic lookup, decided before any model runs, so an episode is a
pure function of (item, condition, state, seed) and the same code can serve as the RL environment:

  * atypical_asr(item)   -> transcript of the item's ORIGINAL request (take 1), from a cache filled
                            offline by hbf/asr/transcripts.py (one ASR model, fixed decoding);
  * ask_repeat(item, k)  -> the k-th repeat = a second recording of the same item in the same voice,
                            from the test bed's
                            take manifests `<condition manifest stem>_take{2,3}.jsonl`. Never audio
                            generated from the model's hypothesis. None if no take exists;
  * request_image(item)  -> the item's image from manifests/images/ (joined on item_id), or the
                            answer "no picture" when the item has none. Never generated at test time.

A *state* is the multiset of requests already made, written canonically as a string over
A (asr), R (repeat), I (image) in that order, "none" for the empty one: "A", "AR", "ARRI", ...
The conversation shown to the model for a state is fixed: system, user turn (take 1, with the ASR
transcript attached to it if A was requested; asr_format "tool" renders it as a tool exchange instead),
then the exchanges in canonical order (R..., I), then the model acts. The model's own low-confidence
attempts are not kept in the context: the controller (the policy) issues the request instead.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path

from hbf.common.schema import read_manifest
from hbf.common.io_utils import DATA_DIR, REPO, read_jsonl

ACTIONS = {"A": "atypical_asr", "T": "typical_asr", "U": "whisper_asr", "R": "ask_repeat", "I": "request_image", "D": "describe_full",
           "E": "describe_content", "C": "confirm", "K": "choose", "V": "confirm_voice", "W": "choose_voice"}
# C (confirm) and K (choose among <= 3 candidates; hbf/envs/confirm.py) act on the proposal(s) of the state
# without them, so they always come last and at most one of them is used per episode.
# C / K: the simulated user's reply is text (the user taps yes/no or an option); V / W: the same decisions,
# answered with a reply clip in the item's voice (supplied in manifests/conditions/confirm_replies_*).
# D / E : the agent asks for the picture, a separate VLM's offline description of the item's
# image arrives as text: D = desc_full (everything visible, incl. text), E = desc_content (objects, layout,
# document type; no text, numbers, names or codes; leak-checked). One image-type request (I, D or E) per episode.
# T / U (typical-ASR control, 2026-11-05): the A slot filled by a typical-speech ASR instead of the SAPC model,
# rendered exactly like A (transcript attached to the user turn, same caption). T = the SAPC soup's own base
# checkpoint (parakeet-unified-en-0.6b, typical speech only), U = whisper-large-v3. One ASR-type request per episode.
ORDER = "ATURIDECKVW"
ASRS = "ATU"
CONTROL_ASR = {"T": "parakeet-unified-en", "U": "whisper-large-v3"}  # config `control_asr` overrides
CONFIRMS = "CKVW"
IMAGES = "IDE"
DESC_FIELDS = {"D": "desc_full", "E": "desc_content"}

# Fixed wording of the requests and of the simulated user's replies.
ASK_REPEAT = "Sorry, I didn't quite catch that. Could you please say it again?"
ASK_IMAGE = ("Could you show me a picture of what you mean, for example a photo, a document or a "
             "screenshot?")
USER_IMAGE_TEXT = "Here you go."
USER_NO_IMAGE = "Sorry, I don't have a picture of that."
USER_DESC = 'Here you go. [Description of the picture from an image-description system: "{desc}"]'
ASR_TOOL_NAME = "transcribe_user_speech"
ASR_TOOL_NOTE = "speech recognizer adapted to atypical (dysarthric) speech"
ASR_ATTACH = ('[Transcript of this request from a speech recognizer for atypical speech; it may contain '
              'errors: "{transcript}"]')

# Combined transcripts (config `asr_combine: [A, T, ...]`, 2026-11-07): the A request attaches the transcripts of
# several recognizers in one caption instead of the SAPC one alone (a multi-system "second opinion"; no n-best).
ASR_DESC = {"A": "adapted to atypical speech", "T": "general-purpose", "U": "general-purpose (Whisper)"}
ASR_COMBINED = ('[Transcripts of this request from {n} speech recognizers; each may contain errors. They may '
                'disagree: use them together to work out what the user said. {items}]')


def combined_note(pairs: list[tuple[str, str]]) -> str:
    """pairs: (letter, transcript) in the config's asr_combine order."""
    items = " ".join(f'Recognizer {i + 1} ({ASR_DESC.get(L, "speech recognizer")}): "{t}"' for i, (L, t) in enumerate(pairs))
    return ASR_COMBINED.format(n=len(pairs), items=items)


# Dry runs set AGENT_CACHE=$DATA_DIR/dryrun/agent_cache so nothing lands in the real cache.
CACHE = Path(os.environ.get("AGENT_CACHE", DATA_DIR / "agent_cache"))


def canon(state: str) -> str:
    """Canonical state name: letters sorted in ORDER, "none" if empty."""
    s = "".join(sorted(state.replace("none", ""), key=ORDER.index))
    return s or "none"


def counts(state: str) -> dict:
    s = canon(state).replace("none", "")
    return {ACTIONS[a]: s.count(a) for a in ORDER}


def n_requests(state: str) -> int:
    return len(canon(state).replace("none", ""))


# Atypical tiers the analyses use: v2 (earlier results) or v3 (reference-text leak fix, CHANGELOG
# 854bb91). AGENT_TIERS=v3 switches the condition tiers.
TIER_VERSION = os.environ.get("AGENT_TIERS", "v2")


def tier_tags(version: str | None = None) -> list[str]:
    v = version or TIER_VERSION
    return [f"vc_atypical-{t}_catts-exp025_{v}" for t in ("mild", "moderate", "severe")]


def other_tier_tag(ctag: str, version: str | None = None) -> bool:
    """True for an atypical-tier cond_tag of the version NOT selected (kept out of the analyses)."""
    v = version or TIER_VERSION
    return ctag.startswith(("vc_atypical-", "vc_typical_catts-exp025_v")) and not ctag.endswith(f"_{v}")


def cond_tag(cfg: dict) -> str:
    """Folder name of a condition, e.g. vc_atypical-severe_catts-exp025_v2, original, text."""
    return cfg.get("cond_tag") or cfg["condition"]


# ----------------------------------------------------------------------------- caches
def _key(audio_path: str) -> str:
    return os.path.realpath(audio_path)


def _part(path: Path) -> Path:
    """Parallel writers (AGENT_CACHE_PART=k) append to their own part file; readers read all parts."""
    k = os.environ.get("AGENT_CACHE_PART")
    return path.with_name(f"{path.stem}.part{k}{path.suffix}") if k else path


REAL_CACHE = DATA_DIR / "agent_cache"


def _read_all(path: Path) -> list[dict]:
    """Rows of a cache file and its part files. A dry-run cache (AGENT_CACHE set elsewhere) also reads the
    real cache's copy first: spans and ASR transcripts are deterministic, so reusing them is safe."""
    rows = []
    if CACHE != REAL_CACHE:
        real = REAL_CACHE / path.relative_to(CACHE)
        rows += read_jsonl(real)
        for p in sorted(real.parent.glob(f"{real.stem}.part*{real.suffix}")):
            rows += read_jsonl(p)
    rows += read_jsonl(path)
    for p in sorted(path.parent.glob(f"{path.stem}.part*{path.suffix}")):
        rows += read_jsonl(p)
    return rows


class SpanCache:
    """Speech region per audio file (Silero VAD for real recordings, whole file for renders)."""

    def __init__(self, path: Path = CACHE / "vad_spans.jsonl"):
        self.path = _part(path)
        self.spans = {r["audio_key"]: tuple(r["span"]) for r in _read_all(path)}

    def get(self, audio_path: str):
        return self.spans.get(_key(audio_path))

    def add(self, audio_path: str, span):
        k = _key(audio_path)
        if k in self.spans:
            return
        self.spans[k] = tuple(span)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"audio_key": k, "audio_path": audio_path, "span": list(span)}) + "\n")


class ASRCache:
    """Transcripts of the VAD speech region, one file per ASR model."""

    def __init__(self, name: str):
        self.name = name
        base = CACHE / "asr" / f"{name}.jsonl"
        self.path = _part(base)
        self.text = {r["audio_key"]: r["text"] for r in _read_all(base)}

    def get(self, audio_path: str):
        return self.text.get(_key(audio_path))

    def add_many(self, rows: list[dict]):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            for r in rows:
                k = _key(r["audio_path"])
                self.text[k] = r["text"]
                f.write(json.dumps({"audio_key": k, **r}, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- store
def take_manifests(input_manifest: str) -> dict[int, Path]:
    """{2: path, 3: path} for the take manifests that exist next to a condition manifest."""
    p = REPO / input_manifest
    out = {}
    for k in (2, 3, 4):
        q = p.with_name(f"{p.stem}_take{k}.jsonl")
        if q.exists():
            out[k] = q
    return out


class ToolStore:
    """All tool outputs for one condition manifest: takes, images, ASR transcripts, VAD spans."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.takes: dict[int, dict] = {}
        for m in cfg.get("input_manifests") or [cfg["input_manifest"]]:
            for k, p in sorted(take_manifests(m).items()):
                if cfg.get("takes") is not None and k not in cfg["takes"]:
                    continue
                self.takes.setdefault(k, {}).update(
                    {r["item_id"]: r for r in read_manifest(p)
                     if r["condition"] == cfg["condition"] and r["severity"] == cfg.get("severity")})
        imgs = cfg.get("image_manifests") or ([cfg["image_manifest"]] if cfg.get("image_manifest") else [])
        self.images = {}
        for img in imgs:
            for r in read_manifest(REPO / img):
                self.images[r["item_id"]] = r
        self.asr = ASRCache(cfg["asr_tool"]["name"]) if cfg.get("asr_tool") else None
        self._ctrl_asr = {}  # T / U caches, loaded on first use
        self.cascade_asr = ASRCache(cfg["cascade_asr"]) if cfg.get("mode") == "cascade" else None
        self.spans = SpanCache()
        self._confirm = None
        self._choose = None
        self._desc = None
        self._reply_clips = None

    # -- raw tool outputs (deterministic) --
    def repeat_audio(self, rec: dict, k: int) -> str | None:
        """Audio path of the k-th repeat (k = 1, 2, ...): take k+1; if that take failed QC for this
        item, the next available take is used. None when no further take exists."""
        avail = [t for t in sorted(self.takes) if rec["item_id"] in self.takes[t]]
        return self.takes[avail[k - 1]][rec["item_id"]]["audio_path"] if len(avail) >= k else None

    def image(self, rec: dict) -> str | None:
        r = self.images.get(rec["item_id"])
        return r["image_path"] if r else None

    def asr_cache(self, letter: str = "A") -> "ASRCache":
        if letter == "A":
            return self.asr
        if letter not in self._ctrl_asr:
            self._ctrl_asr[letter] = ASRCache((self.cfg.get("control_asr") or CONTROL_ASR)[letter])
        return self._ctrl_asr[letter]

    def asr_text(self, rec: dict, letter: str = "A") -> str:
        cache = self.asr_cache(letter)
        t = cache.get(rec["audio_path"])
        if t is None:
            raise KeyError(f"no {cache.name} transcript for {rec['audio_path']} (run hbf.asr.transcripts)")
        return t

    @staticmethod
    def asr_letter(state: str) -> str | None:
        """The ASR-type request of a state (A, T or U), if any."""
        return next((x for x in canon(state) if x in ASRS), None)

    def available(self, rec: dict, state: str) -> bool:
        """Whether every request in `state` can be served for this item (repeats need takes;
        the ASR tool needs audio; an image request is always answerable, possibly with 'no picture')."""
        c = counts(state)
        if c["ask_repeat"] and self.repeat_audio(rec, c["ask_repeat"]) is None:
            return False
        if c["atypical_asr"] and (not rec.get("audio_path") or self.asr is None):
            return False
        if sum(c[ACTIONS[x]] for x in ASRS) > 1:
            return False  # one ASR-type request (A, T or U) per episode
        if (c["typical_asr"] or c["whisper_asr"]) and not rec.get("audio_path"):
            return False
        if sum(c[ACTIONS[x]] for x in IMAGES) > 1:
            return False  # one image-type request per episode
        if (c["describe_full"] or c["describe_content"]) and not self.cfg.get("desc_manifests"):
            return False
        n_conf = sum(c[ACTIONS[x]] for x in CONFIRMS)
        pair = (c["confirm"] == 1 and c["choose"] == 1 and n_conf == 2)  # confirm -> on "no" -> choose (text)
        if n_conf > 1 and not pair:
            return False  # otherwise one confirm-type request per episode
        if pair:
            d = self.confirm_decision(rec, state)
            v = self.choose_view(rec, state)
            if d is None or d["reply"] != "no" or v is None or not v["candidates"]:
                return False  # only reached after a "no", and only if there is something else to offer
        if c["choose"] or c["choose_voice"]:
            d = self.choose_decision(rec, state)
            if d is None or (c["choose_voice"] and self.reply_audio(rec, d["reply"]) is None):
                return False
        if c["confirm"] or c["confirm_voice"]:
            d = self.confirm_decision(rec, state)
            if d is None or (c["confirm_voice"] and self.reply_audio(rec, d["reply"]) is None):
                return False
        return True

    def outputs(self, rec: dict, state: str) -> list[dict]:
        """The tool outputs a state consumes, in canonical order (logged in every trace)."""
        out = []
        c = counts(state)
        if c["atypical_asr"]:
            out.append({"tool": "atypical_asr", "asr_model": self.asr.name, "transcript": self.asr_text(rec)})
            for L in [x for x in (self.cfg.get("asr_combine") or []) if x != "A"]:  # logged; attached by first_turn
                out.append({"tool": ACTIONS[L], "asr_model": self.asr_cache(L).name, "transcript": self.asr_text(rec, L),
                            "combined_with": "A"})
        for letter in "TU":
            if c[ACTIONS[letter]]:
                out.append({"tool": ACTIONS[letter], "asr_model": self.asr_cache(letter).name,
                            "transcript": self.asr_text(rec, letter)})
        for k in range(1, c["ask_repeat"] + 1):
            out.append({"tool": "ask_repeat", "k": k, "audio_path": self.repeat_audio(rec, k)})
        if c["request_image"]:
            out.append({"tool": "request_image", "image_path": self.image(rec)})
        for letter, field in DESC_FIELDS.items():
            if c[ACTIONS[letter]]:
                out.append({"tool": ACTIONS[letter], "field": field, "description": self.description(rec, letter)})
        if c["confirm"] or c["confirm_voice"]:
            d = self.confirm_decision(rec, state)
            out.append({"tool": "confirm", "base_state": d["state"], "proposal": d["proposal"],
                        "readback": d["readback"], "reply": d["reply"], "reply_exact": d["reply_exact"],
                        "reply_audio": self.reply_audio(rec, d["reply"]) if c["confirm_voice"] else None})
        if c["choose"] or c["choose_voice"]:
            d = self.choose_view(rec, state)
            out.append({"tool": "choose", "base_state": d["state"], "candidates": d["candidates"],
                        "question": d["question"], "reply": d["reply"], "pick": d["pick"],
                        "after_confirm_no": d["after_confirm_no"],
                        "reply_audio": self.reply_audio(rec, d["reply"]) if c["choose_voice"] else None})
        return out

    def description(self, rec: dict, letter: str) -> str | None:
        """The item's offline image description (config desc_manifests; fields desc_fields, default
        meta.desc_full / meta.desc_content). None when the item has no image (-> 'no picture')."""
        if self._desc is None:
            self._desc = {}
            for m in self.cfg.get("desc_manifests") or []:
                for r in read_manifest(REPO / m):
                    self._desc[r["item_id"]] = r
        r = self._desc.get(rec["item_id"])
        if r is None:
            return None
        field = (self.cfg.get("desc_fields") or DESC_FIELDS)[letter]
        meta = r.get("meta") or {}
        v = (meta.get("image_description") or {}).get(field) or meta.get(field) or r.get(field)
        return v if isinstance(v, str) and v.strip() else None

    def choose_view(self, rec: dict, state: str) -> dict | None:
        """The choose request as the user sees it. After a confirm that got "no" (state with C and K),
        the rejected proposal (candidate 1) is not offered again; the user names the first right option
        among the rest."""
        from hbf.envs.confirm import NONE_OF_THEM, ORDINALS, choose_question
        d = self.choose_decision(rec, state)
        if d is None:
            return None
        c = counts(state)
        if not (c["confirm"] or c["confirm_voice"]):
            return dict(d, after_confirm_no=False)
        cands, pick = d["candidates"][1:], (d["pick"] - 1 if d["pick"] else None)
        return dict(d, candidates=cands, pick=pick, question=choose_question(cands) if cands else None,
                    reply=NONE_OF_THEM if pick is None else ORDINALS[pick], after_confirm_no=True)

    def choose_decision(self, rec: dict, state: str) -> dict | None:
        if self._choose is None:
            from hbf.envs.confirm import load_choose
            self._choose = load_choose(self.cfg["model"])
        base = canon(canon(state).replace("K", "").replace("W", "").replace("C", "").replace("V", ""))
        return self._choose.get((cond_tag(self.cfg), base, rec["item_id"]))

    def confirm_decision(self, rec: dict, state: str) -> dict | None:
        if self._confirm is None:
            from hbf.envs.confirm import load_cache
            self._confirm = load_cache(self.cfg["model"])
        base = canon(canon(state).replace("C", "").replace("V", "").replace("K", "").replace("W", ""))
        return self._confirm.get((cond_tag(self.cfg), base, rec["item_id"]))

    def reply_audio(self, rec: dict, reply: str) -> str | None:
        """Reply clip in the item's voice (config confirm_replies: audio), supplied in
        manifests/conditions/confirm_replies_catts-exp025_v2.jsonl, keyed by (meta.ref_speaker_id, reference
        phrase); one of the 3 takes, chosen by a fixed hash of the item id. None (-> not servable) for
        conditions without such clips (original recordings, text)."""
        if self._reply_clips is None:
            self._reply_clips = {}
            for m in self.cfg.get("reply_manifests") or ["manifests/conditions/confirm_replies_catts-exp025_v2.jsonl"]:
                for r in read_manifest(REPO / m):
                    k = ((r.get("meta") or {}).get("ref_speaker_id"), r["reference"])
                    # a replaced clip keeps the sort position of the clip it replaces, so every item picks the same take
                    key = (r.get("meta") or {}).get("v2_audio_path") or r["audio_path"]
                    self._reply_clips.setdefault(k, []).append((key, r["audio_path"]))
        spk = (rec.get("meta") or {}).get("ref_speaker_id")
        phrase = {"yes": "yes", "no": "no"}.get(reply) or reply.lower().rstrip(".")
        clips = [a for _, a in sorted(self._reply_clips.get((spk, phrase), []))]
        if not clips:
            return None
        import hashlib
        return clips[int(hashlib.sha256(rec["item_id"].encode()).hexdigest(), 16) % len(clips)]

    # -- rendering into chat messages --
    def user_content(self, rec: dict, audio_path: str | None = None):
        """Content of a user speech turn: audio (omni), the cascade's own Whisper transcript, or text."""
        mode = self.cfg["mode"]
        if self.cfg["condition"] == "text":
            return rec["text"]
        audio_path = audio_path or rec["audio_path"]
        if mode == "cascade":
            t = self.cascade_asr.get(audio_path)
            if t is None:
                raise KeyError(f"no {self.cascade_asr.name} transcript for {audio_path}")
            return t if t.strip() else "..."
        from hbf.common.io_utils import load_audio_16k
        from hbf.envs.fdb_offline import audio_part, cut
        span = self.spans.get(audio_path)
        if span is None:
            raise KeyError(f"no VAD span for {audio_path} (run hbf.asr.transcripts)")
        return [audio_part(cut(load_audio_16k(audio_path), span))]

    def first_turn(self, rec: dict, state: str):
        """Content of the first user turn. With asr_format "attach" (default) the ASR tool's transcript
        is attached to it, like a live caption, instead of a tool exchange: Qwen2.5-Omni answers a
        tool exchange by imitating <tool_response> blocks and never acts (dry run 10955976)."""
        content = self.user_content(rec)
        letter = self.asr_letter(state)
        if self.cfg.get("asr_format", "attach") != "attach" or letter is None:
            return content
        if letter == "A" and self.cfg.get("asr_combine"):
            note = combined_note([(L, self.asr_text(rec, L)) for L in self.cfg["asr_combine"]])
        else:
            note = ASR_ATTACH.format(transcript=self.asr_text(rec, letter))
        if isinstance(content, str):
            return content + "\n\n" + note
        return list(content) + [{"type": "text", "text": note}]

    def prefix(self, rec: dict, state: str) -> list[dict]:
        """Messages inserted after the first user turn for this state."""
        msgs = []
        for o in self.outputs(rec, state):
            if o["tool"] in ("atypical_asr", "typical_asr", "whisper_asr"):
                if self.cfg.get("asr_format", "attach") == "attach":
                    continue
                cid = "call_asr_0"
                msgs.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": ASR_TOOL_NAME, "arguments": "{}"}}]})
                msgs.append({"role": "tool", "tool_call_id": cid,
                             "content": json.dumps({"transcript": o["transcript"], "recognizer": ASR_TOOL_NOTE})})
            elif o["tool"] == "ask_repeat":
                msgs.append({"role": "assistant", "content": ASK_REPEAT})
                msgs.append({"role": "user", "content": self.user_content(rec, o["audio_path"])})
            elif o["tool"] in ("describe_full", "describe_content"):
                msgs.append({"role": "assistant", "content": ASK_IMAGE})
                msgs.append({"role": "user", "content": USER_DESC.format(desc=o["description"]) if o["description"]
                             else USER_NO_IMAGE})
            elif o["tool"] == "choose":
                msgs.append({"role": "assistant", "content": o["question"]})
                clip = o["reply_audio"]
                msgs.append({"role": "user", "content": self.user_content(rec, clip) if clip else o["reply"]})
            elif o["tool"] == "confirm":
                msgs.append({"role": "assistant", "content": o["readback"]})
                if o["reply_audio"]:
                    msgs.append({"role": "user", "content": self.user_content(rec, o["reply_audio"])})
                else:
                    msgs.append({"role": "user", "content": "Yes." if o["reply"] == "yes" else "No."})
            elif o["tool"] == "request_image":
                msgs.append({"role": "assistant", "content": ASK_IMAGE})
                if o["image_path"]:
                    msgs.append({"role": "user", "content": [image_part(o["image_path"]),
                                                             {"type": "text", "text": USER_IMAGE_TEXT}]})
                else:
                    msgs.append({"role": "user", "content": USER_NO_IMAGE})
        return msgs


def image_part(path: str) -> dict:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def strip_media(messages: list[dict]) -> list[dict]:
    """Messages with audio/image payloads replaced by short placeholders (for traces)."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = [{"type": p.get("type"), "omitted": True} if p.get("type") in ("audio_url", "image_url") else p
                 for p in c]
        out.append({**m, "content": c})
    return out
