"""RL environment for the voice-command test bed (VoiceCmd).

Same protocol as the agentic beds (hbf.envs.env_agentic): the policy makes a request by replying with only
`<request>NAME</request>`; the env answers with a fixed, precomputed tool output; then the policy calls tools.

  system    hbf.voicecmd.tools.system_prompt(device) + the request menu (env_agentic.fdb_requests wording) + the 31
            VoiceCmd tool schemas rendered as the Qwen2.5 tools template does (tools_block)
  user      the user's speech: audio (synthetic CATTS render, or a real SAP-Cmd recording cut to its VAD span);
            the reference text for condition `text` (text-only dry runs)
  assistant `<request>transcript|picture|choose</request>` -> user: the tool output      (before any tool call)
            A = Parakeet-SAPC transcript (hbf.envs.request_tools.ASR_ATTACH wording, cache hbf.envs.request_tools.ASRCache)
            I = the item's screenshot (rendered from its device state) + SCREEN_NOTE; two-step items: two labelled
                screenshots of the same state, one per action's screen (meta.image_paths) + SCREEN_NOTE2
            K = "did you say...?" over up to 4 recognisers (env_agentic.asr_choice; the simulated user picks the
                option closest to what they said if its WER <= 0.5, else "none of these")
  assistant text with <tool_call>{"name", "arguments"}</tool_call> blocks -> user: <tool_response> blocks, the
            simulator's results (hbf.voicecmd.simulator.execute on the episode's device state; a failed call returns
            {"ok": false, "error": ...} and leaves the state unchanged)
  ...       up to max_tool_rounds; a reply without a tool call ends the episode.
Correct = hbf.voicecmd.grader.grade_any(initial state, [reference calls] + alternatives, attempted calls)["success"]
(final-state match, rule-based, no LLM judge). Reward = correct - request prices (+ round-5 terms in hbf.grpo.grpo_r5).

The bed plugs into the existing RL stack (rollout, GRPO, round-5 GRPO, SFT, counterfactual labels) through `install()`:
hbf.envs.env_agentic.build gains the bed "voicecmd" (other beds go to the original build, untouched), and the two places
of the round-5 code that read FDB prices (grpo_r5.prepare, cf_labels.cmd_stats) read the VoiceCmd bed's prices. The
shared modules are not edited (they run in other agents' jobs); `python -m hbf.common.vcmd <module> <args>` installs the
bed and runs the module's main.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from hbf.envs import request_tools as T
from hbf.envs import env_agentic as EA
from hbf.envs.env import Episode, NOT_AVAILABLE, media_audio, media_image, parse_action

BED = "voicecmd"
VC_MENU = {
    "A": EA.FDB_MENU["A"],
    "I": "<request>picture</request>: see a screenshot of what is on the user's screen right now",
    "K": EA.FDB_MENU_K_ASR,
}
SCREEN_NOTE = "[Screenshot of the user's screen right now.]"
FT_SCREEN = "[A screenshot of the user's screen right now.]"
# two-step items: two screenshots of the same device and state, one per action's screen
SCREEN_NOTE2 = "[Two screenshots of the user's device right now, one for each part of the request.]"
FT_SCREEN2 = "[Two screenshots of the user's device right now, one for each part of the request.]"


def screen_parts(paths: list[str], note1: str, note2: str) -> list[dict]:
    """The picture tool's output: one screenshot + note, or two labelled screenshots + note."""
    if len(paths) == 1:
        return [media_image(paths[0]), {"type": "text", "text": note1}]
    out = []
    for i, p in enumerate(paths):
        out += [{"type": "text", "text": f"Screenshot {i + 1}:"}, media_image(p)]
    return out + [{"type": "text", "text": note2}]
FT_CHOOSE = '[Before this, you asked the user: "{question}" The user replied: "{reply}"]'  # hbf.evaluate.eval_firstturn
NO_SCREEN = "[No screenshot is available.]"
DEFAULT_PRICES = {"A": 0.01, "K": 0.05, "I": 0.15}  # round 3/5 prices
DEFAULT_CHOOSE_ASR = ["parakeet-sapc-soup", "parakeet-sapc12-syn", "parakeet-unified-en", "whisper-large-v3"]
_ORIG_BUILD = EA.build


def resolve(p: str) -> str:
    from hbf.common.io_utils import DATA_DIR
    return str(p).replace("$DATA_DIR", str(DATA_DIR))


def tools_block() -> str:
    """The tool block of configs/eval/chat_templates/qwen2.5-omni-7b-tools.jinja over the 31 VoiceCmd tools."""
    from hbf.voicecmd import tools as VT
    return ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
            "function signatures within <tools></tools> XML tags:\n<tools>"
            + "".join("\n" + json.dumps(t, ensure_ascii=False) for t in VT.openai_tools())
            + "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
              "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
              "<args-json-object>}\n</tool_call>")


def system_prompt(device_type: str, actions: str) -> str:
    from hbf.voicecmd import tools as VT
    return VT.system_prompt(device_type) + EA.fdb_requests(VC_MENU, actions) + tools_block()


def wrap_bare_json(text: str) -> str | None:
    """A reply that starts with a bare {"name": <VoiceCmd tool>, "arguments": ..} object -> wrapped in <tool_call> tags
    (as hbf.envs.loop.wrap_bare_json does for the FDB tools)."""
    from hbf.voicecmd import tools as VT
    t = (text or "").strip()
    if not t.startswith("{"):
        return None
    try:
        obj, end = json.JSONDecoder().raw_decode(t)
    except ValueError:
        return None
    if not (isinstance(obj, dict) and obj.get("name") in VT.TOOL_NAMES):
        return None
    return "<tool_call>\n" + t[:end] + "\n</tool_call>" + t[end:]


def parse_calls(text: str) -> tuple[list[dict], str]:
    """-> ([{"name", "arguments"}], spoken text). Arguments that are not valid JSON are kept as the raw string (the
    simulator then returns an error for that call)."""
    from hbf.envs.fdb_offline import lenient_tool_calls
    t = wrap_bare_json(text) or text
    tcs, spoken = lenient_tool_calls(t, 0, 0)
    out = []
    for tc in tcs:
        a = tc.function.arguments
        try:
            a = json.loads(a) if isinstance(a, str) and a.strip() else (a or {})
        except Exception:  # noqa: BLE001
            pass
        out.append({"name": tc.function.name, "arguments": a})
    return out, spoken


# ----------------------------------------------------------------------------- shared caches
_STATES: dict = {}
_SPANS: list = []


def spans() -> "T.SpanCache":
    if not _SPANS:
        _SPANS.append(T.SpanCache())
    return _SPANS[0]


def load_state(rec: dict) -> dict:
    p = rec["meta"]["state_path"]
    if p not in _STATES:
        blob = Path(p).read_text()
        st = json.loads(blob)
        sha = (rec.get("meta") or {}).get("state_sha256")
        if sha and hashlib.sha256(blob.encode()).hexdigest() != sha:
            # the committed state file is canonical (open issue 8); warn, do not stop
            print(f"[voicecmd] WARNING state sha256 mismatch for {rec['item_id']} ({p})", flush=True)
        _STATES[p] = st
    return _STATES[p]


def references(rec: dict) -> list[list[dict]]:
    ref = rec["reference"]
    return [ref["calls"]] + list(ref.get("alternatives") or [])


def said_text(rec: dict) -> str:
    """What the user meant to say: SAP-Cmd = the SAP transcript of the recording without its parenthesised false starts
    (else the prompt), synthetic = the render text (meta.gen_text, else text)."""
    import re
    m = rec.get("meta") or {}
    if m.get("sap_transcript"):  # SAP marks false starts / repetitions in parentheses: "(turn) Turn on the light", "(t-)"
        t = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", m["sap_transcript"])).strip()
        if t:
            return t
    return (m.get("gen_text") or rec["text"]).strip()


def item_key(rec: dict) -> str:
    """Pairing / clustering key: the SAP command (its 4 level recordings), else the scenario id."""
    m = rec.get("meta") or {}
    return m.get("command_id") or rec["item_id"]


def device_of(rec: dict) -> str:
    return (rec.get("meta") or {}).get("device_type") or "phone"


def level_of(rec: dict) -> str:
    m = rec.get("meta") or {}
    if m.get("real_level"):
        return m["real_level"]
    if rec["condition"] == "vc_typical":
        return "typical"
    return rec.get("severity") or rec["condition"]


# ----------------------------------------------------------------------------- env
class VoiceCmdEnv:
    bed = BED

    def __init__(self, images: dict, actions: str = "AIK", max_requests: int = 3, max_tool_rounds: int = 4,
                 prices: dict | None = None, choose_asr: list[str] | None = None, asr_tool: str = "parakeet-sapc-soup",
                 hide_menu: bool = False, speech_asr: str | None = None, voi_tasks: set | None = None,
                 voi_mu: float = 0.0, firstturn: bool = False):
        """images: item_id -> [screenshot path(s)]. prices: {letter: price} (every request turn adds its letter's price to
        ep.cost, an unknown / unservable request the highest price, as FDBEnv); None -> ep.cost stays None and the
        reward is correct - lam * requests. hide_menu (B1 zero-shot base model): the no-request prompt, requests still
        servable for forced fixed states. speech_asr (B3 cascade): the recogniser's transcript stands for the audio.
        firstturn (zero-shot base model under fixed states, as hbf.evaluate.eval_firstturn's harness, round 5b): implies
        hide_menu; the forced requests' outputs are placed in the FIRST USER TURN after the speech (A caption, then the
        screenshot + FT_SCREEN, then the "did you say" exchange as text), with no assistant request turns in the
        context (the base model imitates forced request turns: VoiceCmd dry run 11306658). Prices as for the env."""
        self.images, self.actions, self.max_requests = images, actions, max_requests
        self.max_tool_rounds, self.prices = max_tool_rounds, prices
        self.choose_asr = choose_asr or DEFAULT_CHOOSE_ASR
        self.asr = EA.asr_cache(asr_tool) if asr_tool else None
        self.spans = spans()
        self.speech_asr, self.voi_tasks, self.voi_mu = speech_asr, voi_tasks or set(), voi_mu
        self.corrected_eta = None
        self.firstturn = firstturn
        menu_actions = "" if (hide_menu or firstturn) else actions
        self.systems = {d: system_prompt(d, menu_actions) for d in ("phone", "desktop")}

    # FDBEnv's request accounting and forced prefixes work unchanged on this env
    charge = EA.FDBEnv.charge
    forced = EA.FDBEnv.forced
    state_servable = EA.FDBEnv.state_servable

    def charge_corrected(self, ep, rec):  # no CORRECTED line on VoiceCmd
        return None

    def reset(self, task: dict) -> Episode:
        rec = task["rec"]
        ep = Episode(task_id=task["task_id"], item_id=rec["item_id"], cond_tag=task["cond_tag"], severity=rec["severity"])
        ep.messages = [{"role": "system", "content": self.systems[device_of(rec)]},
                       {"role": "user", "content": self.user_speech(rec)}]
        ep.actual_calls, ep.call_results, ep.spoken, ep.tool_rounds, ep.tool_errors = [], [], [], 0, []
        ep.dstate = load_state(rec)
        ep.cost = 0.0 if self.prices else None
        ep.corrected, ep.corrected_wer, ep.grade = None, None, None
        return ep

    def user_speech(self, rec: dict):
        if rec["condition"] == "text" or not rec.get("audio_path"):
            return rec["text"]
        if self.speech_asr:
            t = EA.asr_cache(self.speech_asr).get(rec["audio_path"])
            if t is None:
                raise KeyError(f"no {self.speech_asr} transcript for {rec['audio_path']} (run hbf.asr.voicecmd_asr)")
            return t if t.strip() else "..."
        span = self.spans.get(rec["audio_path"])
        if span is None:
            raise KeyError(f"no VAD span for {rec['audio_path']} (run hbf.asr.voicecmd_asr)")
        return [media_audio(rec["audio_path"], span)]

    def choice_view(self, rec: dict):
        r = dict(rec, meta=dict(rec.get("meta") or {}, gen_text=said_text(rec)))
        return EA.asr_choice(r, self.choose_asr)

    def servable(self, ep: Episode, letter: str, rec: dict) -> bool:
        if letter not in self.actions or letter in ep.letters or ep.tool_rounds:
            return False
        if letter == "A":
            return bool(rec.get("audio_path")) and self.asr is not None and self.asr.get(rec["audio_path"]) is not None
        if letter == "I":
            return bool(self.images.get(rec["item_id"]))
        if letter == "K":
            return self.choice_view(rec) is not None
        return False

    def step(self, ep: Episode, task: dict, text: str) -> Episode:
        from hbf.voicecmd import simulator as SIM
        rec = task["rec"]
        text = (text or "").strip()
        tag = parse_action(text)
        if tag is not None and getattr(ep, "locked", False):  # fixed request policy: refused, not counted
            EA.locked_request(self, ep, text, tag)
            return ep
        if tag is not None and self.firstturn and len(ep.messages) == 2:  # forced prefix -> first user turn
            letter = EA.TAGS.get(tag)
            ok = letter is not None and self.servable(ep, letter, rec)
            ep.n_requests += 1
            self.charge(ep, task, tag)
            ep.turns.append({"text": text, "action": tag, "served": bool(ok), "firstturn": True})
            if ok:
                ep.letters += letter
                u = ep.messages[1]["content"]
                u = [{"type": "text", "text": u}] if isinstance(u, str) else list(u)
                out = self.tool_turn(ep, rec, letter)
                if letter == "I":
                    out = screen_parts(self.images[rec["item_id"]], FT_SCREEN, FT_SCREEN2)
                elif letter == "K":
                    v = self.choice_view(rec)
                    out = [{"type": "text", "text": FT_CHOOSE.format(question=v["question"], reply=v["reply"])}]
                else:
                    out = [{"type": "text", "text": out}]
                ep.messages[1] = {"role": "user", "content": u + out}
            return ep
        if tag is not None:
            ep.messages.append({"role": "assistant", "content": text})
            ep.n_requests += 1
            self.charge(ep, task, tag)
            if ep.n_requests > self.max_requests:
                ep.done = True
                ep.turns.append({"text": text, "action": tag, "served": False, "over_budget": True})
                return ep
            letter = EA.TAGS.get(tag)
            ok = letter is not None and self.servable(ep, letter, rec)
            ep.turns.append({"text": text, "action": tag, "served": bool(ok)})
            if not ok:
                ep.messages.append({"role": "user", "content": NOT_AVAILABLE})
                return ep
            ep.letters += letter
            ep.messages.append({"role": "user", "content": self.tool_turn(ep, rec, letter)})
            return ep
        calls, spoken = parse_calls(text)
        ep.messages.append({"role": "assistant", "content": text})
        if spoken:
            ep.spoken.append(spoken)
        ep.turns.append({"text": text, "action": None, "n_calls": len(calls), "round": ep.tool_rounds})
        if not calls or ep.tool_rounds >= self.max_tool_rounds:
            ep.answer, ep.done = " ".join(ep.spoken), True
            return ep
        outs = []
        for c in calls:
            ep.dstate, res = SIM.execute(ep.dstate, c)
            ep.actual_calls.append(c)
            ep.call_results.append(res)
            if not res.get("ok"):
                ep.tool_errors.append({"name": c.get("name"), "error": res.get("error")})
            outs.append(json.dumps(res, ensure_ascii=False))
        ep.tool_rounds += 1
        ep.messages.append({"role": "user", "content": EA.tool_response_text(outs)})
        return ep

    def tool_turn(self, ep: Episode, rec: dict, letter: str):
        if letter == "A":
            return T.ASR_ATTACH.format(transcript=self.asr.get(rec["audio_path"]))
        if letter == "I":
            return screen_parts(self.images[rec["item_id"]], SCREEN_NOTE, SCREEN_NOTE2)
        v = self.choice_view(rec)
        return EA.CHOOSE_TURN.format(question=v["question"], reply=v["reply"])

    def grade(self, ep: Episode, task: dict) -> dict:
        from hbf.voicecmd.grader import grade_any
        if ep.grade is None:
            ep.grade = grade_any(load_state(task["rec"]), references(task["rec"]), ep.actual_calls)
        return ep.grade

    def correct(self, ep: Episode, task: dict) -> bool:
        return ep.answer is not None and bool(self.grade(ep, task)["success"])


# ----------------------------------------------------------------------------- tasks + envs from a config
def screen2_misses(paths: list[str]) -> set:
    """Two-step item ids whose second screenshot could not show the second action's context (images manifests v3 / v4,
    meta.screen2.ok false; train only, 2026-11-28): left out of training so no item lacks context for both actions."""
    from hbf.common.schema import read_manifest
    out = set()
    for m in paths or []:
        for p in _globs([m]):
            for r in read_manifest(p):
                s2 = (r.get("meta") or {}).get("screen2")
                if s2 is not None and not s2.get("ok"):
                    out.add(r["item_id"])
    return out


def load_images(paths: list[str]) -> dict:
    from hbf.common.schema import read_manifest
    out = {}
    for m in paths or []:
        hits = _globs([m])  # a glob over versions reads them in order: the latest version of an item wins
        if not hits:
            print(f"[voicecmd] WARNING no image manifest {m}", flush=True)
        for p in hits:
            for r in read_manifest(p):
                if r.get("image_path"):  # meta.image_paths: two-step items carry two screenshots (images v3 / v4)
                    paths = (r.get("meta") or {}).get("image_paths") or [r["image_path"]]
                    out[r["item_id"]] = [x for x in paths if x]
    return out


def _globs(pats) -> list[str]:
    import glob

    from hbf.common.io_utils import REPO
    out = []
    for p in pats:
        p = resolve(p)
        hits = sorted(glob.glob(p if os.path.isabs(p) else str(REPO / p)))
        out += [h for h in hits if h not in out]
    return out


def build_bed(cfg: dict, b: dict, limit: int | None = None):
    from hbf.common.schema import read_manifest
    images = load_images(b.get("image_manifests"))
    drop = screen2_misses(b.get("image_manifests")) if b.get("exclude_screen2_misses") else set()
    if drop:
        print(f"[voicecmd] leaving out {len(drop)} two-step items without a second-action screenshot", flush=True)
    tasks, envs = [], {}
    for c in b["conditions"]:
        mans = _globs(c["manifests"])
        if not mans:
            print(f"[voicecmd] WARNING no manifests for {c['cond_tag']}: {c['manifests']}", flush=True)
            continue
        envs[(BED, c["cond_tag"])] = VoiceCmdEnv(
            images, b.get("actions", "AIK"), b.get("max_requests", 3), b.get("max_tool_rounds", 4),
            prices=b.get("prices"), choose_asr=b.get("choose_asr"), asr_tool=cfg.get("asr_tool", "parakeet-sapc-soup"),
            hide_menu=bool(b.get("hide_menu")), speech_asr=b.get("speech_asr"), firstturn=bool(b.get("firstturn")))
        recs = []
        for m in mans:
            for r in read_manifest(m):
                if r["condition"] != c["condition"] or r["severity"] != c.get("severity"):
                    continue
                if c.get("real_level") and (r.get("meta") or {}).get("real_level") != c["real_level"]:
                    continue
                if cfg.get("split") and r["split"] != cfg["split"]:
                    continue
                if r["item_id"] in drop:
                    continue
                if c.get("zero_error") is not None and bool((r.get("meta") or {}).get("zero_error")) != c["zero_error"]:
                    continue
                recs.append(r)
        recs.sort(key=lambda r: r["item_id"])
        tasks += [{"task_id": f"{BED}:{c['cond_tag']}/{r['item_id']}", "bed": BED, "cond_tag": c["cond_tag"], "rec": r}
                  for r in recs]
    if limit:
        keys = sorted({item_key(t["rec"]) for t in tasks}, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        keep = set(keys[:limit])
        tasks = [t for t in tasks if item_key(t["rec"]) in keep]
    return tasks, envs


def build(cfg: dict, limit: int | None = None, beds: list[str] | None = None):
    """env_agentic.build with the VoiceCmd bed: the bed "voicecmd" is built here, any other bed by the original."""
    tasks, envs = [], {}
    other = {k: v for k, v in cfg["beds"].items() if k != BED}
    if other and (not beds or set(beds) & set(other)):
        t, e = _ORIG_BUILD(dict(cfg, beds=other), limit=limit, beds=beds)
        tasks += t
        envs.update(e)
    if BED in cfg["beds"] and (not beds or BED in beds):
        t, e = build_bed(cfg, cfg["beds"][BED], limit)
        tasks += t
        envs.update(e)
    return tasks, envs


def bed_prices(cfg: dict) -> dict:
    b = cfg["beds"].get(BED) or cfg["beds"].get("fdb") or {}
    return b.get("prices") or DEFAULT_PRICES


# ----------------------------------------------------------------------------- install into the RL stack
_INSTALLED = False


def install():
    """Route env_agentic.build through `build` and the round-5 FDB price lookups through `bed_prices` (in-process only;
    no shared file is edited)."""
    global _INSTALLED
    if _INSTALLED:
        return
    EA.build = build
    from hbf.labels import cf_labels as CF
    from hbf.grpo import grpo_r5 as G5
    from hbf.labels import r5_reward as R

    def prepare(cfg: dict, limit: int | None):
        r5 = cfg["r5"]
        tasks, envs = G5.build_tasks(cfg, limit=limit)
        prices = bed_prices(cfg)
        lp = G5.labels_path(cfg, limit is not None)
        labels = R.load_labels(lp)
        summ = {t["task_id"]: R.summarize_task(labels.get(t["task_id"]), prices) for t in tasks}
        voi = R.voi_tasks(labels)
        for env in envs.values():
            env.voi_tasks = voi
            env.voi_mu = float(r5.get("mu", 0.0))
        n_lab = sum(1 for t in tasks if t["task_id"] in labels)
        print(f"[grpo_r5/voicecmd] variant {r5['variant']}: labels {lp} cover {n_lab}/{len(tasks)} tasks; voi {len(voi)};"
              f" mu {r5.get('mu', 0.0)}", flush=True)
        if not n_lab:
            print("[grpo_r5/voicecmd] WARNING: no labels; shape/inject act as r0 and mu charges nothing", flush=True)
        return tasks, envs, labels, summ

    def cmd_stats(cfg, args):
        dry = args.limit is not None
        labs = R.load_labels(CF.labels_path(cfg, dry))
        st = R.label_stats(labs, bed_prices(cfg), tier_of=tier_of_task)
        p = CF.labels_dir(cfg, dry) / "stats.json"
        json.dump(st, open(p, "w"), indent=1)
        for k in sorted(st):
            print(k, json.dumps(st[k]), flush=True)
        return 0

    G5.prepare = prepare
    CF.cmd_stats = cmd_stats
    _INSTALLED = True


def tier_of_task(task_id: str) -> str:
    """Level of a task id from its cond_tag (voicecmd:<cond_tag>/<item>): typical / mild / moderate / severe /
    clear (SAP-Cmd)."""
    c = task_id.split(":", 1)[1].split("/", 1)[0]
    for t in ("clear", "mild", "moderate", "severe"):
        if t in c:
            return t
    return "typical"
