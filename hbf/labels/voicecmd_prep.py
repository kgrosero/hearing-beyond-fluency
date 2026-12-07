"""VoiceCmd RL data preparation: the rule-based SFT set.

    python -m hbf.labels.voicecmd_prep sft --config configs/rl/voicecmd_sft_v1.yaml [--limit 20] [--max-rows N]

SFT set. The round-4/5 SFT sets were built from fixed-state rollouts of the base model and a
teacher (hbf.labels.oracle_agentic build-sft): the cheapest request state whose greedy run passes, with that run's turns as
the target. VoiceCmd has exact, executable labels (every reference call runs on the item's device state and the grader
accepts it), so the target turns are the reference calls themselves, and the request state is the cheapest state whose
fixed tool outputs carry the information the calls need (the "cross" rule of build-sft, `fdb_supports`, applied to
every item):
  evidence    audio = the whisper-large-v3 transcript of the clip (proxy for what the policy hears; Qwen2.5-Omni's audio
              encoder is initialised from Whisper-large-v3), A = the Parakeet-SAPC transcript, K = the option the
              simulated user picks (none if "none of these"), I = the screenshot.
  a value is recovered when
    - it is said in the utterance (hbf.labels.oracle_agentic._said, number words as digits) and some evidence transcript says
      it too; or
    - it is an entity (contact, app, file, event, device, ...) on a screenshot (first call; two-step items also the
      second call, which has its own screenshot since images test v3 / dev v3 / train v4; the screen checks guarantee each
      target is shown among its confounds), I is in the state, and the evidence transcripts match the target better
      than every on-screen confound (rapidfuzz partial ratio, target >= 60); or
    - it is an entity the utterance does not name (deictic: "the person who just called", "this window") and I is in the
      state.
  Closed-vocabulary values the utterance does not say literally (media_control "next" for "skip this song") and optional
  entities it implies (play_media app "Audible" for "on audiobook") are inferred from the wording and not checked; but
  the best evidence transcript must be within WER < 0.5 of what the user said (the request itself must be understood).
  state       the cheapest supported state at the round-5 prices (none 0 < A .01 < K .05 < AK < I .15 < AI < IK < AIK);
              items with no supported state are left out (as build-sft's "none_target").
  target      one assistant turn with every reference call (canonical <tool_call> JSON), the simulator's responses, then
              "Done." (build-sft's closing turn); replayed through VoiceCmdEnv and kept only if it passes.
The rule decides from the caches alone (no model run), so it costs no GPU time; GRPO's counterfactual labels (cf_labels,
the SFT adapter's own fixed-state rollouts) correct the rule's choices where the policy hears better or worse than the
proxy.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

from hbf.common.io_utils import DATA_DIR, load_config, now, read_jsonl

STATE_ORDER = ["none", "A", "K", "AK", "I", "AI", "IK", "AIK"]  # by round-5 price (A .01, K .05, I .15)
PROXY_ASR = "whisper-large-v3"
WER_FLOOR = 0.5  # the best evidence transcript must be closer than this to what the user said (WER, capped at 1)


def _strip_ext(v: str) -> str:
    return re.sub(r"\.[A-Za-z0-9]{1,5}$", "", v)


def _forms(v) -> list[str]:
    if isinstance(v, list):
        return []
    s = str(v).strip()
    out = [s, _strip_ext(s)]
    m = re.match(r"(?i)^(?:meeting|call|lunch|coffee|dinner) with (.+)$", s)
    if m:
        out.append(m.group(1))
    return [x for x in dict.fromkeys(out) if x]


def _said(text: str, v: str) -> bool:
    from hbf.labels.oracle_agentic import _said as said
    return said(text or "", v)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).strip()


def needs(rec: dict) -> list[dict]:
    """The values a trajectory must get right: [{call, arg, value, match, said, forms}] over the reference calls."""
    from hbf.envs.env_voicecmd import said_text
    from hbf.voicecmd import tools as VT
    utt = said_text(rec)
    out = []
    for i, c in enumerate(rec["reference"]["calls"]):
        name, args = c["name"], c.get("arguments") or {}
        for k, v in args.items():
            m = VT.ARG_MATCH.get(name, {}).get(k)
            if isinstance(v, list):  # items: each item must be said and recovered
                for x in v:
                    out.append({"call": i, "tool": name, "arg": k, "value": str(x), "match": "text",
                                "said": _said(utt, str(x)), "forms": [str(x)]})
                continue
            if isinstance(v, bool):
                continue
            forms = _forms(v)
            said = [f for f in forms if _said(utt, f)]
            out.append({"call": i, "tool": name, "arg": k, "value": str(v), "match": m, "said": bool(said),
                        "forms": said or forms, "required": k in VT.REQUIRED.get(name, [])})
    return out


def _screen_candidates(rec: dict, value: str) -> list[str] | None:
    for cf in (rec.get("meta") or {}).get("confounds") or []:
        if _norm(_strip_ext(str(cf.get("target")))) == _norm(_strip_ext(value)):
            return [str(x) for x in cf.get("confounds") or []]
    return None


def recovered(n: dict, rec: dict, evidence: list[str], screen: bool, n_screens: int = 1) -> bool:
    """n_screens: screenshots the picture tool returns (two-step items: 2, one per call's screen)."""
    if n["said"]:
        if any(_said(e, f) for e in evidence for f in n["forms"]):
            return True
        if n["match"] == "entity" and screen and n["call"] < n_screens:
            conf = _screen_candidates(rec, n["value"])
            if conf is None:
                return False
            from rapidfuzz import fuzz

            def score(name):
                return max((fuzz.partial_ratio(_norm(_strip_ext(name)), _norm(e)) for e in evidence if e), default=0)
            st = score(n["value"])
            return st >= 60 and all(st > score(c) for c in conf)
        return False
    if n["match"] == "entity" and n.get("required", True):  # implicit (deictic) entity: the screen shows it
        return screen
    return True  # closed vocabulary inferred from the wording


def evidence_for(env, rec: dict, state: str) -> list[str]:
    from hbf.envs import env_agentic as EA
    ev = []
    w = EA.asr_cache(PROXY_ASR).get(rec["audio_path"]) if rec.get("audio_path") else rec["text"]
    if w:
        ev.append(w)
    if "A" in state and env.asr is not None:
        a = env.asr.get(rec["audio_path"])
        if a:
            ev.append(a)
    if "K" in state:
        v = env.choice_view(rec)
        if v and v["pick"] is not None:
            ev.append(v["options"][v["pick"]]["text"])
    return ev


def supported(env, task: dict, state: str) -> bool:
    rec = task["rec"]
    s = state.replace("none", "")
    if s and not env.state_servable(task, state):
        return False
    ev = evidence_for(env, rec, s)
    if not ev or min(wer_capped(said_text_of(rec), e) for e in ev) >= WER_FLOOR:
        return False
    k = len(env.images.get(rec["item_id"]) or [None])
    return all(recovered(n, rec, ev, "I" in s, k) for n in needs(rec))


def said_text_of(rec: dict) -> str:
    from hbf.envs.env_voicecmd import said_text
    return said_text(rec)


def wer_capped(ref: str, hyp: str) -> float:
    from hbf.envs.env_agentic import wer_capped as w
    return w(ref, hyp)


def cheapest_supported(env, task: dict) -> str | None:
    for s in STATE_ORDER:
        if supported(env, task, s):
            return s
    return None


# ----------------------------------------------------------------------------- SFT set
def target_turns(rec: dict) -> list[str]:
    from hbf.envs.env_agentic import tool_call_text
    return ["\n".join(tool_call_text(c["name"], c.get("arguments") or {}) for c in rec["reference"]["calls"]), "Done."]


def cmd_sft(args):
    from hbf.envs import env_agentic as EA
    from hbf.envs import env_voicecmd as V
    V.install()
    cfg = load_config(args.config)
    dry = args.limit is not None
    tasks, envs = EA.build(cfg, limit=args.limit)
    print(f"[sft-build] {len(tasks)} tasks", flush=True)
    rows, counts = [], collections.defaultdict(collections.Counter)
    for t in tasks:
        env, rec = EA.env_of(envs, t), t["rec"]
        lvl = V.level_of(rec)
        c = counts[lvl]
        c["tasks"] += 1
        if rec.get("audio_path") and EA.asr_cache(PROXY_ASR).get(rec["audio_path"]) is None:
            c["no_proxy_asr"] += 1
            continue
        st = cheapest_supported(env, t)
        if st is None:
            c["none_target"] += 1
            continue
        turns = target_turns(rec)
        ep = env.forced(t, st)
        for x in turns:
            if not ep.done:
                env.step(ep, t, x)
        if not (ep.done and env.correct(ep, t)):
            c["replay_fail"] += 1
            continue
        c["kept"] += 1
        c[f"state_{st}"] += 1
        rows.append({"task_id": t["task_id"], "bed": V.BED, "cond_tag": t["cond_tag"], "item_id": rec["item_id"],
                     "severity": rec["severity"], "level": lvl, "kind": (rec.get("meta") or {}).get("kind"),
                     "state": st, "target_turns": turns, "origin": "rule"})
    cap = args.max_rows or (cfg.get("sft") or {}).get("max_rows")
    if cap and len(rows) > cap:
        # keep whole scenarios (all their levels), in a fixed hash order, until the cap
        by = collections.defaultdict(list)
        for r in rows:
            by[r["item_id"]].append(r)
        order = sorted(by, key=lambda i: hashlib.sha256(f"sft|{i}".encode()).hexdigest())
        keep = []
        for i in order:
            if len(keep) + len(by[i]) > cap:
                break
            keep += by[i]
        rows = keep
    p = DATA_DIR / ("dryrun/rl" if dry else "") / "rl_sft" / f"{cfg.get('sft_set', cfg['name'])}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    final = collections.defaultdict(collections.Counter)
    for r in rows:
        final[r["level"]][r["state"]] += 1
    summary = {"time": now(), "config": cfg["name"], "n_rows": len(rows), "cap": cap,
               "build": {k: dict(v) for k, v in counts.items()}, "kept_states": {k: dict(v) for k, v in final.items()}}
    json.dump(summary, open(p.with_suffix(".counts.json"), "w"), indent=1)
    for k, v in sorted(counts.items()):
        print(k, json.dumps(dict(v)), "| kept states", json.dumps(dict(final[k])))
    print(f"{len(rows)} SFT trajectories -> {p}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sft"])
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-rows", type=int)
    args = ap.parse_args(argv)
    return cmd_sft(args)


if __name__ == "__main__":
    raise SystemExit(main())
