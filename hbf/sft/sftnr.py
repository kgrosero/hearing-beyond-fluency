"""Baseline B2 ("trained, SFT without request turns") on the Ego4D and VoiceCmd beds,
the counterpart of the FDB B2 (configs/rl/agentic_train_v3nr.yaml, hbf.labels.oracle_agentic sft-norequest, which asserts an
FDB bed). No shared module is edited (other agents' jobs import them): this module patches in-process only.

    python -m hbf.sft.sftnr build --config configs/rl/agentic_train_ego4nr.yaml [--limit 20]       # CPU
    python -m hbf.sft.sftnr build --config configs/rl/voicecmd_sft_nr_v1.yaml [--limit 20]         # CPU
    python -m hbf.sft.sftnr run hbf.sft.sft --config configs/rl/agentic_train_ego4nr.yaml [--limit 20]  # GPU x1
    python -m hbf.sft.sftnr run hbf.evaluate.eval_agentic run --config configs/rl/agentic_test_v4_ego4nr.yaml --beds ego4d ...
    python -m hbf.sft.sftnr run hbf.evaluate.eval_voicecmd run --config configs/rl/voicecmd_test_syn_nr_v1.yaml ...

install() (also done by `run`):
  - the VoiceCmd bed (hbf.envs.env_voicecmd.install, as hbf.common.vcmd); a VoiceCmd bed with actions "" already renders the
    no-request prompt (env_agentic.FDB_NO_REQUESTS, as the FDB B2) and refuses every request;
  - Ego4DEnv with actions "": the system prompt is the Ego4D test bed's own prompt (hbf.envs.ego4d_run.SYSTEM_PROMPT, the
    prompt of the first-turn harness hbf.evaluate.eval_firstturn) with no request paragraph. Unchanged Ego4DEnv otherwise
    (with actions "" every request is refused: not servable). Beds with a menu are untouched.
build: the SFT set of `cfg['sft_base_set']` with NO request turns. Same items, same target turns; every trajectory starts
  from state none (the user's audio only) and is replayed in this config's env (actions ""); kept when it replays to its end
  with no request. `reward_pass` = whether the env's reward passes the replayed episode (FDB B2 convention). A leak check
  runs on every kept trajectory's rendered messages: no image / audio other than the user's speech, no transcript caption,
  no camera / screenshot note, no choose exchange, no refused-request turn, no request tag in the system prompt or targets,
  and the item's served transcript (A tool, parakeet-sapc-soup cache, >= 12 characters) is not in any user-turn text
  (the system prompt is fixed per bed / device). Any violation stops.
  -> $DATA_DIR[/dryrun/rl]/rl_sft/<cfg name>.jsonl + .counts.json
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import sys

from hbf.common.io_utils import DATA_DIR, load_config, now, read_jsonl
from hbf.envs import env_agentic as EA

_INSTALLED = False


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    from hbf.envs import env_voicecmd
    env_voicecmd.install()
    orig = EA.Ego4DEnv.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        if not self.actions:  # B2: no request paragraph at all (EGO_REQUESTS with an empty menu would remain otherwise)
            from hbf.envs.ego4d_run import SYSTEM_PROMPT
            self.system = SYSTEM_PROMPT

    EA.Ego4DEnv.__init__ = init
    _INSTALLED = True


def _tier(t: dict) -> str:
    rec = t["rec"]
    m = rec.get("meta") or {}
    if m.get("real_level"):
        return m["real_level"]
    return "typical" if rec["condition"] == "vc_typical" else (rec.get("severity") or rec["condition"])


# markers of served request outputs (any of them in a no-request prompt = a leak)
def _markers() -> list[str]:
    from hbf.envs import request_tools as T
    from hbf.envs.ego4d_run import CAMERA_NOTE
    from hbf.envs import env_voicecmd as V
    from hbf.envs.env import NOT_AVAILABLE
    return [T.ASR_ATTACH.split("{")[0], CAMERA_NOTE, V.SCREEN_NOTE, V.SCREEN_NOTE2, V.FT_SCREEN, V.NO_SCREEN,
            "[You asked the user:", "[You read back to the user:", "[Before this, you asked the user:", "Did you say",
            NOT_AVAILABLE, "<request>"]


def _texts(content) -> list[str]:
    if isinstance(content, str):
        return [content]
    return [p.get("text") or "" for p in content if p.get("type") == "text"]


def leak_check(ep, row: dict, rec: dict, asr) -> list[str]:
    """-> list of violations (empty = clean)."""
    bad = []
    marks = _markers()
    sysmsg = ep.messages[0]
    if sysmsg["role"] != "system" or "<request>" in sysmsg["content"]:
        bad.append("system prompt has a request menu")
    n_audio = 0
    for i, m in enumerate(ep.messages[1:], 1):
        c = m["content"]
        if isinstance(c, list):
            for p in c:
                if p.get("type") == "image":
                    bad.append(f"image in message {i}")
                if p.get("type") == "audio":
                    n_audio += 1
                    if i != 1:
                        bad.append(f"audio outside the first user turn (message {i})")
        if m["role"] == "user":
            for t in _texts(c):
                for k in marks:
                    if k and k in t:
                        bad.append(f"marker {k!r} in user message {i}")
    if n_audio != 1:
        bad.append(f"{n_audio} audio parts (expected the user's speech only)")
    from hbf.envs.env import parse_action
    for x in row["target_turns"]:
        if "<request>" in x or parse_action(x) is not None:
            bad.append("request tag in a target turn")
    tr = asr.get(rec["audio_path"]) if (asr is not None and rec.get("audio_path")) else None
    if tr and len(tr.strip()) >= 12:
        for i, m in enumerate(ep.messages):   # the system prompt is fixed per bed / device (checked above for a menu)
            if m["role"] == "user" and any(tr.strip() in t for t in _texts(m["content"])):
                bad.append(f"served transcript in message {i}")
    if ep.n_requests or getattr(ep, "refused", 0) or ep.letters:
        bad.append("episode made a request")
    return bad


def cmd_build(cfg: dict, limit: int | None):
    install()
    dry = limit is not None
    base = DATA_DIR / "rl_sft" / f"{cfg['sft_base_set']}.jsonl"   # the real base set; a dry run keeps its 20 items
    bed_names = list(cfg["beds"])
    tasks, envs = EA.build(cfg, limit=limit)
    tmap = {t["task_id"]: t for t in tasks}
    from hbf.envs.request_tools import ASRCache
    asr = ASRCache(cfg.get("asr_tool", "parakeet-sapc-soup"))
    out = []
    counts = collections.Counter()
    tiers = collections.defaultdict(collections.Counter)
    n_rows = 0
    for r in read_jsonl(base):
        n_rows += 1
        t = tmap.get(r["task_id"])
        if t is None or r["bed"] not in bed_names:
            counts["not_in_config"] += 1
            continue
        env = EA.env_of(envs, t)
        assert not env.actions, "sftnr build needs beds with actions \"\""
        tier = _tier(t)
        ep = env.forced(t, "none")
        for x in r["target_turns"]:
            if ep.done:
                break
            env.step(ep, t, x)
        if not ep.done or ep.n_requests or getattr(ep, "refused", 0):
            counts["replay_fail"] += 1
            tiers[tier]["replay_fail"] += 1
            continue
        bad = leak_check(ep, r, t["rec"], asr)
        if bad:
            raise SystemExit(f"LEAK in {r['task_id']}: {bad}")
        ok = bool(env.correct(ep, t))
        for c in (counts, tiers[tier]):
            c["kept"] += 1
            c["reward_pass"] += ok
            c[f"from_state_{r['state']}"] += 1
        out.append(dict(r, state="none", base_state=r["state"], reward_pass=ok))
    p = DATA_DIR / ("dryrun/rl" if dry else "") / "rl_sft" / f"{cfg['name']}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = dict(counts, base_set=str(base), base_rows=n_rows, time=now(), config=cfg["name"],
                   leak_check={"rows_checked": len(out), "violations": 0},
                   per_tier={k: dict(v) for k, v in sorted(tiers.items())})
    json.dump(summary, open(p.with_suffix(".counts.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"{len(out)} no-request SFT trajectories -> {p}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["run"]:
        install()
        mod = importlib.import_module(argv[1])
        return mod.main(argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    return cmd_build(load_config(a.config), a.limit)


if __name__ == "__main__":
    raise SystemExit(main())
