"""Runner for the literature baselines (hbf/evaluate/lit_baselines.py).

The shared runners are used unchanged; this module only patches, in-process:
  - env_agentic.build: a bed's `speech_asr` is also set on Ego4DEnv (FDBEnv / VoiceCmdEnv take it from the config;
    Ego4DEnv shares FDBEnv.user_speech, which reads the attribute) -> the transcript stands for the audio on Ego4D too;
  - eval_voicecmd.run_many: the config's `eval_extra_body` (thinking off for Qwen3.8) is passed to the server, as
    eval_agentic already does;
  - a bed's `a_tool_asr` (addition B): the A tool returns that transcript instead of the SAPC 1-best;
  - dry runs (--limit): the lit-* transcript caches are read from the dry-run cache ($DATA_DIR/dryrun/agent_cache).

    python -m hbf.evaluate.eval_lit agentic  run --config configs/rl/lit_sapc_fdb_v1.yaml --tag lit-sapc-fdb --beds fdb \
        --prefix-state none I AI --lock-requests [--limit 20] [--base-url URL]
    python -m hbf.evaluate.eval_lit voicecmd run --config configs/rl/lit_sapc_vsyn_v1.yaml --tag lit-sapc-vsyn \
        --prefix-state none I --lock-requests [--limit 20]
    python -m hbf.evaluate.eval_lit batch --stages sapc h2t je [--limit 5] [--beds fdb ego4d vsyn vsap] [--corr-beds ..]
        one Qwen3.8 server for all beds of a stage; stage je first writes the Judge-Editor corrections
    python -m hbf.evaluate.eval_lit h2t [--limit 5] [--beds ..]     # the released SAP-Hypo5 corrector (Llama-3.1-8B + LoRA) on all n-bests
"""
from __future__ import annotations

import os
import sys

from hbf.common.io_utils import DATA_DIR, load_config, read_jsonl

STATES = {"fdb": ["none", "I", "AI"], "ego4d": ["none", "I"], "vsyn": ["none", "I"], "vsap": ["none", "I"]}
BED_OF = {"fdb": "fdb", "ego4d": "ego4d", "vsyn": "voicecmd", "vsap": "voicecmd"}
SET_OF = {"fdb": "fdb_test", "ego4d": "ego4d_test", "vsyn": "vcmd_syn_test", "vsap": "sapcmd_test"}


def correct(corrector: str, base_url: str, model: str, beds: list[str], limit: int | None, conc: int) -> int:
    """lit_baselines correct in a subprocess (a dry run writes the dry-run cache: AGENT_CACHE must be set at import,
    while the evaluation itself must run without it). Full runs also correct the dev sets (corrector choice)."""
    import subprocess

    from hbf.evaluate import lit_baselines as L
    sets = [SET_OF[b] for b in beds] + ([] if limit else list(L.DEV_SETS))
    cmd = [sys.executable, "-m", "hbf.evaluate.lit_baselines", "correct", "--corrector", corrector, "--base-url", base_url,
           "--model", model, "--concurrency", str(conc), "--sets", *sets] + (["--limit", str(limit)] if limit else [])
    env = dict(os.environ)
    env.pop("AGENT_CACHE", None)
    if limit:
        env["AGENT_CACHE"] = str(DATA_DIR / "dryrun" / "agent_cache")
    print(f"[eval_lit] {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, env=env).returncode
H2T_BASE = "unsloth/Meta-Llama-3.1-8B"          # ungated copy of meta-llama/Llama-3.1-8B (no HF token needed)
H2T_ADAPTER = "xiuwenz2/Llama-3.1-8B-ft-SAP-Hypo5"


def _patch_build(dry: bool):
    from hbf.envs import env_agentic as EA
    orig = EA.build
    if getattr(orig, "_lit", False):
        return

    def build(cfg, limit=None, beds=None):
        tasks, envs = orig(cfg, limit=limit, beds=beds)
        for (bed, _ctag), env in envs.items():
            bcfg = cfg["beds"].get(bed) or {}
            sa = bcfg.get("speech_asr")
            if sa:
                env.speech_asr = sa
                if dry and sa.startswith("lit-"):
                    _load_dry_cache(sa)
            at = bcfg.get("a_tool_asr")   # addition B: the A tool returns this transcript (e.g. the corrected one)
            if at:
                if dry and at.startswith("lit-"):
                    _load_dry_cache(at)
                if hasattr(env, "store") and env.store is not None:
                    env.store.asr = EA.asr_cache(at)
                if hasattr(env, "asr"):
                    env.asr = EA.asr_cache(at)
        return tasks, envs
    build._lit = True
    EA.build = build


def _load_dry_cache(name: str):
    from hbf.envs import env_agentic as EA
    c = EA.asr_cache(name)
    root = DATA_DIR / "dryrun" / "agent_cache" / "asr"
    n0 = len(c.text)
    for p in [root / f"{name}.jsonl"] + sorted(root.glob(f"{name}.part*.jsonl")):
        if p.exists():
            for r in read_jsonl(p):
                c.text.setdefault(r["audio_key"], r["text"])
    print(f"[eval_lit] dry run: {name} + {len(c.text) - n0} dry-cache transcripts", flush=True)


def run_agentic(argv: list[str]):
    dry = "--limit" in argv
    _patch_build(dry)
    from hbf.evaluate import eval_agentic as E
    return E.main(argv)


def run_firstturn(argv: list[str]):
    """Our base model (addition A): hbf.evaluate.eval_firstturn (first-turn harness, its own server) with the patches."""
    dry = "--limit" in argv
    _patch_build(dry)
    from hbf.evaluate import eval_firstturn as F
    return F.main(argv)


def run_voicecmd(argv: list[str]):
    dry = "--limit" in argv
    from hbf.evaluate import eval_voicecmd as EV  # installs the VoiceCmd bed
    _patch_build(dry)
    cfg = load_config(argv[argv.index("--config") + 1])
    extra = cfg.get("eval_extra_body")
    if extra and not getattr(EV.run_many, "_lit", False):
        orig = EV.run_many

        def run_many(base_url, model, envs, items, gen, **kw):
            return orig(base_url, model, envs, items, {**gen, "extra_body": extra}, **kw)
        run_many._lit = True
        EV.run_many = run_many
    return EV.main(argv)


def stage_runs(stage: str, beds: list[str], limit: int | None, llm: str = "") -> list[tuple[str, list[str]]]:
    """(runner, argv) for every bed of a stage: fixed none / I (FDB also AI), the literature 'no request' and
    'picture always' rows. llm='' -> the Qwen3.8 configs; llm='7b' -> configs lit_<stage>7b_* (our base model)."""
    out = []
    for b in beds:
        cfg = f"configs/rl/lit_{stage}{llm}_{b}_v1.yaml"
        tag = f"lit-{stage}{llm}-{b}"
        if llm:   # base Qwen2.5-Omni-7B: first-turn harness (it copies request tags after forced request turns, round 5b)
            if BED_OF[b] == "voicecmd":
                argv = ["run", "--config", cfg, "--tag", tag, "--prefix-state", *STATES[b], "--lock-requests",
                        "--firstturn"]
                runner = "voicecmd"
            else:
                argv = ["run", "--config", cfg, "--tag", tag, "--harness", "firstturn", "--prefix-state", *STATES[b],
                        "--beds", BED_OF[b]]
                runner = "firstturn"
        else:
            argv = ["run", "--config", cfg, "--tag", tag, "--prefix-state", *STATES[b], "--lock-requests"]
            if BED_OF[b] != "voicecmd":
                argv += ["--beds", BED_OF[b]]
            runner = "voicecmd" if BED_OF[b] == "voicecmd" else "agentic"
        if limit:
            argv += ["--limit", str(limit)]
        out.append((runner, argv))
    return out


def batch(args):
    """One vLLM server (the configs' LLM) for every (stage, bed); stage je first writes the Judge-Editor corrections.
    Stages h2t / je run on --corr-beds (default --beds): their transcripts exist only where the n-best was decoded."""
    from hbf.common.vllm_server import VLLMServer
    runs = []
    for st in args.stages:
        runs += stage_runs(st, (args.corr_beds or args.beds) if st in ("h2t", "je") else args.beds, args.limit, args.llm)
    if args.llm:   # each run starts its own server (eval_firstturn has no --base-url); corrections must exist already
        rc = 0
        for runner, argv in runs:
            print(f"[eval_lit] {runner} {' '.join(argv)}", flush=True)
            try:
                r = {"voicecmd": run_voicecmd, "firstturn": run_firstturn}[runner](argv)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                print(f"[eval_lit] FAILED {argv}: {e}", flush=True)
                r = 1
            rc = rc or (r or 0)
        return rc
    cfg = load_config(runs[0][1][2])
    server = VLLMServer(cfg["llm"]["hf_id"], list(cfg["llm"]["vllm_args"]), served_name=cfg["llm"]["served_name"]).start()
    rc = 0
    try:
        if "je" in args.stages and not args.llm and not args.skip_correct:
            rc = correct("je-qwen", server.base_url, cfg["llm"]["served_name"], args.corr_beds or args.beds,
                         args.limit, 32)
            if rc:
                raise SystemExit(f"Judge-Editor correction failed ({rc})")
        for runner, argv in runs:
            print(f"[eval_lit] {runner} {' '.join(argv)}", flush=True)
            try:
                r = (run_voicecmd if runner == "voicecmd" else run_agentic)(argv + ["--base-url", server.base_url])
            except Exception as e:  # noqa: BLE001 - keep the other beds going; the job log keeps the trace
                import traceback
                traceback.print_exc()
                print(f"[eval_lit] FAILED {argv}: {e}", flush=True)
                r = 1
            rc = rc or (r or 0)
        if args.also_correct and "je" not in args.stages and not args.llm:   # after the runs (needs the full n-best)
            rc = correct("je-qwen", server.base_url, cfg["llm"]["served_name"], args.corr_beds or list(STATES),
                         args.limit, 32) or rc
    finally:
        server.stop()
    return rc


def l2(args):
    """One Qwen3.8 allocation for the main L2 rows: Judge-Editor corrections (all tests + devs; skips existing) ->
    pre-registered corrector choice (lit_baselines select, dev WER) -> dry run of the winner's cascade (FDB + SAP-Cmd,
    5 x 4 tiers) -> gate (GO file $DATA_DIR/lit_baselines/GO_l2, <= 40 min) -> the winner's full cascade on all beds."""
    import subprocess
    import time

    from hbf.common.vllm_server import VLLMServer
    cfg = load_config("configs/rl/lit_je_fdb_v1.yaml")
    server = VLLMServer(cfg["llm"]["hf_id"], list(cfg["llm"]["vllm_args"]), served_name=cfg["llm"]["served_name"]).start()
    rc = 0
    try:
        if correct("je-qwen", server.base_url, cfg["llm"]["served_name"], list(STATES), None, 32):
            raise SystemExit("Judge-Editor correction failed")
        env = dict(os.environ)
        env.pop("AGENT_CACHE", None)
        out = subprocess.run([sys.executable, "-m", "hbf.evaluate.lit_baselines", "select"], env=env, capture_output=True,
                             text=True)
        print(out.stdout, out.stderr[-2000:], flush=True)
        stage = out.stdout.strip().splitlines()[-1]
        assert stage in ("h2t", "je"), stage
        stages = [stage] + (["h2t" if stage == "je" else "je"] if args.both else [])
        go = DATA_DIR / "lit_baselines" / "GO_l2"
        for st in stages:
            for runner, argv in stage_runs(st, ["fdb", "vsap"], 5, ""):
                rc = _run(runner, argv, server.base_url) or rc
        print(f"[gate] dry done {time.ctime()}; waiting for {go}", flush=True)
        for _ in range(80):
            if go.exists():
                break
            time.sleep(30)
        if not go.exists():
            print("[gate] no GO file: stopping after the dry run", flush=True)
            return rc
        for st in stages:
            for runner, argv in stage_runs(st, list(STATES), None, ""):
                rc = _run(runner, argv, server.base_url) or rc
    finally:
        server.stop()
    return rc


def _run(runner, argv, base_url):
    print(f"[eval_lit] {runner} {' '.join(argv)}", flush=True)
    try:
        return (run_voicecmd if runner == "voicecmd" else run_agentic)(argv + ["--base-url", base_url]) or 0
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[eval_lit] FAILED {argv}: {e}", flush=True)
        return 1


def h2t(args):
    """The authors' released corrector served by vLLM: base Llama-3.1-8B (bf16; the authors loaded it in int8) +
    their LoRA, plain completion with their H2T prompt (no chat template: a base model), greedy."""
    from pathlib import Path

    from huggingface_hub import hf_hub_download

    from hbf.common.vllm_server import VLLMServer
    ad = str(Path(hf_hub_download(H2T_ADAPTER, "adapter_config.json")).parent)   # offline: the cached snapshot
    va = ["--max-model-len", "4096", "--gpu-memory-utilization", "0.85", "--enable-lora", "--max-lora-rank", "16",
          "--lora-modules", f"h2t={ad}", "--max-num-seqs", "64", "--seed", "0"]
    base = str(Path(hf_hub_download(H2T_BASE, "config.json")).parent)
    server = VLLMServer(base, va, served_name="llama-3.1-8b").start()
    try:
        return correct("h2t-llama", server.base_url, "h2t", args.beds, args.limit, 64)
    finally:
        server.stop()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "agentic":
        return run_agentic(rest)
    if cmd == "voicecmd":
        return run_voicecmd(rest)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["sapc"], choices=["sapc", "h2t", "je"])
    ap.add_argument("--corr-beds", nargs="+", default=None)
    ap.add_argument("--skip-correct", action="store_true")
    ap.add_argument("--both", action="store_true", help="l2: also the other corrector's cascade after the winner's")
    ap.add_argument("--also-correct", action="store_true", help="write the Judge-Editor corrections even without stage je")
    ap.add_argument("--beds", nargs="+", default=list(STATES))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--llm", default="", help="'' = Qwen3.8-27B configs; '7b' = our base model configs")
    a = ap.parse_args(rest)
    if cmd == "batch":
        return batch(a)
    if cmd == "h2t":
        return h2t(a)
    if cmd == "l2":
        return l2(a)
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
