"""Counterfactual (fixed-state) labels of the current adapter on the GRPO train tasks (round 5,
the paper).

    python -m hbf.labels.cf_labels plan  --config configs/rl/agentic_grpo_r5_<v>.yaml [--beds-from <cfg>] [--steps N]   # CPU
    python -m hbf.labels.cf_labels run   --config ... --adapter <dir>/vllm [--beds-from <cfg>] [--limit 20] [--part k/n] # GPU
    python -m hbf.labels.cf_labels stats --config ... [--beds-from <cfg>] [--limit 20]                                    # CPU

plan: the task ids the GRPO sampler (hbf.grpo.grpo.Sampler, config seed, epoch-wise shuffle) draws in its first
      `--steps` x prompts_per_step draws -> <labels dir>/plan.json. Only these tasks need labels.
run:  per planned task and fixed state (r5.label_states, default none A I K AI AK IK AIK), one greedy episode of the
      adapter in the GRPO env (hbf.envs.env_agentic, same prompt, prices and tool outputs as training), the state's
      requests forced and every later request refused (hbf.grpo.rollout --lock, as the round-5 B1 baselines), scored with
      the train reward (hbf.grpo.reward_agentic.fdb_correct; no judge on train, as every train-side oracle).
      Rows -> <labels dir>/cf_labels.jsonl (append-only, resumable; `served` = the letters actually served).
      Labels dir = $DATA_DIR/rl_oracle/<r5.labels> ($DATA_DIR/dryrun/rl_oracle/... with --limit).
stats: oracle accuracy / price / needed letters per tier from the labels (hbf.labels.r5_reward.label_stats).
Run train-side commands with the config's AGENT_CACHE (round-4 train set: $DATA_DIR/rl_cache/agent_cache_v3; train v2:
the real cache).
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from hbf.common.io_utils import DATA_DIR, git_commit, load_config, now, read_jsonl

STATES = ["none", "A", "I", "K", "AI", "AK", "IK", "AIK"]


def load_cfg(path: str, beds_from: str | None = None) -> dict:
    cfg = load_config(path)
    if beds_from:  # prototype: the same GRPO config over another train set (beds + split + asr from that config)
        other = load_config(beds_from)
        cfg["beds"] = other["beds"]
        cfg["r5"] = dict(cfg.get("r5") or {}, labels=(cfg.get("r5") or {}).get("labels", "x") + "_" + other["name"])
    return cfg


def labels_dir(cfg: dict, dry: bool) -> Path:
    return DATA_DIR / ("dryrun" if dry else "") / "rl_oracle" / cfg["r5"]["labels"]


def labels_path(cfg: dict, dry: bool) -> Path:
    return labels_dir(cfg, dry) / "cf_labels.jsonl"


def label_files(path: Path) -> list[Path]:
    """The label file and its per-writer siblings cf_labels.<tag>.jsonl (all are read together)."""
    return ([path] if path.exists() else []) + sorted(path.parent.glob("cf_labels.*.jsonl"))


def plan_ids(cfg: dict, tasks: list, steps: int) -> list[str]:
    from hbf.grpo.grpo import Sampler
    s = Sampler(tasks, cfg["seed"], 0)
    seen, out = set(), []
    for t in s.next(steps * cfg["grpo"]["prompts_per_step"]):
        if t["task_id"] not in seen:
            seen.add(t["task_id"])
            out.append(t["task_id"])
    return out


def cmd_plan(cfg, args):
    from hbf.envs import env_agentic as EA
    dry = args.limit is not None
    tasks, _ = EA.build(cfg, limit=args.limit)
    steps = args.steps or cfg["grpo"]["steps"]
    ids = plan_ids(cfg, tasks, steps)
    d = labels_dir(cfg, dry)
    d.mkdir(parents=True, exist_ok=True)
    json.dump({"config": cfg["name"], "steps": steps, "prompts_per_step": cfg["grpo"]["prompts_per_step"],
               "seed": cfg["seed"], "n_tasks_total": len(tasks), "task_ids": ids, "time": now()},
              open(d / "plan.json", "w"), indent=0)
    # the planned records as manifest files (one per condition), so the recognisers (hbf.asr.transcripts --manifests) only
    # transcribe the audio the labels and GRPO will use
    keep = set(ids)
    by: dict = {}
    for t in tasks:
        if t["task_id"] in keep:
            by.setdefault(t["cond_tag"], []).append(t["rec"])
    for ctag, recs in by.items():
        with open(d / f"plan_manifest_{ctag}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[cf] plan: {len(ids)} distinct tasks of {len(tasks)} in {steps} steps -> {d / 'plan.json'} "
          f"(+ plan_manifest_<cond_tag>.jsonl: {', '.join(f'{k} {len(v)}' for k, v in sorted(by.items()))})", flush=True)
    return 0


def cmd_run(cfg, args):
    from hbf.envs import env_agentic as EA
    from hbf.grpo.rollout import run_many
    dry = args.limit is not None
    tasks, envs = EA.build(cfg, limit=args.limit)
    if not dry:
        plan = labels_dir(cfg, False) / "plan.json"
        if not plan.exists():
            raise SystemExit(f"no plan at {plan}: run `cf_labels plan` first")
        keep = set(json.load(open(plan))["task_ids"])
        tasks = [t for t in tasks if t["task_id"] in keep]
    if args.part:
        k, n = map(int, args.part.split("/"))
        tasks = [t for i, t in enumerate(tasks) if i % n == k]
    out = labels_path(cfg, dry)
    out.parent.mkdir(parents=True, exist_ok=True)
    readers = label_files(out)
    if args.file_tag:  # a second writer on another host appends to its own file (NFS appends are not atomic across hosts)
        out = out.with_name(f"cf_labels.{args.file_tag}.jsonl")
    states = args.states or (cfg.get("r5") or {}).get("label_states") or STATES
    done = {(r["task_id"], r["forced"]) for p in readers for r in read_jsonl(p)}
    jobs = [(t, cfg["seed"], s) for s in states for t in tasks if (t["task_id"], s) not in done]
    print(f"[cf] {len(tasks)} tasks x {len(states)} states; {len(jobs)} episodes to run -> {out}", flush=True)
    if not jobs:
        return 0
    import os

    from hbf.common.vllm_server import VLLMServer
    os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    va = list(cfg["llm"]["vllm_args"]) + ["--enable-lora", "--max-lora-rank", str(cfg["lora"]["r"]),
                                          "--lora-modules", f"policy={args.adapter}"]
    gen = {"temperature": 0.0, "top_p": 1.0, "max_tokens": cfg["grpo"]["sampling"]["max_tokens"]}
    commit = git_commit()
    chunk = args.chunk
    import contextlib
    srv_ctx = contextlib.nullcontext(None) if args.base_url else \
        VLLMServer(cfg["llm"]["hf_id"], va, served_name=cfg["llm"]["served_name"])
    with srv_ctx as srv:
        base_url = args.base_url or srv.base_url  # --base-url: an external server that serves the adapter as "policy"
        for i in range(0, len(jobs), chunk):
            part = jobs[i:i + chunk]
            eps = asyncio.run(run_many(base_url, "policy", envs, part, gen, lam=0.0,
                                       concurrency=cfg.get("eval_concurrency", 96), lock=True))
            with open(out, "a") as f:
                for e, (t, _, s) in zip(eps, part):
                    f.write(json.dumps({
                        "task_id": t["task_id"], "item_id": t["rec"]["item_id"], "cond_tag": t["cond_tag"],
                        "severity": t["rec"]["severity"], "audio_path": t["rec"]["audio_path"], "forced": s,
                        "served": e.state, "forced_missing": getattr(e, "forced_missing", ""),
                        "correct": bool(e.correct), "refused": getattr(e, "refused", 0),
                        "n_calls": len(getattr(e, "actual_calls", []) or []),
                        "actual_calls": getattr(e, "actual_calls", None), "answer": e.answer,
                        "corrected_wer": getattr(e, "corrected_wer", None), "error": e.error,
                        "adapter": args.adapter, "git_commit": commit, "timestamp": now()},
                        ensure_ascii=False) + "\n")
            acc = sum(e.correct for e in eps) / max(1, len(eps))
            print(f"[cf] {i + len(part)}/{len(jobs)} episodes written (chunk acc {acc:.3f}, "
                  f"errors {sum(e.error is not None for e in eps)})", flush=True)
    return 0


def tier_of_task(task_id: str) -> str:
    c = task_id.split(":", 1)[1].split("/", 1)[0]
    for t in ("mild", "moderate", "severe"):
        if t in c:
            return t
    return "typical"


def cmd_stats(cfg, args):
    from hbf.labels.r5_reward import label_stats, load_labels
    dry = args.limit is not None
    labs = load_labels(labels_path(cfg, dry))
    prices = cfg["beds"]["fdb"]["prices"]
    st = label_stats(labs, prices, tier_of=tier_of_task)
    p = labels_dir(cfg, dry) / "stats.json"
    json.dump(st, open(p, "w"), indent=1)
    for k in ("typical", "mild", "moderate", "severe", "all"):
        if k in st:
            print(k, json.dumps(st[k]), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "stats"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--beds-from")
    ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--states", nargs="*")
    ap.add_argument("--part", help="k/n: this job's share of the tasks")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--file-tag", help="run: write to cf_labels.<tag>.jsonl next to cf_labels.jsonl (readers merge all)")
    ap.add_argument("--base-url", help="run: an OpenAI-compatible server (e.g. a remote inference service) that serves "
                    "the adapter under the model name 'policy'; no local vLLM is started")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config, args.beds_from)
    if args.cmd == "run" and not args.adapter:
        raise SystemExit("run needs --adapter")
    return {"plan": cmd_plan, "run": cmd_run, "stats": cmd_stats}[args.cmd](cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
