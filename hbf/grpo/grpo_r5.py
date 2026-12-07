"""Round-5 GRPO with the oracle-gap rewards (hbf.labels.r5_reward).

    python -m hbf.grpo.grpo_r5 --config configs/rl/agentic_grpo_r5_<variant>.yaml [--beds-from <train cfg>] \
        [--limit 20 --steps 2]                                   # --limit = dry run (outputs under $DATA_DIR/dryrun)

Same loop as hbf.grpo.grpo (vLLM rollouts with the current adapter on GPU 0, one Dr.GRPO update per step on GPU 1,
adapter export + reload, resumable checkpoints), with the config section `r5`:
  labels   name of the counterfactual label set ($DATA_DIR/rl_oracle/<labels>/cf_labels.jsonl, hbf.labels.cf_labels)
  variant  r0 | shape | inject (hbf.labels.r5_reward)
  mu       charge per request on a task the adapter solves with no request (voi from the labels; replaces beds.voi)
  beta, gamma   shape: bonus for a cheapest passing state, penalty for a skipped needed letter
  inject_per_group   inject: how many of the G episodes start from the cheapest passing state (default 1)
Every episode row logs reward_base (r0), shaping, injected, and the task's label summary. hbf.grpo.grpo is not changed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

from hbf.common.io_utils import DATA_DIR, now
from hbf.sft import model as M
from hbf.labels import r5_reward as R
from hbf.grpo.advantages import compute_group_advantages
from hbf.labels.cf_labels import labels_path, load_cfg
from hbf.grpo.grpo import CKPT_ROOT, ckpt_path, Sampler, Server, build_tasks, summarize
from hbf.grpo.rollout import episode_row, run_many


def prepare(cfg: dict, limit: int | None):
    """-> tasks, envs, labels, summaries. voi tasks (mu) from the labels."""
    r5 = cfg["r5"]
    tasks, envs = build_tasks(cfg, limit=limit)
    prices = cfg["beds"]["fdb"]["prices"]
    lp = labels_path(cfg, limit is not None)
    labels = R.load_labels(lp)
    summ = {t["task_id"]: R.summarize_task(labels.get(t["task_id"]), prices) for t in tasks}
    voi = R.voi_tasks(labels)
    for env in envs.values():
        env.voi_tasks = voi
        env.voi_mu = float(r5.get("mu", 0.0))
    n_lab = sum(1 for t in tasks if t["task_id"] in labels)
    print(f"[grpo_r5] variant {r5['variant']}: labels {lp} cover {n_lab}/{len(tasks)} tasks; voi {len(voi)}; "
          f"mu {r5.get('mu', 0.0)}", flush=True)
    if not n_lab:
        print("[grpo_r5] WARNING: no labels; shape/inject act as r0 and mu charges nothing", flush=True)
    return tasks, envs, labels, summ


def make_jobs(cfg: dict, prompts: list, step: int, summ: dict) -> list:
    g, r5 = cfg["grpo"], cfg["r5"]
    G = g["group_size"]
    n_inj = int(r5.get("inject_per_group", 1)) if r5["variant"] == "inject" else 0
    jobs = []
    for i, t in enumerate(prompts):
        inj = R.inject_state(summ.get(t["task_id"], {})) if n_inj else None
        for k in range(G):
            ps = inj if (inj and k >= G - n_inj) else None
            jobs.append((t, cfg["seed"] * 7919 + step * 100003 + i * 97 + k, ps))
    return jobs


def shaped_rewards(cfg: dict, eps: list, jobs: list, summ: dict) -> list[dict]:
    r5 = cfg["r5"]
    out = []
    for e, (t, _, ps) in zip(eps, jobs):
        s = summ.get(t["task_id"], {})
        sh = 0.0
        if r5["variant"] == "shape" and not e.error:
            sh = R.shaping(e.state, s, float(r5.get("beta", 0.1)), float(r5.get("gamma", 0.2)))
        out.append({"reward_base": e.reward, "shaping": sh, "injected": ps,
                    "label": {k: s.get(k) for k in ("passing", "cheapest", "needed", "voi")}})
        e.reward = e.reward + sh
    return out


def train(cfg: dict, limit: int | None, steps: int | None):
    import torch
    dry = limit is not None
    name = cfg["name"] + (f"_dry{limit}" if dry else "")
    out_dir = (DATA_DIR / "dryrun/rl" / name) if dry else (DATA_DIR / "results_raw" / f"rl-{cfg['name']}")
    ckpt_dir = (DATA_DIR / "dryrun/rl" / name / "ckpt") if dry else (CKPT_ROOT / cfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out_dir / "config.json", "w"), indent=1)
    g = cfg["grpo"]
    total = steps or g["steps"]
    tasks, envs, labels, summ = prepare(cfg, limit)
    print(f"[grpo_r5] {len(tasks)} tasks over {len(envs)} conditions; out={out_dir} ckpt={ckpt_dir}", flush=True)
    assert tasks, "no tasks"
    vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",") if x]
    assert len(vis) >= 2, f"need 2 GPUs (server + trainer), got CUDA_VISIBLE_DEVICES={vis}"
    server = Server(cfg, gpu=vis[0])
    dev = "cuda:1"
    try:
        latest = ckpt_dir / "latest"
        state = {"step": 0, "sampler_pos": 0}
        resume = latest.exists()
        if resume:
            state = json.load(open(latest / "state.json"))
            init = str(latest / "peft")
            print(f"[grpo_r5] resuming from {latest.resolve()} (step {state['step']})", flush=True)
        else:
            init = ckpt_path(cfg.get("init_adapter"))
        model, proc = M.load(cfg["llm"]["hf_id"], cfg["lora"], adapter=init, device=dev)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=g["lr"], betas=(0.9, 0.99), weight_decay=0.0)
        if resume and (latest / "optimizer.pt").exists():
            opt.load_state_dict(torch.load(latest / "optimizer.pt", map_location=dev))
        if not resume:
            d = ckpt_dir / "step_0000"
            M.save_adapter(model, d, cfg["llm"]["hf_id"])
            json.dump(state, open(d / "state.json", "w"))
            M.atomic_link(d, latest)
        server.load(f"policy-{state['step']}", (latest.resolve() / "vllm"))
        sampler = Sampler(tasks, cfg["seed"], state["sampler_pos"])
        G = g["group_size"]
        for step in range(state["step"], total):
            t0 = time.time()
            prompts = sampler.next(g["prompts_per_step"])
            jobs = make_jobs(cfg, prompts, step, summ)
            eps = asyncio.run(run_many(server.base_url, f"policy-{step}", envs, jobs, g["sampling"], g["lam"],
                                       concurrency=g.get("concurrency", 64)))
            t_roll = time.time() - t0
            extra = shaped_rewards(cfg, eps, jobs, summ)
            rows = [dict(episode_row(e, t), **x) for e, (t, _, _), x in zip(eps, jobs, extra)]
            advs, n_degen = [], 0
            for i in range(0, len(eps), G):
                a = compute_group_advantages([e.reward for e in eps[i:i + G]])
                if a is None:
                    n_degen += 1
                    a = [0.0] * G
                advs += a
            model.train()
            opt.zero_grad(set_to_none=True)
            n_ep, n_tok, mism, mism_n, skipped = len(eps), 0, 0.0, 0, 0
            denom = n_ep * g["len_norm"]
            for e, a, r in zip(eps, advs, rows):
                r["advantage"] = a
                if a == 0.0 or e.error:
                    continue
                enc = M.encode(proc, e.messages)
                if enc["input_ids"].shape[1] > g.get("max_seq_len", cfg.get("max_seq_len", 6000)):
                    skipped += 1
                    continue
                lp = M.token_logprobs(model, enc, device=dev)
                loss = -(a * torch.exp(lp - lp.detach())).sum() / denom
                loss.backward()
                n_tok += lp.numel()
                vn = sum(v["n"] for v in e.vllm_logprobs)
                if vn == lp.numel():  # injected episodes: forced request tokens are not in vLLM's count -> skipped
                    mism += abs(sum(v["sum"] for v in e.vllm_logprobs) - lp.detach().sum().item()) / max(1, vn)
                    mism_n += 1
                r["hf_logprob_sum"] = lp.detach().sum().item()
                r["hf_n_tokens"] = lp.numel()
            gn = torch.nn.utils.clip_grad_norm_(params, g.get("max_grad_norm", 1.0)).item()
            opt.step()
            model.eval()
            t_upd = time.time() - t0 - t_roll
            d = ckpt_dir / f"step_{step + 1:04d}"
            vdir = M.save_adapter(model, d, cfg["llm"]["hf_id"])
            st = {"step": step + 1, "sampler_pos": sampler.pos}
            if (step + 1) % g.get("optim_ckpt_every", 5) == 0 or step + 1 == total:
                torch.save(opt.state_dict(), d / "optimizer.pt")
            json.dump(st, open(d / "state.json", "w"))
            if (d / "optimizer.pt").exists():
                M.atomic_link(d, latest)
            server.load(f"policy-{step + 1}", vdir)
            for old in sorted(ckpt_dir.glob("step_*")):
                k = int(old.name.split("_")[1])
                if old in (d, latest.resolve()) or k % g.get("keep_every", 25) == 0 or k >= step:
                    continue
                M.rmtree_quiet(old)
            onp = [(e, x) for e, x in zip(eps, extra) if not x["injected"]]
            summ_on = summarize([e for e, _ in onp], [r for r, x in zip(rows, extra) if not x["injected"]])
            inj = [(e, x) for e, x in zip(eps, extra) if x["injected"]]
            met = {"step": step + 1, "time": now(), "t_rollout_s": round(t_roll, 1), "t_update_s": round(t_upd, 1),
                   "n_degenerate_groups": n_degen, "n_groups": len(eps) // G, "n_update_tokens": n_tok,
                   "grad_norm": gn, "lp_mismatch_per_token": (mism / mism_n) if mism_n else None,
                   "lp_mismatch_n": mism_n, "skipped_long": skipped,
                   "shaping_mean": sum(x["shaping"] for x in extra) / len(extra),
                   "reward_base_mean": sum(x["reward_base"] for x in extra) / len(extra),
                   "n_injected": len(inj),
                   "injected_acc": (sum(e.correct for e, _ in inj) / len(inj)) if inj else None,
                   "in_cheapest_share": sum(1 for e, x in onp if e.state in (x["label"]["cheapest"] or []))
                   / max(1, len(onp)),
                   "needed_skipped_share": sum(1 for e, x in onp if x["label"]["needed"]
                                               and not set(x["label"]["needed"]) <= R.letters(e.state))
                   / max(1, sum(1 for _, x in onp if x["label"]["needed"])),
                   **summ_on}
            with open(out_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(met) + "\n")
            (out_dir / "episodes").mkdir(exist_ok=True)
            with open(out_dir / "episodes" / f"step_{step + 1:04d}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[grpo_r5] step {step + 1}/{total} acc(on-policy)={summ_on['acc']:.3f} "
                  f"reward={summ_on['reward']:.3f} req={summ_on['requests']:.2f} degen={n_degen}/{len(eps) // G} "
                  f"shaping={met['shaping_mean']:+.3f} inj={len(inj)} cheapest={met['in_cheapest_share']:.2f} "
                  f"needed_skipped={met['needed_skipped_share']:.2f} tok={n_tok} gn={gn:.3f} "
                  f"lp_mis={met['lp_mismatch_per_token']} roll={t_roll:.0f}s upd={t_upd:.0f}s", flush=True)
    finally:
        server.stop()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--beds-from", help="prototype: train on the beds of another config (labels name gets its suffix)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--init-adapter")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config, args.beds_from)
    if args.beds_from:
        cfg["name"] = cfg["name"] + "_proto"
    if args.init_adapter:
        cfg["init_adapter"] = args.init_adapter
    assert cfg["r5"]["variant"] in ("r0", "shape", "inject"), cfg["r5"]["variant"]
    train(cfg, args.limit, args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
