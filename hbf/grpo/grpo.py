"""GRPO with LoRA: rollouts in vLLM serving the current adapter (GPU 0), updates in HF + PEFT (GPU 1).

    python -m hbf.grpo.grpo --config configs/rl/<cfg>.yaml [--limit 20 --steps 3]   # --limit = dry run

Per step:
  1. sample `prompts_per_step` tasks (item x condition; epoch-wise shuffle with the config seed);
  2. G episodes each from vLLM (T=1) with the adapter `policy-<step>`; reward = correct - lam * requests
     (hbf.grpo.reward: exact/alias match, no judge);
  3. Dr.GRPO advantages per group (degenerate groups skipped);
  4. ONE optimizer step over all non-degenerate episodes (gradient accumulation, one episode per forward):
     loss = -sum_ep A_ep * sum_t exp(lp_t - sg(lp_t)) / (n_episodes * len_norm). With one update per batch the
     policy is on-policy (ratio 1), so no old-log-prob pass is needed; no KL term (LoRA keeps it close);
  5. export the adapter (hbf.sft.model.save_adapter), load it into vLLM as `policy-<step+1>`, unload the old one.
Sanity: per step, the mean |vLLM - HF| log-prob per assistant token over episodes whose token counts agree
(checks the LoRA sync and the shared chat template).
Checkpoints: <ckpt_dir>/step_<k>/{peft,vllm,optimizer.pt,state.json}; `latest` symlink; resume picks it up
(jobs can be requeued). Logs: <out_dir>/metrics.jsonl, <out_dir>/episodes/step_<k>.jsonl.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

from hbf.common.io_utils import DATA_DIR, load_config, now
from hbf.envs import data
from hbf.sft import model as M
from hbf.grpo.advantages import compute_group_advantages
from hbf.grpo.rollout import episode_row, run_many

from hbf.common.io_utils import CKPT_DIR

CKPT_ROOT = CKPT_DIR


def ckpt_path(p):
    """A config adapter path: absolute, or relative to HBF_CKPT (e.g. agentic_train_v3c/sft/peft)."""
    return None if not p else str(p if os.path.isabs(p) else CKPT_ROOT / p)


def http_post(url: str, payload: dict):
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.status, r.read().decode()[:300]


class Server:
    """vLLM with runtime LoRA updating on one GPU."""

    def __init__(self, cfg: dict, gpu: str):
        from hbf.common.vllm_server import VLLMServer
        os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
        llm = cfg["llm"]
        args = list(llm["vllm_args"]) + ["--enable-lora", "--max-lora-rank", str(cfg["lora"]["r"]), "--max-loras", "2",
                                         "--max-cpu-loras", "4"]
        self.srv = VLLMServer(llm["hf_id"], args, served_name=llm["served_name"], gpus=gpu).start()
        self.base_url = self.srv.base_url
        self.loaded: list[str] = []

    def load(self, name: str, path: Path):
        st, body = http_post(self.base_url + "/load_lora_adapter", {"lora_name": name, "lora_path": str(path)})
        print(f"[vllm] load {name} <- {path}: {st} {body}", flush=True)
        self.loaded.append(name)
        while len(self.loaded) > 1:
            old = self.loaded.pop(0)
            try:
                http_post(self.base_url + "/unload_lora_adapter", {"lora_name": old})
            except Exception as e:  # noqa: BLE001
                print(f"[vllm] unload {old} failed: {e}", flush=True)

    def stop(self):
        self.srv.stop()


class Sampler:
    """Epoch-wise shuffled stream of tasks; position is part of the checkpoint."""

    def __init__(self, tasks: list, seed: int, pos: int = 0):
        self.tasks, self.seed, self.pos = tasks, seed, pos

    def next(self, n: int) -> list:
        out = []
        while len(out) < n:
            ep, i = divmod(self.pos, len(self.tasks))
            order = list(range(len(self.tasks)))
            random.Random(self.seed * 1000003 + ep).shuffle(order)
            out.append(self.tasks[order[i]])
            self.pos += 1
        return out


def build_tasks(cfg: dict, limit: int | None = None):
    """QA configs -> hbf.envs.data; agentic configs (with `beds`) -> hbf.envs.env_agentic."""
    if cfg.get("beds"):
        from hbf.envs import env_agentic
        return env_agentic.build(cfg, limit=limit)
    return data.build(cfg, limit=limit)


def summarize(eps: list, rows: list) -> dict:
    n = len(eps)
    by = {}
    for e, r in zip(eps, rows):
        k = (r["bed"] + "/" if r.get("bed") else "") + (r["severity"] or r["condition"])
        b = by.setdefault(k, {"n": 0, "acc": 0, "req": 0, "A": 0, "I": 0, "D": 0, "E": 0,
                                                             "C": 0, "K": 0, "unserved": 0, "no_answer": 0})
        b["n"] += 1
        b["acc"] += e.correct
        b["req"] += e.n_requests
        for x in e.letters:
            b[x] += 1
        b["unserved"] += sum(1 for t in e.turns if t.get("served") is False)
        b["no_answer"] += e.answer is None
    out = {k: {kk: (round(v / b["n"], 4) if kk != "n" else v) for kk, v in b.items()} for k, b in by.items()}
    return {"n": n, "acc": sum(e.correct for e in eps) / n, "reward": sum(e.reward for e in eps) / n,
            "requests": sum(e.n_requests for e in eps) / n, "by_tier": out}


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

    tasks, envs = build_tasks(cfg, limit=limit)
    print(f"[grpo] {len(tasks)} tasks over {len(envs)} conditions; out={out_dir} ckpt={ckpt_dir}", flush=True)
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
            print(f"[grpo] resuming from {latest.resolve()} (step {state['step']})", flush=True)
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

        for step in range(state["step"], total):
            t0 = time.time()
            prompts = sampler.next(g["prompts_per_step"])
            jobs = [(t, cfg["seed"] * 7919 + step * 100003 + i * 97 + k, None)
                    for i, t in enumerate(prompts) for k in range(g["group_size"])]
            eps = asyncio.run(run_many(server.base_url, f"policy-{step}", envs, jobs, g["sampling"], g["lam"],
                                       concurrency=g.get("concurrency", 64)))
            t_roll = time.time() - t0
            rows = [episode_row(e, t) for e, (t, _, _) in zip(eps, jobs)]
            # advantages per group
            G = g["group_size"]
            advs, n_degen = [], 0
            for i in range(0, len(eps), G):
                a = compute_group_advantages([e.reward for e in eps[i:i + G]])
                if a is None:
                    n_degen += 1
                    a = [0.0] * G
                advs += a
            # update
            model.train()
            opt.zero_grad(set_to_none=True)
            n_ep, n_tok, mism, mism_n, skipped = len(eps), 0, 0.0, 0, 0
            met_dbg = {}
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
                if vn == lp.numel():
                    mism += abs(sum(v["sum"] for v in e.vllm_logprobs) - lp.detach().sum().item()) / max(1, vn)
                    mism_n += 1
                r["hf_logprob_sum"] = lp.detach().sum().item()
                r["hf_n_tokens"] = lp.numel()
                if dry and "base_logprob_sum" not in met_dbg:
                    with torch.no_grad(), model.disable_adapter():
                        met_dbg["base_logprob_sum"] = M.token_logprobs(model, enc, device=dev).sum().item()
                    met_dbg["adapter_logprob_sum"] = r["hf_logprob_sum"]
            gn = torch.nn.utils.clip_grad_norm_(params, g.get("max_grad_norm", 1.0)).item()
            opt.step()
            model.eval()
            t_upd = time.time() - t0 - t_roll
            # export + sync
            d = ckpt_dir / f"step_{step + 1:04d}"
            vdir = M.save_adapter(model, d, cfg["llm"]["hf_id"])
            st = {"step": step + 1, "sampler_pos": sampler.pos}
            if (step + 1) % g.get("optim_ckpt_every", 5) == 0 or step + 1 == total:
                torch.save(opt.state_dict(), d / "optimizer.pt")
            json.dump(st, open(d / "state.json", "w"))
            if (d / "optimizer.pt").exists():
                M.atomic_link(d, latest)
            server.load(f"policy-{step + 1}", vdir)
            # prune: keep `latest` (the last optimizer checkpoint), the recent steps and every keep_every-th adapter
            for old in sorted(ckpt_dir.glob("step_*")):
                k = int(old.name.split("_")[1])
                if old in (d, latest.resolve()) or k % g.get("keep_every", 25) == 0 or k >= step:
                    continue
                M.rmtree_quiet(old)
            summ = summarize(eps, rows)
            met = {"step": step + 1, "time": now(), "t_rollout_s": round(t_roll, 1), "t_update_s": round(t_upd, 1),
                   "n_degenerate_groups": n_degen, "n_groups": len(eps) // G, "n_update_tokens": n_tok,
                   "grad_norm": gn, "lp_mismatch_per_token": (mism / mism_n) if mism_n else None,
                   "lp_mismatch_n": mism_n, "skipped_long": skipped, **met_dbg, **summ}
            with open(out_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(met) + "\n")
            (out_dir / "episodes").mkdir(exist_ok=True)
            with open(out_dir / "episodes" / f"step_{step + 1:04d}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[grpo] step {step + 1}/{total} acc={summ['acc']:.3f} reward={summ['reward']:.3f} "
                  f"req={summ['requests']:.2f} degen={n_degen}/{len(eps) // G} tok={n_tok} gn={gn:.3f} "
                  f"lp_mis={met['lp_mismatch_per_token']} roll={t_roll:.0f}s upd={t_upd:.0f}s", flush=True)
    finally:
        server.stop()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--init-adapter", help="override the config's init_adapter (PEFT dir), e.g. a dry-run SFT adapter")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.init_adapter:
        cfg["init_adapter"] = args.init_adapter
    train(cfg, args.limit, args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
