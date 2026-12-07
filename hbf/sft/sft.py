"""SFT warm start (LoRA) on the oracle self-distillation trajectories (hbf.labels.oracle_agentic).

    python -m hbf.sft.sft --config configs/rl/<cfg>.yaml [--limit 20]

Each trajectory is rendered exactly as the RL env shows it (hbf.envs.env: menu system prompt, the state's
`<request>..</request>` turns with their fixed tool outputs, then the target answer); the loss covers every
assistant turn (requests and answer). One GPU. Output: <ckpt>/sft/{peft,vllm} (+ per-epoch copies), the
adapter GRPO starts from (config grpo init_adapter).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from hbf.common.io_utils import DATA_DIR, load_config, now, read_jsonl
from hbf.envs import data
from hbf.sft import model as M
from hbf.grpo.grpo import CKPT_ROOT


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    dry = args.limit is not None
    s = cfg["sft"]
    sft_path = DATA_DIR / ("dryrun/rl" if dry else "") / "rl_sft" / f"{cfg.get('sft_set', cfg['name'])}.jsonl"
    rows = read_jsonl(sft_path)
    from hbf.grpo.grpo import build_tasks
    from hbf.grpo.rollout import env_for
    tasks, envs = build_tasks(cfg, limit=args.limit)
    by_id = {t["task_id"]: t for t in tasks}
    rows = [r for r in rows if r["task_id"] in by_id]
    print(f"[sft] {len(rows)} trajectories from {sft_path}", flush=True)
    out = (DATA_DIR / "dryrun/rl" / f"{cfg['name']}_dry{args.limit}" / "sft") if dry else (CKPT_ROOT / cfg["name"] / "sft")
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "a")

    model, proc = M.load(cfg["llm"]["hf_id"], cfg["lora"], device="cuda:0")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s["lr"], weight_decay=0.0)
    n_steps = (len(rows) * s["epochs"] + s["batch"] - 1) // s["batch"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / max(1, s.get("warmup", 10))) * max(0.0, 1 - k / max(1, n_steps)))
    rng = random.Random(cfg["seed"])
    step, t0, n_long = 0, time.time(), 0
    model.train()
    for epoch in range(s["epochs"]):
        order = rows[:]
        rng.shuffle(order)
        for b in range(0, len(order), s["batch"]):
            batch = order[b:b + s["batch"]]
            opt.zero_grad(set_to_none=True)
            tot_lp, tot_n = 0.0, 0
            encs = []
            for r in batch:
                t = by_id[r["task_id"]]
                env = env_for(envs, t)
                ep = env.forced(t, r["state"])
                if "target_turns" in r:  # agentic: replay the target turns through the env (its own tool responses)
                    for x in r["target_turns"]:
                        if not ep.done:
                            env.step(ep, t, x)
                else:
                    ep.messages.append({"role": "assistant", "content": r["target"]})
                enc = M.encode(proc, ep.messages)
                if enc["input_ids"].shape[1] > cfg.get("max_seq_len", 100000):
                    n_long += 1
                    continue
                encs.append(enc)
            if not encs:
                continue
            n_all = sum(int(e["loss_mask"].sum()) for e in encs)
            for e in encs:
                lp = M.token_logprobs(model, e, device="cuda:0")
                loss = -lp.sum() / n_all
                loss.backward()
                tot_lp += lp.detach().sum().item()
                tot_n += lp.numel()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            step += 1
            rec = {"epoch": epoch, "step": step, "of": n_steps, "nll_per_tok": -tot_lp / max(1, tot_n), "grad_norm": gn,
                   "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0), "time": now()}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 10 == 0 or step <= 3:
                print(f"[sft] {json.dumps(rec)}", flush=True)
        M.save_adapter(model, out / f"epoch_{epoch + 1}", cfg["llm"]["hf_id"])
    M.save_adapter(model, out, cfg["llm"]["hf_id"])
    print(f"[sft] done: {out} (skipped {n_long} over max_seq_len)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
