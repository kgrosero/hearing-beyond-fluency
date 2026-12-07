"""Round-5 reward (oracle gap) on Ego4D: GRPO of the Ego4D specialist from its SFT adapter. The round-5 code of r5-reward (hbf.labels.cf_labels, hbf.grpo.grpo_r5, hbf.labels.r5_reward) is used
UNCHANGED; this module only
  * restricts the Ego4D tasks by the dev hold-out (config key `ego4d_split: {file, role}`; role train = drop every item
    of the held-out videos, role dev = keep only the dev items), by wrapping hbf.envs.env_agentic.build at runtime, so the
    label plan (cf_labels plan -> grpo.Sampler) and the GRPO sampler see the same task list;
  * reads the prices of the bed actually configured (r5-reward's grpo_r5.prepare / cf_labels.cmd_stats read
    cfg["beds"]["fdb"]["prices"]; replaced at runtime by copies that read the ego4d bed; r5-reward agreed 2026-11-28).

    python -m hbf.grpo.r5_ego4d split                                      # -> configs/rl/ego4d_dev_r5.json (CPU, once)
    python -m hbf.grpo.r5_ego4d labels plan|run|stats --config configs/rl/agentic_grpo_r5_ego4.yaml [cf_labels args]
    python -m hbf.grpo.r5_ego4d grpo --config configs/rl/agentic_grpo_r5_ego4.yaml [--limit 20 --steps 2]
    python -m hbf.grpo.r5_ego4d dev --config configs/rl/agentic_dev_r5_ego4.yaml --adapter <dir>/vllm --tag <tag>
           [--prefix-state none A ... --lock-requests] [--limit 20]     # greedy dev episodes (AGENT_CACHE = round-2 cache)
    python -m hbf.grpo.r5_ego4d select --tags <tag> ... --ref <tag> [--out <md>]   # dev table + pre-registered selection

Run labels / grpo / dev with AGENT_CACHE=$DATA_DIR/rl_cache/agent_cache (the round-2 train cache that holds the Ego4D
train ASR). Dev episodes are judged with `python -m hbf.evaluate.eval_agentic judge --tags ...`
(the Ego4D slot judge, unchanged).

Dev split (written before any dev number): whole Ego4D TRAIN videos (never a test video; train and test share no video),
seeded shuffle, a video is taken while the dev items it adds keep every stratum within the test-v4 stratum mix
(A 96 / F 42 / E 39 / C 20 of 197, scaled to 150; train strata B / D are not in the test, so they never count as dev
items, but every item of a held-out video, any stratum, leaves GRPO training). Dev items = held-out A/C/E/F items
rendered in all four tiers (train renders, train speakers). Caveat: the SFT ego4 init was trained on all train items,
including the dev items (no dev existed when it was trained).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

from hbf.common.io_utils import REPO, load_config, now, read_jsonl

SPLIT_FILE = REPO / "configs/rl/ego4d_dev_r5.json"
TRAIN_SOURCE = "manifests/source/ego4d_cmd_train_v2.jsonl"
TEST_SOURCE = "manifests/source/ego4d_cmd_test_v3.jsonl"
TIER_MANIFESTS = ["manifests/conditions/ego4d_cmd_train_vc_typical_catts-exp025_v2.jsonl",
                  "manifests/conditions/ego4d_cmd_train_vc_atypical_mild_catts-exp025_v2.jsonl",
                  "manifests/conditions/ego4d_cmd_train_vc_atypical_moderate_catts-exp025_v2.jsonl",
                  "manifests/conditions/ego4d_cmd_train_vc_atypical_severe_catts-exp025_v2.jsonl"]
DEV_STRATA = ("A", "F", "E", "C")
ATYP = ("mild", "moderate", "severe")
SELECT_BAND = 1.0
SPLIT_SEED = 20261128


# ----------------------------------------------------------------------------- dev split
def cmd_split(args):
    tr = read_jsonl(REPO / TRAIN_SOURCE)
    te = read_jsonl(REPO / TEST_SOURCE)
    test_videos = {r["meta"]["video_uid"] for r in te}
    in_all = None
    for m in TIER_MANIFESTS:
        ids = {r["item_id"] for r in read_jsonl(REPO / m)}
        in_all = ids if in_all is None else in_all & ids
    test_mix = collections.Counter(r["meta"]["condition"] for r in te)
    quota = {s: round(args.n * test_mix[s] / len(te)) for s in DEV_STRATA}
    by_video = collections.defaultdict(list)
    for r in tr:
        by_video[r["meta"]["video_uid"]].append(r)
    videos = sorted(v for v in by_video if v not in test_videos)
    random.Random(SPLIT_SEED).shuffle(videos)
    have = collections.Counter()
    held, dev_items = [], []
    for v in videos:
        add = collections.Counter(r["meta"]["condition"] for r in by_video[v]
                                  if r["meta"]["condition"] in DEV_STRATA and r["item_id"] in in_all)
        if not add or any(have[s] + add[s] > quota[s] for s in add):
            continue
        held.append(v)
        have += add
        dev_items += [r["item_id"] for r in by_video[v]
                      if r["meta"]["condition"] in DEV_STRATA and r["item_id"] in in_all]
        if all(have[s] >= quota[s] for s in DEV_STRATA):
            break
    excluded = sorted(r["item_id"] for v in held for r in by_video[v])
    out = {"time": now(), "seed": SPLIT_SEED, "rule": "hbf.grpo.r5_ego4d split (module docstring)",
           "train_source": TRAIN_SOURCE, "test_source": TEST_SOURCE, "quota": quota, "dev_strata": dict(have),
           "n_dev_items": len(dev_items), "n_videos": len(held), "n_excluded_items": len(excluded),
           "video_uids": held, "dev_item_ids": sorted(dev_items), "excluded_item_ids": excluded}
    assert not set(held) & test_videos
    json.dump(out, open(SPLIT_FILE, "w"), indent=1)
    print(f"[r5ego] dev split: {len(dev_items)} dev items ({dict(have)}; quota {quota}) from {len(held)} train videos; "
          f"{len(excluded)} items leave GRPO training -> {SPLIT_FILE}", flush=True)
    return 0


# ----------------------------------------------------------------------------- runtime patches
def _filter(cfg: dict, tasks: list) -> list:
    sp = cfg.get("ego4d_split")
    if not sp:
        return tasks
    d = json.load(open(REPO / sp["file"]))
    if sp["role"] == "train":
        drop = set(d["excluded_item_ids"])
        keep = [t for t in tasks if not (t["bed"] == "ego4d" and t["rec"]["item_id"] in drop)]
    elif sp["role"] == "dev":
        inc = set(d["dev_item_ids"])
        keep = [t for t in tasks if t["bed"] == "ego4d" and t["rec"]["item_id"] in inc]
    else:
        raise ValueError(sp)
    print(f"[r5ego] ego4d_split role {sp['role']}: {len(keep)} of {len(tasks)} tasks kept", flush=True)
    return keep


def install():
    """Wrap env_agentic.build (task filter) and replace the two FDB-price lookups of r5-reward's modules."""
    from hbf.labels import cf_labels as CF
    from hbf.envs import env_agentic as EA
    from hbf.grpo import grpo_r5 as GR
    from hbf.labels import r5_reward as R
    if getattr(EA.build, "_r5ego", False):
        return
    orig = EA.build

    def build(cfg, limit=None, beds=None):
        tasks, envs = orig(cfg, limit=limit, beds=beds)
        return _filter(cfg, tasks), envs
    build._r5ego = True
    EA.build = build

    def bed_prices(cfg):
        (b,) = cfg["beds"].values()
        return b["prices"]

    def prepare(cfg, limit):  # = grpo_r5.prepare with the configured bed's prices
        r5 = cfg["r5"]
        tasks, envs = GR.build_tasks(cfg, limit=limit)
        prices = bed_prices(cfg)
        lp = CF.labels_path(cfg, limit is not None)
        labels = R.load_labels(lp)
        summ = {t["task_id"]: R.summarize_task(labels.get(t["task_id"]), prices) for t in tasks}
        voi = R.voi_tasks(labels)
        for env in envs.values():
            env.voi_tasks = voi
            env.voi_mu = float(r5.get("mu", 0.0))
        n_lab = sum(1 for t in tasks if t["task_id"] in labels)
        print(f"[grpo_r5] variant {r5['variant']}: labels {lp} cover {n_lab}/{len(tasks)} tasks; voi {len(voi)}; "
              f"mu {r5.get('mu', 0.0)}; prices {prices}", flush=True)
        if not n_lab:
            print("[grpo_r5] WARNING: no labels; shape/inject act as r0 and mu charges nothing", flush=True)
        return tasks, envs, labels, summ
    GR.prepare = prepare

    def cmd_stats(cfg, args):  # = cf_labels.cmd_stats with the configured bed's prices
        dry = args.limit is not None
        labs = R.load_labels(CF.labels_path(cfg, dry))
        st = R.label_stats(labs, bed_prices(cfg), tier_of=CF.tier_of_task)
        p = CF.labels_dir(cfg, dry) / "stats.json"
        json.dump(st, open(p, "w"), indent=1)
        for k in ("typical", "mild", "moderate", "severe", "all"):
            if k in st:
                print(k, json.dumps(st[k]), flush=True)
        return 0
    CF.cmd_stats = cmd_stats

    # remote serving (optional): with
    # R5EGO_BASE_URL set, every VLLMServer started by cf_labels run / dev is replaced by that OpenAI-compatible
    # endpoint (it must serve the adapter under the LoRA name "policy", as the local server would).
    url = os.environ.get("R5EGO_BASE_URL")
    if url:
        from hbf.common import vllm_server as VS

        class Remote:
            def __init__(self, *a, **k):
                self.base_url = url

            def start(self):
                return self

            def stop(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        VS.VLLMServer = Remote
        print(f"[r5ego] remote server {url} (no local vLLM)", flush=True)


# ----------------------------------------------------------------------------- dev episodes
def cmd_dev(args):
    """eval_agentic run on the dev items (train manifests, the round-2 train ASR cache): same greedy episodes, rows and
    tags as the test evaluation, so `eval_agentic judge` scores them."""
    import asyncio

    from hbf.common.io_utils import config_hash, git_commit
    from hbf.envs import env_agentic as EA
    from hbf.evaluate import eval_agentic as EV
    from hbf.grpo.rollout import run_many
    install()
    if not os.environ.get("AGENT_CACHE"):
        raise SystemExit("dev episodes read the round-2 train ASR cache: set AGENT_CACHE=$DATA_DIR/rl_cache/agent_cache")
    cfg = load_config(args.config)
    assert (cfg.get("ego4d_split") or {}).get("role") == "dev", "dev config needs ego4d_split role dev"
    dry = args.limit is not None
    all_tasks, envs = EA.build(cfg, limit=args.limit)
    plans = [(f"{args.tag}-fx{EV.T_canon(s)}", EV.T_canon(s)) for s in args.prefix_state] if args.prefix_state \
        else [(args.tag, None)]
    todo = []
    for tag, ps in plans:
        rroot = EV.rows_root(tag, dry)
        rroot.mkdir(parents=True, exist_ok=True)
        done = set()
        for f in rroot.glob("*.jsonl"):
            done |= {(r.get("bed"), r["cond_tag"], r["item_id"]) for r in read_jsonl(f)}
        tasks = [t for t in all_tasks if (t["bed"], t["cond_tag"], t["rec"]["item_id"]) not in done]
        print(f"[r5ego] {tag}: {len(tasks)} dev episodes to run -> {rroot}", flush=True)
        if tasks:
            todo.append((tag, ps, tasks))
    if not todo:
        return 0
    from hbf.common.vllm_server import VLLMServer
    va = list(cfg["llm"]["vllm_args"])
    if args.adapter:
        os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
        va += ["--enable-lora", "--max-lora-rank", str(cfg["lora"]["r"]), "--lora-modules", f"policy={args.adapter}"]
    commit = git_commit()
    gen = {"temperature": 0.0, "top_p": 1.0, "max_tokens": cfg.get("eval_max_tokens", 512)}
    with VLLMServer(cfg["llm"]["hf_id"], va, served_name=cfg["llm"]["served_name"]) as srv:
        model = "policy" if args.adapter else cfg["llm"]["served_name"]
        for tag, ps, tasks in todo:
            ecfg = {**cfg, "adapter": args.adapter, "tag": tag}
            if ps is not None:
                ecfg.update(prefix_state=ps, lock_requests=True)
            eps = asyncio.run(run_many(srv.base_url, model, envs, [(t, cfg["seed"], ps) for t in tasks], gen, lam=0.0,
                                       concurrency=cfg.get("eval_concurrency", 64), lock=ps is not None))
            EV.write_rows(tag, dry, tasks, eps, envs, config_hash(ecfg), commit, ps)
    return 0


# ----------------------------------------------------------------------------- dev table + selection
def _B():
    sys.path.insert(0, str(REPO / "analysis"))
    import baselines_round5 as B
    return B


def _agg(B, d: dict, tiers) -> dict | None:
    return B.agg(d, B.keys_of(d, tiers))


def cmd_select(args):
    """Pre-registered (fixed before any dev number): among the candidates (--tags, in
    checkpoint order) the highest POOLED ATYPICAL dev judge accuracy; within SELECT_BAND (1.0) point of it the lowest
    mean price per atypical episode; then the earliest checkpoint. The reference (--ref, SFT ego4 = step 0) is reported,
    not a candidate. Dev tiers are never compared."""
    B = _B()
    tags = ([args.ref] if args.ref else []) + list(args.tags)
    D = {t: B.load(t, "ego4d") for t in tags}
    L = [f"# Ego4D round-5 GRPO: dev table, auto-generated ({now()})", "",
         "`python -m hbf.grpo.r5_ego4d select`. Dev = held-out whole Ego4D train videos (configs/rl/ego4d_dev_r5.json). "
         "Judge = gpt-oss-120b Ego4D slot judge (strict, v_judge). Cells: accuracy % (requests / episode; price / "
         "episode, A .01 K .05 I .15). Atypical = mild + moderate + severe pooled; tiers are not compared. Differences: "
         "tag - ref on the same atypical episodes, video-clustered sign-flip p and bootstrap 95% CI.", "",
         "| policy | typical | atypical pooled | net (acc - 100 x price) | diff vs ref |", "|---|---|---|---|---|"]
    cands = []
    for t in tags:
        ty, at = _agg(B, D[t], ("typical",)), _agg(B, D[t], ATYP)
        diff = B.paired(D[args.ref], D[t], "ego4d", ATYP) if args.ref and t != args.ref and D[args.ref] else "-"
        net = f"{at['acc'] - 100 * at['price']:.1f}" if at else "-"
        L.append(f"| {t} | {B.cell(ty)} | {B.cell(at)} | {net} | {diff} |")
        if t != args.ref and at:
            cands.append((t, at))
    sel = None
    if cands:
        best = max(a["acc"] for _, a in cands)
        band = [(t, a) for t, a in cands if a["acc"] >= best - SELECT_BAND - 1e-9]
        sel = min(band, key=lambda ta: (round(ta[1]["price"], 6), [t for t, _ in cands].index(ta[0])))[0]
        L += ["", f"**Selected (pre-registered rule): `{sel}`** (best pooled atypical {best:.1f}; band "
                  f"{SELECT_BAND}: {', '.join(t for t, _ in band)})"]
    txt = "\n".join(L) + "\n"
    print(txt)
    if args.out:
        Path(args.out).write_text(txt)
    if sel:
        json.dump({"selected": sel, "time": now(), "candidates": [t for t, _ in cands]},
                  open(REPO / "configs/rl/ego4d_r5_selected.json", "w"), indent=1)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "split":
        ap = argparse.ArgumentParser()
        ap.add_argument("--n", type=int, default=150)
        return cmd_split(ap.parse_args(rest))
    if cmd == "labels":
        install()
        from hbf.labels import cf_labels as CF
        return CF.main(rest)
    if cmd == "grpo":
        install()
        from hbf.grpo import grpo_r5 as GR
        return GR.main(rest)
    if cmd == "dev":
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", required=True)
        ap.add_argument("--adapter")
        ap.add_argument("--tag", required=True)
        ap.add_argument("--limit", type=int)
        ap.add_argument("--prefix-state", nargs="*")
        ap.add_argument("--lock-requests", action="store_true")
        a = ap.parse_args(rest)
        if bool(a.prefix_state) != a.lock_requests:
            raise SystemExit("--prefix-state and --lock-requests go together")
        return cmd_dev(a)
    if cmd == "select":
        ap = argparse.ArgumentParser()
        ap.add_argument("--tags", nargs="+", required=True)
        ap.add_argument("--ref")
        ap.add_argument("--out")
        return cmd_select(ap.parse_args(rest))
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
