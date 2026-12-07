"""Tasks (item x condition) and environments for a config.

Config keys (configs/rl/*.yaml):
  conditions: list of {cond_tag, condition, severity, vc_model, manifests: [glob, ...]}
  sources: optional list of `source` values to keep
  image_manifests / desc_manifests: globs
  asr_tool: name (hbf.asr.transcripts.ASR_MODELS)
  actions: e.g. "AI"; desc_letter: D|E; max_requests
  readback: path of the C/K cache (hbf/envs/precompute.py), optional
  split: train|test (records whose split differs are dropped)
"""
from __future__ import annotations

import glob
import hashlib

from hbf.asr.transcripts import ASR_MODELS
from hbf.envs.request_tools import ToolStore
from hbf.common.schema import read_manifest
from hbf.common.io_utils import REPO, read_jsonl
from hbf.envs.env import QAEnv


def _globs(pats) -> list[str]:
    out = []
    for p in pats or []:
        hits = sorted(glob.glob(str(REPO / p)))
        out += [str(h.replace(str(REPO) + "/", "")) for h in hits]
    return out


def load_readback(path) -> dict:
    if not path:
        return {}
    p = path if str(path).startswith("/") else REPO / path
    return {(r["cond_tag"], r["item_id"]): r for r in read_jsonl(p)}


def build(cfg: dict, limit: int | None = None, items: set | None = None):
    """-> (tasks, envs): tasks = [{task_id, cond_tag, rec}], envs = {cond_tag: QAEnv}."""
    imgs, descs = _globs(cfg.get("image_manifests")), _globs(cfg.get("desc_manifests"))
    rb = load_readback(cfg.get("readback"))
    tasks, envs = [], {}
    for c in cfg["conditions"]:
        mans = _globs(c["manifests"])
        if not mans:
            print(f"[data] WARNING no manifests for {c['cond_tag']}: {c['manifests']}", flush=True)
            continue
        scfg = {"input_manifests": mans, "condition": c["condition"], "severity": c.get("severity"),
                "image_manifests": imgs, "desc_manifests": descs, "mode": "omni", "model": cfg["model"],
                "cond_tag": c["cond_tag"], "asr_tool": {"name": cfg["asr_tool"], "hf_id": ASR_MODELS[cfg["asr_tool"]]},
                "takes": []}
        store = ToolStore(scfg)
        envs[c["cond_tag"]] = QAEnv(store, rb, actions=cfg.get("actions", "AI"),
                                    max_requests=cfg.get("max_requests", 2), desc_letter=cfg.get("desc_letter", "D"))
        recs = []
        for m in mans:
            for r in read_manifest(REPO / m):
                if r["condition"] != c["condition"] or r["severity"] != c.get("severity") \
                        or (c.get("vc_model") and r["vc_model"] != c["vc_model"]):
                    continue
                if cfg.get("sources") and r["source"] not in cfg["sources"]:
                    continue
                if cfg.get("split") and r["split"] != cfg["split"]:
                    continue
                if items is not None and r["item_id"] not in items:
                    continue
                recs.append(r)
        recs.sort(key=lambda r: r["item_id"])
        tasks += [{"task_id": f"{c['cond_tag']}/{r['item_id']}", "cond_tag": c["cond_tag"], "rec": r} for r in recs]
    if limit:
        # the same items in every condition, spread over sources (stable hash order)
        ids = sorted({t["rec"]["item_id"] for t in tasks}, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        by_src = {}
        for t in tasks:
            by_src.setdefault(t["rec"]["source"], set()).add(t["rec"]["item_id"])
        k = max(1, limit // max(1, len(by_src)))
        keep = set()
        for s, its in sorted(by_src.items()):
            keep |= set([i for i in ids if i in its][:k])
        keep = set(sorted(keep)[:limit])
        for i in ids:  # top up to exactly `limit` items
            if len(keep) >= limit:
                break
            keep.add(i)
        tasks = [t for t in tasks if t["rec"]["item_id"] in keep]
    return tasks, envs
