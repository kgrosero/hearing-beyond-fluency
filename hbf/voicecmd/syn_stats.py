"""Statistics and separation checks for the synthetic VoiceCmd scenarios (and SAP-Cmd overlap).

    python -m hbf.voicecmd.syn_stats [--dir manifests/voicecmd] [--jobs 16] [--out $DATA_DIR/voicecmd/syn_stats.json]

* counts per split x kind / device / tool, utterance length;
* value disjointness: open-class values found in the device states (contact-name tokens, file topics, media titles /
  artists / shows, drugs, saved-place addresses, group names) and in the reference calls (entity arguments), pairwise
  overlap across train / dev / test and against the SAP-Cmd reference values (should be 0 except closed vocabularies:
  system apps, rooms, list names, event types, saved-place names such as "Home", channels);
* character similarity (difflib ratio, both directions, like hbf/trainsets/fdb_gen_v2): per item of the later split, the max
  over the earlier one (test vs train, dev vs train, test vs dev) and vs the SAP Digital Assistant Command prompts.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from hbf.voicecmd import state as S
from hbf.voicecmd.scenarios import DATA, REPO, max_sim, sap_corpus

OPEN = {"name_token", "file_topic", "media", "drug", "address", "group", "ref_entity"}


def read(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def state_values(st: dict) -> dict:
    v = defaultdict(set)
    for c in st["contacts"]:
        for t in S.norm(c["name"]).split():
            if not re.match(r"^(dr|mom|dad|the)$", t):
                v["name_token"].add(t)
    for f in st["files"]:
        if f["name"].startswith("Screenshot"):
            continue
        base = re.sub(r"( \(\d\)| draft| notes)?\.[a-z0-9]+$", "", f["name"])
        v["file_topic"].add(S.norm(re.sub(r"\d+", "#", base)))
    for items in st["media"]["library"].values():
        for it in items:
            v["media"].add(S.norm(it["title"]))
            if it.get("artist"):
                v["media"].add(S.norm(it["artist"]))
            if it.get("show"):
                v["media"].add(S.norm(it["show"]))
    for m in st["medications"]:
        v["drug"].add(S.norm(m["drug"]))
    for p in st["saved_places"]:
        v["address"].add(S.norm(re.sub(r"^\d+ ", "", p["address"])))
    for t in st["message_threads"]:
        if t.get("name"):
            v["group"].add(S.norm(t["name"]))
    return v


ENTITY = {"name", "to", "title", "app", "device", "place", "drug", "list", "window"}


def ref_values(rec: dict) -> set:
    out = set()
    for c in rec["reference"]["calls"]:
        for k, val in c["arguments"].items():
            if k in ENTITY and isinstance(val, str):
                out.add(f"{c['name']}.{k}={S.norm(val)}")
    return out


def _sim(args):
    text, corpus = args
    return max_sim(text, corpus)


def sim_dist(items, corpus, jobs):
    if not items or not corpus:
        return None
    with Pool(jobs) as pool:
        res = pool.map(_sim, [(t, corpus) for _, t in items], chunksize=8)
    rs = sorted(((r[0], iid, r[1]) for (iid, _), r in zip(items, res)), reverse=True)
    v = [x[0] for x in rs]
    return {"n": len(v), "median": round(statistics.median(v), 3), "p95": round(sorted(v)[int(0.95 * (len(v) - 1))], 3),
            "max": round(v[0], 3), "n_ge_0.8": sum(x >= 0.8 for x in v), "n_ge_0.9": sum(x >= 0.9 for x in v),
            "worst": [{"ratio": round(r, 3), "item": i, "closest": c} for r, i, c in rs[:3]]}


def report(cfg=None, mdir: Path | None = None, jobs: int = 16, out: Path | None = None) -> dict:
    mdir = Path(mdir or REPO / "manifests/voicecmd")
    recs = {}
    for split in ("train", "dev", "test"):
        p = mdir / f"voicecmd_syn_{split}_v1.jsonl"
        if p.exists():
            recs[split] = read(p)
    res = {"counts": {}, "overlap": {}, "similarity": {}}
    vals = {}
    for split, rs in recs.items():
        c = {"n": len(rs), "kind": Counter(r["meta"]["kind"] for r in rs),
             "device": Counter(r["meta"]["device_type"] for r in rs),
             "os": Counter(r["meta"]["os_style"] for r in rs),
             "tool": Counter(t for r in rs for t in r["meta"]["tools"]),
             "n_calls": Counter(len(r["reference"]["calls"]) for r in rs),
             "words_median": statistics.median(len(r["text"].split()) for r in rs) if rs else 0,
             "contacts_median": None}
        v = defaultdict(set)
        ncont = []
        for r in rs:
            st = json.loads(Path(r["meta"]["state_path"]).read_text())
            ncont.append(len(st["contacts"]))
            for k, s in state_values(st).items():
                v[k] |= s
            v["ref_entity"] |= ref_values(r)
        c["contacts_median"] = statistics.median(ncont) if ncont else None
        c["apps_median"] = None
        res["counts"][split] = {k: (dict(x) if isinstance(x, Counter) else x) for k, x in c.items()}
        vals[split] = v
    sap = {}
    lf = DATA / "voicecmd/sap/sapcmd_references.jsonl"
    if lf.exists():
        sv = defaultdict(set)
        for line in open(lf):
            r = json.loads(line)
            if r.get("action"):
                for cc in r["calls"]:
                    for k, val in cc["arguments"].items():
                        if k in ("name", "to") and isinstance(val, str) and not re.search(r"\d{3}", val):
                            sv["name_token"] |= set(S.norm(val).split()) - {"the", "family", "and"}
                        elif k == "drug":
                            sv["drug"].add(S.norm(val))
                        elif k == "title":
                            sv["media"].add(S.norm(val))
        sap = sv
    splits = list(recs)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            res["overlap"][f"{a}-{b}"] = {k: {"n": len(vals[a][k] & vals[b][k]), "examples": sorted(vals[a][k] & vals[b][k])[:8]}
                                          for k in sorted(OPEN)}
        if sap:
            res["overlap"][f"{a}-sapcmd"] = {k: {"n": len(vals[a][k] & sap[k]), "examples": sorted(vals[a][k] & sap[k])[:8]}
                                             for k in ("name_token", "drug", "media")}
    items = {s: [(r["item_id"], r["text"].lower()) for r in rs] for s, rs in recs.items()}
    corp = sap_corpus()
    for a, b in (("test", "train"), ("dev", "train"), ("test", "dev")):
        if a in items and b in items:
            res["similarity"][f"{a}_vs_{b}"] = sim_dist(items[a], [(i, t) for i, t in items[b]], jobs)
    for s in items:
        res["similarity"][f"{s}_vs_sap_prompts"] = sim_dist(items[s], corp, jobs)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    report(None, a.dir, a.jobs, a.out)


if __name__ == "__main__":
    main()
