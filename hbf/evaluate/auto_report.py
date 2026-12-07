"""Unattended results report (results/reports/rl_results_auto.md), regenerated from whatever exists (CPU; safe to re-run).

    python -m hbf.evaluate.auto_report [--jobs <slurm ids>]

Sections: v3 baselines (hbf.evaluate.baselines --source rl-fixed --version v3, recomputed), OAB test v3 policies (judge + EM +
requests per tier, hbf.evaluate.policy_table) with the threshold-AI accuracy at the same pooled request budget, dev EM,
GRPO training curves (metrics.jsonl), GPU-hours of the given Slurm jobs (sacct).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from hbf.common.io_utils import DATA_DIR, REPO, now, read_jsonl

TIERS = ["vc_typical", "mild", "moderate", "severe", "pooled"]
POLICIES = ["sft", "grpo-l0.1", "grpo-l0.05", "grpo-l0.02"]
DEV_TAGS = {"vc_typical": "vc_typical", "mild": "vc_atypical-mild", "moderate": "vc_atypical-moderate",
            "severe": "vc_atypical-severe"}


def thr_at(base: dict, group: str, req: float, chain: str = "AI"):
    env = base["groups"][group]["envelopes"][chain]
    ok = [p["acc"] for p in env if p["req"] <= req + 1e-9]
    return max(ok) if ok else None


def dev_table(tag: str) -> dict:
    out, pooled = {}, []
    for g, ct in DEV_TAGS.items():
        rows = read_jsonl(REPO / "results/raw" / f"rl-{tag}" / f"{ct}.jsonl")
        if not rows:
            continue
        out[g] = {"n": len(rows), "em": 100 * sum(r["em"] for r in rows) / len(rows),
                  "req": sum(r["n_requests"] for r in rows) / len(rows)}
        if g != "vc_typical":
            pooled += rows
    if pooled:
        out["pooled"] = {"n": len(pooled), "em": 100 * sum(r["em"] for r in pooled) / len(pooled),
                         "req": sum(r["n_requests"] for r in pooled) / len(pooled)}
    return out


def grpo_curve(lam: str) -> list[str]:
    m = read_jsonl(DATA_DIR / "results_raw" / f"rl-qa_grpo_l{lam}" / "metrics.jsonl")
    if not m:
        return []
    def avg(rs, k):
        vals = [r[k] for r in rs if isinstance(r.get(k), (int, float))]
        return sum(vals) / len(vals) if vals else float("nan")
    out = [f"- lam {lam}: {len(m)} steps logged (last step {m[-1].get('step')})."]
    for name, rs in (("first 10", m[:10]), ("last 10", m[-10:])):
        out.append(f"  - {name} steps: train acc {avg(rs, 'acc'):.3f}, requests/episode {avg(rs, 'requests'):.3f}, "
                   f"reward {avg(rs, 'reward'):.3f}")
    last = m[-1].get("by_tier") or {}
    if last:
        out.append("  - last step by tier: " + "; ".join(
            f"{t} acc {v.get('acc', 0):.2f} req {v.get('req', 0):.2f}" for t, v in sorted(last.items())))
    return out


def gpu_hours(jobs: list[str]) -> list[str]:
    if not jobs:
        return []
    try:
        txt = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(jobs), "-o",
                              "JobID,JobName,State,ElapsedRaw,AllocTRES"], capture_output=True, text=True,
                             timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return [f"(sacct failed: {e})"]
    lines, tot = ["| job | name | state | elapsed h | GPUs | GPU-h |", "|---|---|---|---|---|---|"], 0.0
    for ln in txt.strip().splitlines():
        jid, name, st, el, tres = (ln.split("|") + [""] * 5)[:5]
        g = 0
        for part in tres.split(","):
            if part.startswith("gres/gpu="):
                g = int(part.split("=")[1])
        h = int(el or 0) / 3600
        tot += h * g
        lines.append(f"| {jid} | {name} | {st} | {h:.2f} | {g} | {h * g:.1f} |")
    lines.append(f"| total | | | | | **{tot:.1f}** |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="*", default=[])
    args = ap.parse_args(argv)
    from hbf.evaluate import baselines
    from hbf.evaluate import policy_table
    try:  # recompute the v3 baselines (judge) so the report never uses a stale file
        baselines.main(["--source", "rl-fixed", "--version", "v3", "--metric", "judge"])
    except Exception as e:  # noqa: BLE001
        print("baselines failed:", e, file=sys.stderr)
    base = json.load(open(REPO / "results/raw/rl-baselines/oab_qwen2.5-omni-7b_judge_rlfixed_v3.json"))
    L = [f"# RL results, auto-generated ({now()})", "",
         "Written by `python -m hbf.evaluate.auto_report` (CPU job after each judge); numbers only, no interpretation. "
         "Hand-written analysis: the paper. Judge = gpt-oss-120b (OpenAudioBench scorer); EM = alias "
         "match (train reward); req = requests per item.", "",
         "## OAB test v3: judge accuracy % (EM %, requests per item)", "",
         "| policy | " + " | ".join(TIERS) + " |", "|---|" + "---|" * len(TIERS)]
    for name, p in (("never", "never"), ("always A", "always:A"), ("always I", "always:I"), ("always AI", "always:AI"),
                    ("oracle", "oracle")):
        cells = []
        for t in TIERS:
            f = base["groups"].get(t, {}).get("fixed", {}).get(p)
            cells.append("–" if f is None else f"{f['acc']:.1f} ({f['req']:.2f})")
        L.append(f"| {name} (fixed states) | " + " | ".join(cells) + " |")
    cells = []
    for t in TIERS:
        g = base["groups"].get(t)
        cells.append("–" if g is None else f"{g['threshold_best_at_budget']['AI']['0.5']:.1f} (≤0.5)")
    L.append("| threshold AI ≤ 0.5 req | " + " | ".join(cells) + " |")
    verdicts = []
    for pol in POLICIES:
        tag = f"{pol}-test"
        try:
            t = policy_table.table(tag, "v3")
        except Exception as e:  # noqa: BLE001
            print(f"{tag}: {e}", file=sys.stderr)
            t = {}
        if not t:
            L.append(f"| **{pol}** | " + " | ".join("pending" for _ in TIERS) + " |")
            continue
        cells = []
        for g in TIERS:
            s = t.get(g)
            if s is None:
                cells.append("–")
            else:
                j = "n/a" if s["judge"] is None else f"{s['judge']:.1f}"
                cells.append(f"{j} (EM {s['em']:.1f}, {s['req']:.2f})")
        L.append(f"| **{pol}** | " + " | ".join(cells) + " |")
        for g in ("pooled", "severe"):
            s = t.get(g)
            if s and s["judge"] is not None and g in base["groups"]:
                th = thr_at(base, g, s["req"])
                verdicts.append(f"- {pol} {g}: judge {s['judge']:.1f} at {s['req']:.2f} req vs threshold AI "
                                f"{'n/a' if th is None else f'{th:.1f}'} at the same budget -> "
                                f"{'BEATS' if th is not None and s['judge'] > th else 'does not beat'} the threshold curve"
                                f" (never {base['groups'][g]['fixed']['never']['acc']:.1f})")
    L += ["", "### Policy vs threshold curve at the policy's own request budget", ""] + (verdicts or ["(pending)"])
    L += ["", "## Dev split (train renders, split dev): EM % (requests per item)", "",
          "| policy | " + " | ".join(TIERS) + " |", "|---|" + "---|" * len(TIERS)]
    for pol in POLICIES:
        d = dev_table(f"{pol}-dev")
        L.append(f"| {pol} | " + " | ".join("pending" if t not in d else f"{d[t]['em']:.1f} ({d[t]['req']:.2f})"
                                          for t in TIERS) + " |")
    L += ["", "## GRPO training (rollouts at T=1, alias-match reward)", ""]
    for lam in ("0.1", "0.05", "0.02"):
        L += grpo_curve(lam) or [f"- lam {lam}: not started"]
    gh = gpu_hours(args.jobs)
    if gh:
        L += ["", "## GPU-hours (sacct, elapsed x allocated GPUs)", ""] + gh
    p = REPO / "results/reports/rl_results_auto.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n")
    print(p.read_text())


if __name__ == "__main__":
    main()
