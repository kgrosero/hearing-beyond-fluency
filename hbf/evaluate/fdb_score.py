"""Score an FDB-v3 mirror directory with the *unchanged* FDB-v3 evaluator CLIs, using the local
judge behind a counting proxy, and fail loudly if any judge call fell back.

    python -m hbf.evaluate.fdb_score --mirror $DATA_DIR/fdb_v3_runs/<run> --provider <p> \
        --out results/fdb_v3/<run> [--judge-config configs/eval/judge_gpt-oss-120b.yaml | --no-llm]
        [--judge-base-url http://127.0.0.1:PORT/v1]

Runs, per mode, `evaluate_tool_calls.py` and `evaluate_pass_rate.py` with
`--results-dir <mirror> --provider <p> --output <out>/<name>_{exact,llm}.json`, cwd = <out>/_cwd
(so the CLIs never read or write inside the read-only clone). Exact-match scoring always runs;
the LLM-judge pass runs unless --no-llm.

Judge checks (any failure -> exit 1, numbers must not be used):
  * the proxy saw no HTTP errors and no unparseable replies (the evaluators' silent fallbacks);
  * the number of judge calls equals the number the evaluators should have made
    (one per expected call whose function was called, + one response judgment per non-empty
    transcript for evaluate_tool_calls; for pass rate only scenarios passing tool selection);
  * every argument explanation in the LLM reports is one the judge actually returned.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import subprocess
import sys
from pathlib import Path

from hbf.common.io_utils import FDB_V3, REPO, load_config, now
from hbf.common.judge_proxy import JudgeProxy

EVALUATORS = {"tool_calls": "evaluate_tool_calls.py", "pass_rate": "evaluate_pass_rate.py"}
# Round 5 (rl, 2026-11-27): HBF_FDB_BENCHMARK = an FDB-format benchmark JSON built from our own manifests (e.g. the
# FDB dev set, hbf.evaluate.dev_r5 bench) for the unchanged evaluator CLIs; unset = FDB-v3's released benchmark (as before).
BENCHMARK = Path(os.environ.get("HBF_FDB_BENCHMARK") or (FDB_V3 / "benchmark_data_v2.json"))
EXACT_EXPLANATIONS = ("All arguments match", "Missing argument:", "Mismatch '")
RESPONSE_FALLBACKS = ("OpenAI client unavailable.", "LLM parsing error")


def result_files(mirror: Path, provider: str, scenario_ids: set) -> list[Path]:
    """Same discovery + filter as the CLIs, in the same order, to map report rows back to folders."""
    out = []
    for f in pathlib.Path(mirror).rglob(f"result_{provider}.json"):
        eid = json.load(open(f)).get("example_id")
        if eid and eid in scenario_ids:
            out.append(f)
    return out


def expected_judge_calls(name: str, report: dict) -> int:
    n = 0
    for r in report["scenario_results"]:
        if name == "tool_calls":
            n += sum(1 for d in r["metrics"]["argument_acc"].get("details", []) if "actual_args" in d)
            if r["turn_take_success"]:
                n += 1  # response judgment (transcript non-empty)
        else:
            n += sum(1 for d in r["checks"].get("argument_accuracy", {}).get("details", []) if "actual_args" in d)
    return n


def report_explanations(name: str, report: dict):
    args, resp = [], []
    for r in report["scenario_results"]:
        if name == "tool_calls":
            args += [d["explanation"] for d in r["metrics"]["argument_acc"].get("details", []) if "actual_args" in d]
            if r["turn_take_success"]:
                resp.append(r["metrics"]["response_qual"].get("explanation", ""))
        else:
            args += [d["explanation"] for d in r["checks"].get("argument_accuracy", {}).get("details", [])
                     if "actual_args" in d]
    return args, resp


def run_cli(name: str, mirror: Path, provider: str, out_json: Path, use_llm: bool, env: dict, cwd: Path) -> dict:
    cmd = [sys.executable, str(FDB_V3 / EVALUATORS[name]), "--benchmark", str(BENCHMARK),
           "--results-dir", str(mirror), "--provider", provider, "--output", str(out_json)]
    if use_llm:
        cmd.append("--use-llm")
    print("$", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    (out_json.parent / (out_json.stem + ".stdout.txt")).write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"{name} failed ({p.returncode}):\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return json.load(open(out_json))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", required=True)
    ap.add_argument("--provider", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge-config", default="configs/eval/judge_gpt-oss-120b.yaml")
    ap.add_argument("--judge-base-url", default=None)
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args(argv)

    mirror, out = Path(args.mirror).resolve(), Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    if str(out).startswith(str(FDB_V3)) or str(mirror).startswith(str(FDB_V3)):
        raise SystemExit("refusing to read results from / write into the FDB-v3 clone")
    cwd = out / "_cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    bench = json.load(open(BENCHMARK))
    files = result_files(mirror, args.provider, {s["id"] for s in bench["scenarios"]})
    print(f"{len(files)} result files for provider {args.provider} in {mirror}", flush=True)
    if not files:
        raise SystemExit("no result files")

    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI")}
    summary = {"mirror": str(mirror), "provider": args.provider, "n_files": len(files), "scored_at": now(),
               "folders": [f.parent.name for f in files], "modes": {}}

    for name in EVALUATORS:
        rep = run_cli(name, mirror, args.provider, out / f"{name}_exact.json", False, env, cwd)
        summary["modes"][f"{name}_exact"] = headline(name, rep)

    status = 0
    if not args.no_llm:
        server = None
        jcfg = load_config(REPO / args.judge_config)
        if args.judge_base_url:
            upstream = args.judge_base_url
        else:
            from hbf.common.vllm_server import VLLMServer
            server = VLLMServer(jcfg["hf_id"], jcfg.get("vllm_args", []), served_name="gpt-4o").start()
            upstream = server.base_url
        proxy = JudgeProxy(upstream, out / "judge_calls.jsonl", min_max_tokens=jcfg.get("min_max_tokens", 4096),
                           reasoning_effort=jcfg.get("reasoning_effort")).start()
        jenv = dict(env, OPENAI_BASE_URL=proxy.base_url, OPENAI_API_KEY="local")
        summary["judge"] = {"model": jcfg["hf_id"], "config": args.judge_config,
                            "min_max_tokens": proxy.min_max_tokens, "reasoning_effort": proxy.reasoning_effort}
        try:
            for name in EVALUATORS:
                proxy.reset()
                rep = run_cli(name, mirror, args.provider, out / f"{name}_llm.json", True, jenv, cwd)
                exp = expected_judge_calls(name, rep)
                arg_expl, resp_expl = report_explanations(name, rep)
                judged = collections.Counter(proxy.explanations)
                not_from_judge = []
                for e in arg_expl:  # multiset check: each report explanation must be a judge reply
                    if judged[str(e)] > 0:
                        judged[str(e)] -= 1
                    else:
                        not_from_judge.append(e)
                resp_fallback = [e for e in resp_expl if e.startswith(RESPONSE_FALLBACKS)]
                stats = dict(proxy.stats, expected_calls=exp,
                             arg_explanations_not_from_judge=len(not_from_judge),
                             response_fallbacks=len(resp_fallback))
                ok = (stats["http_fail"] == 0 and stats["parse_fail"] == 0 and stats["calls"] == exp
                      and not not_from_judge and not resp_fallback)
                stats["ok"] = ok
                summary["modes"][f"{name}_llm"] = dict(headline(name, rep), judge=stats)
                print(f"[judge] {mirror.name} {name}: {stats}", flush=True)
                if not ok:
                    status = 1
                    print(f"JUDGE CHECK FAILED for {mirror.name} {name}: numbers fell back or calls missing", flush=True)
        finally:
            proxy.stop()
            if server:
                server.stop()
        summary["judge_calls_total"] = sum(m["judge"]["calls"] for k, m in summary["modes"].items() if "judge" in m)
    summary["judge_ok"] = status == 0 if not args.no_llm else None
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "folders"}, indent=1))
    return status


def headline(name: str, rep: dict) -> dict:
    if name == "tool_calls":
        return {"n": rep["total_scenarios"], "turn_take_rate": rep["turn_taking"]["turn_take_rate"],
                **{k: rep["by_metric"][k] for k in ("tool_selection_acc", "argument_acc", "response_qual",
                                                     "tool_selection_acc_all", "argument_acc_all")}}
    # The 4 "_20" scenarios carry a conditional call ("Only if flight < $300") that the mock can never
    # satisfy; report the pass rate without them as well.
    rest = [r for r in rep["scenario_results"] if r["scenario_id"] not in CONDITIONAL]
    return {"n": rep["total_scenarios"], "pass_rate": rep["overall_pass_rate"], "passed": rep["passed"],
            "failure_breakdown": rep["failure_breakdown"],
            "pass_rate_excl_conditional": round(sum(r["passed"] for r in rest) / len(rest), 3) if rest else None,
            "n_excl_conditional": len(rest)}


CONDITIONAL = {"travel_20", "finance_20", "housing_20", "ecommerce_20"}


if __name__ == "__main__":
    raise SystemExit(main())
