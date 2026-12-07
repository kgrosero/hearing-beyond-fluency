"""Driver for the VoiceCmd synthetic scenario generator (LLM text step; no audio).

    python -m hbf.voicecmd.llm_jobs --limit 20                 # dry run: outputs under $HBF_DATA/dryrun/voicecmd/
    python -m hbf.voicecmd.llm_jobs                            # full run: $HBF_DATA/voicecmd/

Backend: any OpenAI-compatible endpoint (--backend api; env HBF_LLM_BASE_URL / HBF_LLM_API_KEY / HBF_LLM_MODEL,
defaults from configs/voicecmd/voicecmd_v1.yaml), or a local vLLM server started here (--backend vllm).
The paper's scenarios were written by DeepSeek-V4.1-Flash.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from hbf.common.io_utils import DATA_DIR

REPO = Path(__file__).resolve().parents[2]
CFG = REPO / "configs/voicecmd/voicecmd_v1.yaml"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="dry run: N items, outputs under $HBF_DATA/dryrun/voicecmd")
    ap.add_argument("--backend", choices=["api", "vllm"], default="api")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--splits", default="test,dev,train", help="splits to generate, in order")
    ap.add_argument("--concurrency", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(CFG))
    from hbf.voicecmd import api, scenarios
    srv = None
    base_url = args.base_url
    if args.backend == "vllm" and base_url is None:
        from hbf.common.vllm_server import VLLMServer
        srv = VLLMServer(cfg["llm"]["hf_id"], cfg["llm"].get("vllm_args", []), served_name=cfg["llm"]["served_name"]).start()
        base_url = srv.base_url
    conc = args.concurrency or (cfg["api"].get("concurrency", 16) if args.backend == "api" else cfg["concurrency"])
    root = DATA_DIR / ("dryrun/voicecmd" if args.limit else "voicecmd")
    try:
        backend = api.make_backend(cfg, "scenarios", args.backend, base_url)
        print(scenarios.run_llm(cfg, args.limit, backend, root, args.splits.split(","), conc), flush=True)
        if args.backend == "api":
            print(api.usage_summary(), flush=True)
    finally:
        if srv is not None:
            srv.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
