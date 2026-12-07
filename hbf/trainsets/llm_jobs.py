"""Driver for the LLM text generators of the training samples (one vLLM server, several tasks; no audio).

    python -m hbf.trainsets.llm_jobs --task fdb_train [--task fdb_gen_v2] [--limit 20]

Tasks:
  fdb_train     FDB SFT scenarios (hbf/trainsets/fdb_train.py)
  fdb_gen_v2    FDB GRPO scenarios + dev set from the call-plan grammar (hbf/trainsets/fdb_gen_v2.py)
  ego4d_cmd     Ego4D grounded commands from narrations (hbf/trainsets/ego4d_cmd.py)
  ego4d_cmd_v2  Ego4D commands re-targeted to the object of change (hbf/trainsets/ego4d_cmd_v2.py)
The LLM is Qwen3.8-27B-FP8 with the server settings of configs/data/fdb_train_v1.yaml.
"""
from __future__ import annotations

import argparse
import sys

from hbf.common.vllm_server import VLLMServer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", action="append", choices=["fdb_train", "fdb_gen_v2", "ego4d_cmd", "ego4d_cmd_v2"],
                    required=True)
    ap.add_argument("--limit", type=int, default=None, help="dry run: first N items, written under $HBF_DATA/dryrun")
    ap.add_argument("--base-url", default=None, help="use a running server instead of starting one")
    args = ap.parse_args(argv)

    from hbf.trainsets import fdb_train
    cfg = fdb_train.load_cfg()
    llm = cfg["llm"]
    srv = None
    base_url = args.base_url
    if base_url is None:
        srv = VLLMServer(llm["hf_id"], llm.get("vllm_args", []), served_name=llm["served_name"]).start()
        base_url = srv.base_url
    try:
        for task in args.task:
            if task == "fdb_train":
                fdb_train.run(cfg, args.limit, base_url)
            elif task == "fdb_gen_v2":
                from hbf.trainsets import fdb_gen_v2
                fdb_gen_v2.run(fdb_gen_v2.load_cfg(), args.limit, base_url)
            elif task == "ego4d_cmd":
                from hbf.trainsets import ego4d_cmd
                ego4d_cmd.run(ego4d_cmd.load_cfg(), args.limit, base_url)
            else:
                from hbf.trainsets import ego4d_cmd, ego4d_cmd_v2
                ego4d_cmd_v2.run(ego4d_cmd.load_cfg(), args.limit, base_url)
        if srv is not None:
            print(f"[llm_jobs] requests served: {srv.metric('vllm:request_success_total'):.0f}")
    finally:
        if srv is not None:
            srv.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
