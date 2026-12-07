"""Secondary FDB-v3 scoring view : copy a mirror with every
None-valued argument removed from `actual_tool_calls` (optional args the agent did not set, which
AssistantFnc logs as None and the gpt-oss judge penalises as "extra"). Everything else is unchanged.

    python -m hbf.evaluate.fdb_dropnone --mirror $DATA_DIR/fdb_v3_runs/<run> --provider <p>
    -> $DATA_DIR/fdb_v3_runs/<run>__dropnone/<folder>/result_<p>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def make(mirror: str | Path, provider: str) -> Path:
    src = Path(mirror)
    dst = src.with_name(src.name + "__dropnone")
    n = changed = 0
    for f in sorted(src.glob(f"*/result_{provider}.json")):
        d = json.load(open(f))
        for c in d.get("actual_tool_calls", []):
            new = {k: v for k, v in c["args"].items() if v is not None}
            changed += len(new) != len(c["args"])
            c["args"] = new
        d["derived_from"] = str(f)
        d["derivation"] = "None-valued args dropped (secondary view)"
        out = dst / f.parent.name
        out.mkdir(parents=True, exist_ok=True)
        json.dump(d, open(out / f.name, "w"), indent=1, ensure_ascii=False)
        n += 1
    print(f"{src.name}: {n} files, {changed} calls lost a None arg -> {dst}", flush=True)
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", required=True)
    ap.add_argument("--provider", required=True)
    a = ap.parse_args(argv)
    make(a.mirror, a.provider)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
