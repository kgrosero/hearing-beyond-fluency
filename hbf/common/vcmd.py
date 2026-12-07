"""Run an RL-stack module with the VoiceCmd bed installed (hbf.envs.env_voicecmd.install).

    python -m hbf.common.vcmd hbf.sft.sft      --config configs/rl/voicecmd_sft_v1.yaml [--limit 20]
    python -m hbf.common.vcmd hbf.labels.cf_labels plan|run|stats --config configs/rl/voicecmd_grpo_r5_v1.yaml ...
    python -m hbf.common.vcmd hbf.grpo.grpo_r5  --config configs/rl/voicecmd_grpo_r5_v1.yaml [--limit 20 --steps 2]

The module's own main() runs with the remaining arguments; nothing in the module is changed on disk.
"""
from __future__ import annotations

import importlib
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    from hbf.envs import env_voicecmd
    env_voicecmd.install()
    mod = importlib.import_module(argv[0])
    return mod.main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
