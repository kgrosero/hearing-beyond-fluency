# Sourced by the stage scripts. Run them from anywhere; they cd to the repo root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HBF_DATA=${HBF_DATA:-$PWD/data}          # audio, images, ASR caches, run outputs (docs/DATA_FORMAT.md)
export HBF_CKPT=${HBF_CKPT:-$PWD/checkpoints}   # SFT / GRPO adapters
export VLLM_DISABLE_COMPILE_CACHE=1
mkdir -p logs
L=${DRY:+--limit 20}                            # DRY=1: 20-item dry run, outputs under dryrun trees
FS="none A I K AI AK IK AIK"                    # the 8 fixed request policies (A = ASR-Dys transcript, I = picture,
                                                # K = "did you say ...?" over four recognisers)
# kill a job whose vLLM log stops growing (silent NCCL hangs with tensor parallelism)
wd() { python -m hbf.common.watchdog --stall "${STALL:-2400}" --watch "logs/vllm_*.log" "$@"; }
jd() { STALL=3600 wd --watch "$HBF_DATA/rl_scores/*/*" --watch "$HBF_DATA/rl_scores/*/*/*/*" \
           --watch "$HBF_DATA/dryrun/rl_scores/*/*" --watch "$HBF_DATA/dryrun/rl_scores/*/*/*/*" -- \
           python -m hbf.evaluate.eval_agentic judge --tags "$@" --workers "${WORKERS:-8}" ${DRY:+--dry}; }
