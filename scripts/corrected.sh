#!/bin/bash
# Corrected-transcript baselines: ASR n-best lists -> published hypothesis-to-transcript corrector (SAP-Hypo5 H2T,
# Llama-3.1-8B + LoRA; clone it to third_party/SAP-Hypo5 or set SAP_HYPO5_REPO) -> the learned policies with the
# corrected transcript as their A tool.
#   nbest [k/n]          beam n-best of the dysarthric-speech ASR on every test set (CPU or GPU; shard k of n)
#   h2t                  corrected transcripts of all n-bests (1 GPU)
#   wer                  WER of the transcripts (CPU)
#   policy <bed> <tag> <adapter dir>   learned policy with the corrected A tool; bed fdb | ego4d | vsyn | vsap (1 GPU)
#   judge <tag> ...      judge FDB / Ego4D tags (2 GPUs)
source "$(dirname "$0")/_common.sh"
st=${1:-}; shift || true
case "$st" in
  nbest)  python -m hbf.evaluate.lit_baselines nbest --sets all ${1:+--shard "$1"} --threads 8 --check-greedy $L ;;
  h2t)    wd -- python -m hbf.evaluate.eval_lit h2t ${DRY:+--limit 5} ;;
  wer)    python -m hbf.evaluate.lit_baselines wer --sets all ${DRY:+--dry} ;;
  policy) bed=$1; C=configs/rl/lit_polAh2t_${bed}_v1.yaml
          case "$bed" in
            fdb|ego4d) wd -- python -m hbf.evaluate.eval_lit agentic run --config $C --beds $bed --adapter "$3" --tag "$2" $L ;;
            *)         wd -- python -m hbf.evaluate.eval_lit voicecmd run --config $C --adapter "$3" --tag "$2" $L ;;
          esac ;;
  judge)  jd "$@" ;;
  *) grep '^#  ' "$0" >&2; exit 2 ;;
esac
