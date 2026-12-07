#!/bin/bash
# Transcripts of the request tools (A = ASR-Dys, K = four recognisers) into $HBF_DATA/agent_cache. 1 GPU.
#   scripts/asr.sh agentic <manifest.jsonl> ...     FDB / Ego4D condition manifests
#   scripts/asr.sh voicecmd <manifest.jsonl> ...    VoiceCmd manifests (synthetic and real)
source "$(dirname "$0")/_common.sh"
ASRS="parakeet-sapc-soup parakeet-sapc12-syn parakeet-unified-en whisper-large-v3"
bed=${1:-}; shift || true
case "$bed" in
  agentic)  python -m hbf.asr.transcripts --asr $ASRS --manifests "$@" $L ;;
  voicecmd) python -m hbf.asr.voicecmd_asr --asr $ASRS --manifests "$@" $L ;;
  *) echo "usage: $0 agentic|voicecmd <manifests...>" >&2; exit 2 ;;
esac
