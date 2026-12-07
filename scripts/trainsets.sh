#!/bin/bash
# Training-sample generation (text, tool calls, device states and screenshots). The speech of these samples is NOT
# produced by this repository: the manifests these steps write carry text only; supply your own audio for them
# (docs/DATA_FORMAT.md). LLM steps use a local vLLM server (configs/data/*.yaml) or HBF_LLM_* for a hosted API.
#   fdb-train            FDB-style train scenarios (LLM, 1-2 GPUs) -> manifests/source/fdb_train_v1.jsonl
#   fdb-gen              FDB generator v2 scenarios, nothing derived from the FDB-v3 test (LLM)
#   ego4d                Ego4D grounded commands (LLM only for the changed texts) from the Ego4D narration inputs
#   voicecmd-plans       VoiceCmd device states + reference calls + requests per split (CPU)
#   voicecmd-text        VoiceCmd user utterances (LLM), validation and manifests
#   voicecmd-render <manifest> <out dir>   VoiceCmd phone / desktop screenshots from the device states (CPU, Playwright)
source "$(dirname "$0")/_common.sh"
st=${1:-}; shift || true
case "$st" in
  fdb-train) python -m hbf.trainsets.llm_jobs --task fdb_train $L ;;
  fdb-gen)  python -m hbf.trainsets.llm_jobs --task fdb_gen_v2 $L; python -m hbf.trainsets.fdb_gen_v2 --stats ;;
  ego4d)    python -m hbf.trainsets.ego4d_cmd_v2 --plan; python -m hbf.trainsets.llm_jobs --task ego4d_cmd_v2 $L ;;
  voicecmd-plans) python -m hbf.voicecmd.scenarios plans $L ;;
  voicecmd-text)  python -m hbf.voicecmd.llm_jobs --backend "${VCMD_BACKEND:-vllm}" $L; python -m hbf.voicecmd.scenarios stats ;;
  voicecmd-render) python -m hbf.render.voicecmd_render --manifest "$1" --out "$2" ${DRY:+--limit 20} ;;
  *) grep '^#  ' "$0" >&2; exit 2 ;;
esac
