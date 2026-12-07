#!/bin/bash
# Zero-shot rows of the paper.
#   fdb-sweep <model>        Table 1: FDB-v3 original / typical-control / atypical tiers for one model (1-2 GPUs),
#                            model in qwen2.5-omni-7b, qwen3-omni-30b-a3b-instruct, cascade-whisper-qwen3.8-27b
#   fdb-score <run> <provider>   score one FDB-v3 mirror ($HBF_DATA/fdb_v3_runs/<run>; provider = the config's `provider`)
#                            with the official evaluator + gpt-oss-120b judge (2 GPUs)
#   fdb-table                Table 1 numbers (CPU)
#   q3 <bed>                 Qwen3-Omni with the request menu and the fixed policies; bed fdb | ego4d | vsyn | vsap
#   casc <bed>               Whisper -> Qwen3.8-27B cascade, no request and always transcript + picture; bed ego4d | vsyn | vsap
#   casc-fdb                 the same cascade on FDB (its configs/rl/agentic_test_photo_v2_casc2_v4.yaml)
#   judge <tag> ...          judge FDB / Ego4D episodes (gpt-oss-120b, 2 GPUs); VoiceCmd is graded by rules, no judge
source "$(dirname "$0")/_common.sh"
st=${1:-}; shift || true
case "$st" in
  fdb-sweep) m=$1
          for c in configs/eval/fdb_v3/${m}_original.yaml configs/eval/fdb_v3/${m}_vc_typical_catts-exp025_wf.yaml \
                   configs/eval/fdb_v3/${m}_vc_atypical-{mild,moderate,severe}_catts-exp025_v3_wf.yaml; do
              wd -- python -m hbf.envs.fdb_offline --config "$c" $L
          done ;;
  fdb-score) M=$HBF_DATA/fdb_v3_runs/$1; J=(--judge-config configs/eval/judge_gpt-oss-120b.yaml)
          python -m hbf.evaluate.fdb_score --mirror "$M" --provider "$2" --out "results/fdb_v3/$1" "${J[@]}"
          python -m hbf.evaluate.fdb_dropnone --mirror "$M" --provider "$2"      # secondary view: None-valued args dropped
          python -m hbf.evaluate.fdb_score --mirror "${M}__dropnone" --provider "$2" --out "results/fdb_v3/$1__dropnone" "${J[@]}" ;;
  fdb-table) python -m hbf.zeroshot.fdb_sweep --set sweep_wf_v3 ;;
  q3)     case "$1" in
            fdb)   C=configs/rl/agentic_test_photo_v2_q3_v4.yaml; R="python -m hbf.evaluate.eval_agentic run --beds fdb" ;;
            ego4d) C=configs/rl/agentic_test_q3_v4.yaml;          R="python -m hbf.evaluate.eval_agentic run --beds ego4d" ;;
            vsyn)  C=configs/rl/zs_q3_vsyn_v2.yaml;               R="python -m hbf.evaluate.eval_voicecmd run" ;;
            vsap)  C=configs/rl/zs_q3_vsap_v1.yaml;               R="python -m hbf.evaluate.eval_voicecmd run" ;;
          esac
          T=$([ "$1" = fdb ] || [ "$1" = ego4d ] && echo agentic-q3 || echo "zs-q3-$1")
          wd -- $R --config $C --tag $T $L
          wd -- $R --config $C --tag $T $L --prefix-state $FS --lock-requests ;;
  casc)   if [ "$1" = ego4d ]; then
              wd -- python -m hbf.evaluate.eval_lit agentic run --config configs/rl/zs_casc_ego4d_v1.yaml --tag zs-casc-ego4d \
                  --beds ego4d --prefix-state none AI --lock-requests $L
          else
              wd -- python -m hbf.evaluate.eval_lit voicecmd run --config configs/rl/zs_casc_$1_v1.yaml --tag zs-casc-$1 \
                  --prefix-state none AI --lock-requests $L
          fi ;;
  casc-fdb) wd -- python -m hbf.evaluate.eval_agentic run --config configs/rl/agentic_test_photo_v2_casc2_v4.yaml --beds fdb \
              --tag agentic-casc $L --prefix-state none AI --lock-requests ;;
  judge)  jd "$@" ;;
  *) grep '^#  ' "$0" >&2; exit 2 ;;
esac
