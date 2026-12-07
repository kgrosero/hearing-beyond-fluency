#!/bin/bash
# FDB-v3 bed (photo-v2 pictures): SFT labels -> SFT -> counterfactual labels -> GRPO -> dev selection -> test.
# Paper policy: GRPO step 60 (tag r5test-fdbsft_s60). DRY=1 runs any stage on 20 items.
#   oracle-v1            fixed-state runs of the base model on the first train set (seed of v3; 1 + 2 GPUs)
#   oracle               fixed-state runs on train v3 (picture states; 1 GPU, then Qwen3-Omni teacher, 2 GPUs)
#   build-sft            SFT sets v3 and v3c (+ corrected-transcript line) and v3nr (no requests; baseline) (CPU)
#   sft [v3c|v3nr]       LoRA SFT of Qwen2.5-Omni-7B (1 GPU) -> $HBF_CKPT/agentic_train_<v>/sft/{peft,vllm}
#   labels [k/n]         counterfactual labels of the SFT adapter on the planned GRPO tasks (1 GPU per part)
#   grpo                 GRPO, 60 steps (2 GPUs; exit 75 = stalled, rerun to resume)
#   dev <step>           FDB dev episodes of $HBF_CKPT/agentic_grpo_r5_fdbsft/step_<step>/vllm (1 GPU)
#   judge-dev <tag> ...  judge dev tags against the FDB dev benchmark (2 GPUs); then `select`
#   select <tags...>     dev table + pre-registered checkpoint selection (CPU)
#   test <name> <adapter dir>   test episodes, free menu + the 8 fixed policies -> tag r5test-<name> (1 GPU)
#   judge-test <tag> ... judge test tags (2 GPUs)
#   base                 untrained base model, fixed policies, first-turn harness -> tag agentic-baseft (1 GPU)
#   sft-test <v>         test episodes of an SFT adapter -> tag agentic-sft_<v> (1 GPU)
source "$(dirname "$0")/_common.sh"
C3=$HBF_DATA/rl_cache/agent_cache_v3          # train-side transcripts (built with scripts/asr.sh on the train manifests)
CFG=configs/rl/agentic_grpo_r5_fdbsft.yaml
DEV=configs/rl/agentic_dev_r5.yaml
TEST=configs/rl/agentic_test_photo_v2_r5_v4.yaml
BENCH=$HBF_DATA/rl_cache/bench/fdb_dev_v1.json
O=hbf.labels.oracle_agentic
st=${1:-}; shift || true
case "$st" in
  oracle-v1) export AGENT_CACHE=$HBF_DATA/rl_cache/agent_cache
          python -m $O fdb-base --config configs/rl/agentic_train.yaml $L
          python -m $O fdb-ck --config configs/rl/agentic_train.yaml $L
          wd -- python -m $O qwen3 --config configs/rl/agentic_train.yaml --beds fdb $L ;;
  oracle) export AGENT_CACHE=$C3
          python -m $O fdb-v3-seed --config configs/rl/agentic_train_v3.yaml $L
          wd -- python -m $O fdb-v3 --config configs/rl/agentic_train_v3.yaml $L
          wd -- python -m $O qwen3 --config configs/rl/agentic_train_v3.yaml --beds fdb $L ;;
  build-sft) export AGENT_CACHE=$C3
          python -m $O build-sft --config configs/rl/agentic_train_v3.yaml $L
          python -m $O sft-corrected --config configs/rl/agentic_train_v3c.yaml $L
          python -m $O sft-norequest --config configs/rl/agentic_train_v3nr.yaml $L ;;
  sft)    export AGENT_CACHE=$C3; python -m hbf.sft.sft --config configs/rl/agentic_train_${1:-v3c}.yaml $L ;;
  labels) P=(); [ -z "${1:-}" ] || P=(--part "$1")
          python -m hbf.labels.cf_labels plan --config $CFG $L
          wd -- python -m hbf.labels.cf_labels run --config $CFG --adapter "$HBF_CKPT/agentic_train_v3c/sft/vllm" "${P[@]}" $L
          python -m hbf.labels.cf_labels stats --config $CFG $L ;;
  grpo)   S=(); [ -z "${DRY:-}" ] || S=(--steps 2)
          STALL=3600 wd -- python -m hbf.grpo.grpo_r5 --config $CFG $L "${S[@]}" ;;
  dev)    s=$(printf %04d "$1")
          wd -- python -m hbf.evaluate.eval_agentic run --config $DEV --adapter "$HBF_CKPT/agentic_grpo_r5_fdbsft/step_$s/vllm" \
              --tag "r5dev-fdbsft_s$1" --beds fdb $L ;;
  judge-dev) [ -e "$BENCH" ] || python -m hbf.evaluate.dev_r5 bench
          export HBF_FDB_BENCHMARK=$BENCH; jd "$@" ;;
  select) python -m hbf.evaluate.dev_r5 table --tags "$@" --select ${DRY:+--dry} ;;
  test)   wd -- python -m hbf.evaluate.eval_agentic run --config $TEST --adapter "$2" --tag "r5test-$1" --beds fdb $L
          wd -- python -m hbf.evaluate.eval_agentic run --config $TEST --adapter "$2" --tag "r5test-$1" --beds fdb $L \
              --prefix-state $FS --lock-requests ;;
  judge-test) unset HBF_FDB_BENCHMARK; jd "$@" ;;
  base)   wd -- python -m hbf.evaluate.eval_firstturn run --config configs/rl/agentic_test_photo_v2nm_v4.yaml --tag agentic-baseft \
              --beds fdb --harness firstturn $L --prefix-state $FS ;;
  sft-test) C=configs/rl/agentic_test_photo_v2c_v4.yaml; [ "$1" = v3nr ] && C=configs/rl/agentic_test_photo_v2nr_v4.yaml
          wd -- python -m hbf.evaluate.eval_agentic run --config $C --adapter "$HBF_CKPT/agentic_train_$1/sft/vllm" \
              --tag "agentic-sft_$1" --beds fdb $L ;;
  *) grep '^#  ' "$0" >&2; exit 2 ;;
esac
