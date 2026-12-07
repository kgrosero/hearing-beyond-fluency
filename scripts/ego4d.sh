#!/bin/bash
# Ego4D grounded-command bed: SFT labels -> SFT -> counterfactual labels -> GRPO -> dev selection -> test.
# Paper policy: GRPO step 20 (tag agentic-grpo_r5ego4). DRY=1 runs any stage on 20 items.
#   oracle-v1            fixed-state runs of the base model and the Qwen3-Omni teacher on the first train set (1 + 2 GPUs)
#   oracle               seed from oracle-v1, then the states that are cheaper by price (1 GPU)
#   build-sft            SFT set, and the no-request SFT set (baseline) (CPU)
#   sft [ego4|ego4nr]    LoRA SFT (1 GPU) -> $HBF_CKPT/agentic_train_<v>/sft/{peft,vllm}
#   split                dev split = held-out whole train videos -> configs/rl/ego4d_dev_r5.json (CPU, shipped)
#   labels [k/n]         counterfactual labels of the SFT adapter on the planned GRPO tasks (1 GPU per part)
#   grpo                 GRPO (2 GPUs; exit 75 = stalled, rerun to resume)
#   dev <step>           dev episodes of $HBF_CKPT/agentic_grpo_r5_ego4/step_<step>/vllm -> tag r5ego-dev-s<step> (1 GPU)
#   judge <tag> ...      Ego4D slot judge, gpt-oss-120b (2 GPUs)
#   select <tags...>     dev table + pre-registered checkpoint selection (CPU)
#   test <tag> <adapter dir>   Ego4D test v4, free menu + the 8 fixed policies (1 GPU)
#   base                 untrained base model, fixed policies, first-turn harness -> tag agentic-baseft (1 GPU)
#   sft-test             SFT adapter on test -> tag agentic-sft_ego4 (1 GPU)
#   sftnr-test           no-request SFT adapter on test -> tag agentic-sft_ego4nr (1 GPU)
source "$(dirname "$0")/_common.sh"
export AGENT_CACHE=$HBF_DATA/rl_cache/agent_cache   # train-side transcripts
TRAIN=configs/rl/agentic_train_ego4.yaml
CFG=configs/rl/agentic_grpo_r5_ego4.yaml
DEV=configs/rl/agentic_dev_r5_ego4.yaml
TEST=configs/rl/agentic_test_v4.yaml
R=hbf.grpo.r5_ego4d
st=${1:-}; shift || true
case "$st" in
  oracle-v1) python -m hbf.labels.oracle_agentic ego4d-states --config configs/rl/agentic_train.yaml $L
          wd -- python -m hbf.labels.oracle_agentic qwen3 --config configs/rl/agentic_train.yaml --beds ego4d $L ;;
  oracle) python -m hbf.labels.oracle_agentic ego4d-seed --config $TRAIN $L
          wd -- python -m hbf.labels.oracle_agentic ego4d-fill --config $TRAIN $L ;;
  build-sft) python -m hbf.labels.oracle_agentic build-sft --config $TRAIN $L
          python -m hbf.sft.sftnr build --config configs/rl/agentic_train_ego4nr.yaml $L ;;
  sft)    v=${1:-ego4}
          if [ "$v" = ego4nr ]; then python -m hbf.sft.sftnr run hbf.sft.sft --config configs/rl/agentic_train_ego4nr.yaml $L
          else python -m hbf.sft.sft --config $TRAIN $L; fi ;;
  split)  python -m $R split ;;
  labels) P=(); [ -z "${1:-}" ] || P=(--part "$1")
          python -m $R labels plan --config $CFG $L
          wd -- python -m $R labels run --config $CFG --adapter "$HBF_CKPT/agentic_train_ego4/sft/vllm" "${P[@]}" $L
          python -m $R labels stats --config $CFG $L ;;
  grpo)   S=(); [ -z "${DRY:-}" ] || S=(--steps 2)
          STALL=3600 wd -- python -m $R grpo --config $CFG $L "${S[@]}" ;;
  dev)    s=$(printf %04d "$1")
          wd -- python -m $R dev --config $DEV --adapter "$HBF_CKPT/agentic_grpo_r5_ego4/step_$s/vllm" --tag "r5ego-dev-s$s" $L ;;
  judge)  unset HBF_FDB_BENCHMARK; jd "$@" ;;
  select) python -m $R select --tags "$@" ;;
  test)   unset AGENT_CACHE
          wd -- python -m hbf.evaluate.eval_agentic run --config $TEST --beds ego4d --adapter "$2" --tag "$1" $L
          wd -- python -m hbf.evaluate.eval_agentic run --config $TEST --beds ego4d --adapter "$2" --tag "$1" $L \
              --prefix-state $FS --lock-requests ;;
  base)   unset AGENT_CACHE
          wd -- python -m hbf.evaluate.eval_firstturn run --config $TEST --tag agentic-baseft --beds ego4d --harness firstturn \
              $L --prefix-state $FS ;;
  sft-test) unset AGENT_CACHE
          wd -- python -m hbf.evaluate.eval_agentic run --config $TEST --beds ego4d --adapter "$HBF_CKPT/agentic_train_ego4/sft/vllm" \
              --tag agentic-sft_ego4 $L ;;
  sftnr-test) unset AGENT_CACHE
          wd -- python -m hbf.sft.sftnr run hbf.evaluate.eval_agentic run --config configs/rl/agentic_test_v4_ego4nr.yaml \
              --beds ego4d --adapter "$HBF_CKPT/agentic_train_ego4nr/sft/vllm" --tag agentic-sft_ego4nr $L ;;
  *) grep '^#  ' "$0" >&2; exit 2 ;;
esac
