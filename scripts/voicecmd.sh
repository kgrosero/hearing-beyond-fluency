#!/bin/bash
# VoiceCmd bed (phone / desktop voice control; synthetic test "vsyn" and real dysarthric commands "vsap").
# Paper policy: GRPO step 20 (tags vcmd-test-v3g20 / vcmd-sap-v3g20). Graded by rules (no judge). DRY=1 = 20 items.
#   build-sft            rule-based SFT set, and the no-request SFT set (baseline) (CPU)
#   sft [sft|sftnr]      LoRA SFT (1 GPU) -> $HBF_CKPT/voicecmd_sft_v1/sft or voicecmd_sft_nr_v1/sft
#   labels [k/n]         counterfactual labels of the SFT adapter on the planned GRPO tasks (1 GPU per part)
#   grpo                 GRPO (2 GPUs; exit 75 = stalled, rerun to resume)
#   dev <step>           synthetic and real dev episodes of step <step> -> vcmd-dev-v3g<step>, vcmd-devsap-v3g<step> (1 GPU)
#   select <tags...>     pre-registered checkpoint selection on dev (CPU)
#   test <name> <adapter dir|->   synthetic + real test, free menu + the 8 fixed policies -> vcmd-{test,sap}-<name>;
#                        "-" = the untrained base model (fixed policies through the first-turn harness)
#   sftnr-test           no-request SFT adapter on both tests -> vcmd-{test,sap}-sftnr
#   table <tags...>      accuracy / requests table (CPU)
source "$(dirname "$0")/_common.sh"
SFTCFG=configs/rl/voicecmd_sft_v1.yaml
GCFG=configs/rl/voicecmd_grpo_r5_v3.yaml
V="python -m hbf.common.vcmd"          # runs a module with the VoiceCmd bed installed
E="python -m hbf.evaluate.eval_voicecmd"
both() {  # <name> <adapter|-> : free menu + fixed policies on the synthetic and the real test
  for pair in "test:configs/rl/voicecmd_test_syn_v1.yaml" "sap:configs/rl/voicecmd_test_sap_v1.yaml"; do
      set="${pair%%:*}"; cfg="${pair#*:}"; A=(); F=(--firstturn)
      [ "$2" = "-" ] || { A=(--adapter "$2"); F=(--adapter "$2"); }
      [ "$2" = "-" ] || wd -- $E run --config $cfg --tag "vcmd-$set-$1" "${A[@]}" $L
      wd -- $E run --config $cfg --tag "vcmd-$set-$1" "${F[@]}" $L --prefix-state $FS --lock-requests
  done; }
st=${1:-}; shift || true
case "$st" in
  build-sft) python -m hbf.labels.voicecmd_prep sft --config $SFTCFG $L
          python -m hbf.sft.sftnr build --config configs/rl/voicecmd_sft_nr_v1.yaml $L ;;
  sft)    if [ "${1:-sft}" = sftnr ]; then python -m hbf.sft.sftnr run hbf.sft.sft --config configs/rl/voicecmd_sft_nr_v1.yaml $L
          else $V hbf.sft.sft --config $SFTCFG $L; fi ;;
  labels) P=(); [ -z "${1:-}" ] || P=(--part "$1")
          $V hbf.labels.cf_labels plan --config $GCFG $L
          wd -- $V hbf.labels.cf_labels run --config $GCFG --adapter "$HBF_CKPT/voicecmd_sft_v1/sft/vllm" "${P[@]}" $L
          $V hbf.labels.cf_labels stats --config $GCFG $L ;;
  grpo)   S=(); [ -z "${DRY:-}" ] || S=(--steps 2)
          STALL=3600 wd -- $V hbf.grpo.grpo_r5 --config $GCFG $L "${S[@]}" ;;
  dev)    s=$(printf %04d "$1"); A=(--adapter "$HBF_CKPT/voicecmd_grpo_r5_v3/step_$s/vllm")
          wd -- $E run --config configs/rl/voicecmd_dev_v1.yaml "${A[@]}" --tag "vcmd-dev-v3g$1" $L
          wd -- $E run --config configs/rl/voicecmd_dev_sap_v1.yaml "${A[@]}" --tag "vcmd-devsap-v3g$1" $L ;;
  select) $E select --tags "$@" ${DRY:+--dry} ;;
  test)   both "$1" "$2" ;;
  sftnr-test) for pair in "test:configs/rl/voicecmd_test_syn_nr_v1.yaml" "sap:configs/rl/voicecmd_test_sap_nr_v1.yaml"; do
              wd -- python -m hbf.sft.sftnr run hbf.evaluate.eval_voicecmd run --config "${pair#*:}" \
                  --adapter "$HBF_CKPT/voicecmd_sft_nr_v1/sft/vllm" --tag "vcmd-${pair%%:*}-sftnr" $L
          done ;;
  table)  $E table --tags "$@" ${DRY:+--dry} ;;
  *) grep '^#  ' "$0" >&2; exit 2 ;;
esac
