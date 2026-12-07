# Paper runs: configs, tags and commands

Tags name the result folders (`results/raw/rl-<tag>/`); fixed request policies of a run are `<tag>-fx<STATE>`
(`none`, `A` = transcript, `I` = picture, `AI` = both, `K`, ...). The analysis scripts read the tags below.

## Zero-shot

| Paper | Config(s) | Tags / outputs | Command |
|---|---|---|---|
| Table `tab:sweep-fdb` (FDB-v3 by condition) | `configs/eval/fdb_v3/<model>_{original,vc_typical_catts-exp025_wf,vc_atypical-<tier>_catts-exp025_v3_wf}.yaml`, models `qwen2.5-omni-7b`, `qwen3-omni-30b-a3b-instruct`, `cascade-whisper-qwen3.8-27b` | `$HBF_DATA/fdb_v3_runs/<run>`, `results/fdb_v3/<run>` | `scripts/zeroshot.sh fdb-sweep <model>`, `fdb-score <run> <provider>`, `fdb-table` |
| Table `tab:sweep-beds` (Ego4D, VoiceCmd by tier) | `agentic_test_q3_v4`, `zs_q3_vsyn_v2`, `zs_q3_vsap_v1`, `zs_casc_{ego4d,vsyn,vsap}_v1`, base: see below | `agentic-q3-fxnone`, `zs-q3-{vsyn,vsap}-fxnone`, `zs-casc-*-fxnone`, `agentic-baseft-fxnone`, `vcmd-{test,sap}-base-fxnone` | `scripts/zeroshot.sh q3 <bed>`, `casc <bed>` |
| Table `tab:policy`, zero-shot rows | `agentic_test_photo_v2_q3_v4` (FDB), `agentic_test_q3_v4` (Ego4D), `zs_q3_*`, `agentic_test_photo_v2_casc2_v4`, `zs_casc_*` | `agentic-q3`, `agentic-q3-fxAI`, `zs-q3-<bed>[-fxAI]`, `agentic-casc-fxAI`, `zs-casc-<bed>-fxAI` | `scripts/zeroshot.sh q3 <bed>`, `casc <bed>`, `casc-fdb` |

## Trained policies (Qwen2.5-Omni-7B + LoRA)

| Bed | SFT config → adapter | GRPO config → selected checkpoint | Test config | Test tag |
|---|---|---|---|---|
| FDB-v3 | `agentic_train_v3c` → `agentic_train_v3c/sft` | `agentic_grpo_r5_fdbsft` → `step_0060` | `agentic_test_photo_v2_r5_v4` | `r5test-fdbsft_s60` |
| Ego4D | `agentic_train_ego4` → `agentic_train_ego4/sft` | `agentic_grpo_r5_ego4` → `step_0020` | `agentic_test_v4` | `agentic-grpo_r5ego4` |
| VoiceCmd | `voicecmd_sft_v1` → `voicecmd_sft_v1/sft` | `voicecmd_grpo_r5_v3` → `step_0020` | `voicecmd_test_syn_v1`, `voicecmd_test_sap_v1` | `vcmd-test-v3g20`, `vcmd-sap-v3g20` |

SFT sets: `build-sft` rebuilds the Ego4D (9,797 trajectories) and VoiceCmd (6,000) sets of the paper exactly. The FDB-v3
set of the paper (3,558 trajectories) was built before the train reward started failing invented arguments; rebuilt with
the released reward it has 3,389 trajectories, all of them in the paper's set (the other 169 are runs the released reward
marks wrong). The FDB adapters of the paper were trained on the 3,558-trajectory set.

Checkpoints are chosen on dev with the pre-registered rules (highest pooled atypical dev accuracy; within 1 point, the
fewest requests / lowest price; then the earlier step): FDB `scripts/fdb.sh select` (`configs/rl/agentic_dev_r5.yaml`),
Ego4D `scripts/ego4d.sh select` (`agentic_dev_r5_ego4.yaml`, dev = held-out train videos in `configs/rl/ego4d_dev_r5.json`),
VoiceCmd `scripts/voicecmd.sh select` (`voicecmd_dev_v1.yaml`, `voicecmd_dev_sap_v1.yaml`).

## Baselines and other rows

| Row | Config | Tag | Command |
|---|---|---|---|
| Base model, fixed requests (`tab:picture`, `tab:policy`) | `agentic_test_photo_v2nm_v4` (FDB), `agentic_test_v4` (Ego4D), `voicecmd_test_{syn,sap}_v1` | `agentic-baseft-fx*`, `vcmd-{test,sap}-base-fx*` | `scripts/fdb.sh base`, `scripts/ego4d.sh base`, `scripts/voicecmd.sh test base -` |
| SFT policy | as above | `agentic-sft_v3c`, `agentic-sft_ego4`, `vcmd-{test,sap}-sft` | `scripts/fdb.sh sft-test v3c`, `scripts/ego4d.sh sft-test`, `scripts/voicecmd.sh test sft <sft adapter>` |
| SFT without request turns | `agentic_train_v3nr` / `agentic_test_photo_v2nr_v4`, `agentic_train_ego4nr` / `agentic_test_v4_ego4nr`, `voicecmd_sft_nr_v1` / `voicecmd_test_{syn,sap}_nr_v1` | `agentic-sft_v3nr`, `agentic-sft_ego4nr`, `vcmd-{test,sap}-sftnr` | `scripts/fdb.sh sft v3nr` + `sft-test v3nr`, `scripts/ego4d.sh sft ego4nr` + `sftnr-test`, `scripts/voicecmd.sh sft sftnr` + `sftnr-test` |
| Trained, always picture / always TI | the GRPO test runs | `<test tag>-fxI`, `<test tag>-fxAI` | written by the `test` stages |
| Corrected transcript as the A tool (`tab:policy`, last row) | `lit_polAh2t_{fdb,ego4d,vsyn,vsap}_v1` | `lit-polAh2t-fdb-fdbsft_s60`, `lit-polAh2t-ego4d-grpo_r5ego4`, `lit-polAh2t-{vsyn,vsap}-v3g20` | `scripts/corrected.sh nbest`, `h2t`, `policy <bed> <tag> <adapter>` |

## Tables and figure

`scripts/analysis.sh` runs, from the rows above:

* `analysis/policy_table_merged.py`: `tab:policy` and `tab:picture` cells with clustered paired tests;
* `analysis/sig_marks.py`: significance marks (p < .05; scenario / video / command-clustered sign-flip test);
* `analysis/sweep_mcnemar_vs_reference.py`: `tab:sweep-beds` with exact McNemar tests against the typical level;
* `analysis/q3_menu_request_mix.py`: the Qwen3-Omni prompted-menu request mix;
* `analysis/lit_compare.py`: corrected-transcript rows and transcript WER;
* `analysis/cost_curve.py --row --no-lit`: `fig:cost`;
* `analysis/failure_analysis.py`: the failure analysis (argument types, outcomes, qualitative candidates).

Training settings (`tab:hparams`) are the values in the SFT / GRPO configs listed above.
