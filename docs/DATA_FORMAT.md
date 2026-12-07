# Input data

This repository ships no audio, images, manifests or transcripts. You supply the test beds (and, to train, the training
sets) in the layout below; the configs in `configs/` name every file a run reads, so a config shows exactly which
inputs a run needs (`beds.<bed>.conditions[].manifests`, `beds.<bed>.image_manifests`).

## Layout

```
<repo>/manifests/                 test-bed and training manifests (git-ignored)
    source/                       one record per item, no audio (text, reference, meta)
    conditions/                   one record per (item, speech condition), with audio_path
    images/                       one record per item, with image_path
    voicecmd/                     VoiceCmd synthetic manifests (audio + device state)
$HBF_DATA/                        default <repo>/data (git-ignored)
    audio/ ...                    any layout; manifests hold absolute paths
    images/ ...                   pictures named by image manifests
    images/voicecmd/              renderer assets: app logos, fonts, wallpapers (configs/images/voicecmd_apps.yaml)
    ego4d_frames/<frame_file>     clean Ego4D frames (meta.frame_file of the Ego4D records)
    voicecmd/manifests/           SAP-Cmd real-speech manifests (sapcmd_{train,dev,test}_v1.jsonl, *_images_v1.jsonl)
    agent_cache/                  request-tool transcripts (written by scripts/asr.sh, see below)
    rl_cache/                     train-side transcript caches, FDB dev benchmark (bench/fdb_dev_v1.json)
    rl_oracle/, rl_scores/, fdb_v3_runs/, dryrun/   written by the runs
$HBF_CKPT/                        adapters: <config name>/sft/{peft,vllm}, <config name>/step_XXXX/{peft,vllm}
$FDB_V3_DIR                       Full-Duplex-Bench v3 (fdb_v3_data_released/<example>/input.wav + metadata)
```

## Manifest schema

JSONL, one record per (item, condition). All ten keys are present in every record (`null` where a key does not apply);
source-specific fields go in `meta`. Validate with `python -m hbf.common.schema <file.jsonl> [--check-files]`.

| Key | Type | Rule |
|---|---|---|
| `item_id` | str | stable across conditions |
| `source` | str | `fdb_v3`, `ego4d_cmd`, `voicecmd`, ... |
| `condition` | str | `text`, `original`, `clean_tts`, `vc_typical`, `vc_atypical` |
| `severity` | str / null | `mild` / `moderate` / `severe` iff `vc_atypical` |
| `vc_model` | str / null | tag of the speech generator for `vc_*` conditions (opaque here; the paper's is `catts-exp025`) |
| `audio_path` | str / null | absolute path of the user's request; null iff `text` |
| `text` | str | reference wording of the request |
| `reference` | list / dict | FDB: expected tool calls; Ego4D: target slots; VoiceCmd: reference calls and final state |
| `image_path` | str / null | absolute path (image manifests) |
| `split` | str | `train`, `dev`, `test` |

`(item_id, condition, severity, vc_model)` is unique within a manifest. Condition manifests of one bed share item ids with
its source and image manifests (joined on `item_id`).

`meta` fields read by the code:

* FDB-v3: `example_id` (scenario; the clustering unit of the paired tests), `domain`, `difficulty`, `expected_intent`,
  `turn1_text`, `duration_s`, `state_rollback_details`; image records: `picture_args`, `image_origin`, `image_readability`.
* Ego4D: `video_uid` (clustering unit), `frame_file`, `timestamp_sec`, `object_phrase`, `normalized_object`,
  `normalized_action`, `location_noun`, `condition`, `source_item_id`.
* All beds, optional: `gen_text` (the text the audio was generated from, when it differs from `text`), `v2_audio_path`
  (an earlier audio version, used only by the analysis of changed items), `ref_speaker_id` (voice id; selects the reply
  clips of the unused V / W confirmation tools).
* VoiceCmd: `state_path` (device-state JSON, schema in `hbf/voicecmd/state.py`), `state_sha256`, `device_type`, `os_style`,
  `tools` / `tool_set`, `kind`, `confounds`, `screen` (and `screen2` for two-step items); SAP-Cmd records:
  `command_id` (clustering unit), `real_level` (`clear` / `mild` / `moderate` / `severe`), `sap_transcript` (verbatim
  transcript of the recording, false starts in parentheses; used as what the user said).

## Final test sets of the paper

| Bed | Config | Manifests |
|---|---|---|
| FDB-v3 | `configs/rl/agentic_test_photo_v2_r5_v4.yaml` | `conditions/fdb_v3_vc_typical_catts-exp025_v1`, `..._atypical_mild_..._v3`, `..._moderate_..._v4`, `..._severe_..._v4`; `images/fdb_v3_photo_v2` |
| Ego4D | `configs/rl/agentic_test_v4.yaml` | `conditions/ego4d_cmd_test_vc_{typical,atypical_mild,atypical_moderate,atypical_severe}_catts-exp025_v4`; `source/ego4d_cmd_test_v3`; `images/ego4d_cmd_test_v3` |
| VoiceCmd synthetic | `configs/rl/voicecmd_test_syn_v1.yaml` | `voicecmd/voicecmd_syn_test_vc_*_v1`; `images/voicecmd_syn_test_v3` |
| SAP-Cmd (real) | `configs/rl/voicecmd_test_sap_v1.yaml` | `$HBF_DATA/voicecmd/manifests/sapcmd_test_v1`, `sapcmd_test_images_v1` |

Dev and train manifests are named in the dev / train / GRPO configs in the same way.

## Request-tool transcripts (`agent_cache/`)

`scripts/asr.sh` fills `$HBF_DATA/agent_cache/` (or `$AGENT_CACHE` when set):

* `vad_spans.jsonl`: the speech span of each audio file (Silero VAD);
* `asr/<recognizer>.jsonl`: one transcript per (audio file, span) for `parakeet-sapc-soup` (the A tool, ASR-Dys),
  `parakeet-sapc12-syn`, `parakeet-unified-en` and `whisper-large-v3` (the K tool's four hypotheses).

Rows are keyed by the real audio path, so caches built for one copy of the audio do not carry over to another path.
The corrected-transcript baseline adds `asr/lit-*.jsonl` (`scripts/corrected.sh`).

## Notes

* Speech generation is not part of this repository. Any generator can produce the `vc_*` conditions as long as the
  manifests follow the schema; the paper's numbers hold only for the paper's audio.
* The FDB dev benchmark (`rl_cache/bench/fdb_dev_v1.json`) is built from `manifests/source/fdb_dev_v1.jsonl` by
  `python -m hbf.evaluate.dev_r5 bench` (done automatically by `scripts/fdb.sh judge-dev`).
* `hbf/voicecmd/scenarios.py` keeps the synthetic VoiceCmd splits disjoint from real commands when the optional files
  `$HBF_DATA/voicecmd/sap/sapcmd_references.jsonl` (reference calls of the real commands) and `sapcmd_prompts.jsonl`
  (their prompt texts) exist; without them no values are blocked.
* Ego4D training commands (`scripts/trainsets.sh ego4d`, config `configs/data/ego4d_cmd_v1.yaml`) start from a table of
  candidate Ego4D moments, `$HBF_DATA/prompt_outputs/condition_assignments.csv`, one row per item with columns
  `item_id, video_uid, condition` (A vision required, B vision redundant, E distractor trap, F under-determined, C/D
  non-visual), `narration, normalized_action, normalized_object, verb_class, object_surface, location_noun, env_class,
  attr_color, frame_bbox, fho_context_nouns, fho_obj_area_frac, visibility_score, candidate_score, degradation_span`,
  and clean frames in `$HBF_DATA/prompt_outputs/frames/<item_id>.jpg`. Building that table from Ego4D annotations is not
  part of this repository.
* Generator validation rows (`$HBF_DATA/asr/generation*/validation_rows_*.jsonl`) are optional inputs of
  `hbf.zeroshot.fdb_sweep` (failure flags per generated clip); without them those columns are empty.

## Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `HBF_DATA`, `HBF_CKPT`, `FDB_V3_DIR` | everything | data root, adapter root, Full-Duplex-Bench v3 (README) |
| `AGENT_CACHE` | runners, labels | transcript cache to read instead of `$HBF_DATA/agent_cache` (train-side caches) |
| `HBF_FDB_BENCHMARK` | FDB judge | benchmark JSON to judge against (the FDB dev set; unset = the released FDB-v3 test) |
| `HBF_FDB_SCORE` | `eval_agentic` | FDB scoring view: `dn` (default; calls without None-valued arguments) or `""` (raw) |
| `HBF_LLM_BASE_URL`, `HBF_LLM_API_KEY`, `HBF_LLM_MODEL` | hosted-API steps | OpenAI-compatible endpoint (README) |
| `LLM_API_KEY`, `LLM_DROP_PARAMS`, `LLM_USAGE_LOG`, `LLM_BUDGET_USD`, `LLM_HARD_STOP_USD` | `hbf/common/api_client.py` | client settings, usage log, soft / hard spend limits (module docstring) |
| `R5EGO_BASE_URL` | `hbf.grpo.r5_ego4d` | optional remote OpenAI-compatible server for Ego4D labels / dev |
| `SAP_HYPO5_REPO` | corrected-transcript baseline | SAP-Hypo5 clone (default `third_party/SAP-Hypo5`) |
| `AGENT_TIERS`, `AGENT_MAX_TAUS` | `hbf/envs` analyses | legacy tier version (`v2` / `v3`) and threshold-grid size of the threshold policy |
