# Hearing Beyond Fluency: Teaching Voice Agents When to Ask for Visual Cues under Atypical Speech

![Hearing Beyond Fluency: a voice agent that, when uncertain about atypical speech, requests a transcript from a dysarthric-speech recognizer (ASR-Dys) or a picture of the scene before acting](docs/figures/overview.png)

Code for the zero-shot evaluation, supervised fine-tuning (SFT) and group relative policy optimization (GRPO) experiments of
the paper. A speech LLM (Qwen2.5-Omni-7B) acts as a tool-calling voice agent on three test beds and learns, under per-request
prices, when to ask for

* **A**: a transcript from an ASR model trained on dysarthric speech (ASR-Dys), and
* **I**: a picture of the relevant document, scene or screen,

before it calls the task's tools. A third request, **K** ("did you say ...?" over four recognizers), is part of the menu.

| Test bed | Task | Picture |
|---|---|---|
| **FDB-v3** | tool calling on Full-Duplex-Bench v3 scenarios (12 mock APIs) | photo of the document the user refers to |
| **Ego4D** | grounded commands about objects in egocentric video | the video frame |
| **VoiceCmd** | phone / desktop voice control (31 tools, device-state simulator) | screenshot of the device; synthetic speech and real dysarthric commands (SAP-Cmd) |

## What is in this repository

| Path | Contents |
|---|---|
| `hbf/envs/` | test-bed environments, request tools, FDB-v3 offline runner, Ego4D runner |
| `hbf/voicecmd/` | VoiceCmd device-state schema, simulator, grader, scenario generator |
| `hbf/asr/` | transcripts of the request tools (four recognizers) |
| `hbf/zeroshot/` | zero-shot FDB-v3 sweep tables |
| `hbf/labels/` | fixed-state oracle runs, SFT sets, counterfactual labels for GRPO |
| `hbf/sft/` | LoRA SFT (and the no-request SFT baseline) |
| `hbf/grpo/` | GRPO trainer, rollouts, rewards |
| `hbf/evaluate/` | test / dev evaluation, judge scoring, dev-set checkpoint selection, corrected-transcript baselines |
| `hbf/trainsets/` | generation of the text side of the training samples (scenarios, commands, tool calls) |
| `hbf/render/` | VoiceCmd screenshot renderer |
| `analysis/` | paper tables, significance tests and the accuracy-vs-requests figure |
| `configs/` | the configs of the paper runs (`docs/PAPER_RUNS.md` maps them to the paper) |
| `scripts/` | stage launchers (`fdb.sh`, `ego4d.sh`, `voicecmd.sh`, `zeroshot.sh`, ...) and a Slurm wrapper |

**Not included.** Speech generation (the atypical and control speech of the test beds and training sets was synthesized
by voice cloning; that pipeline is not released), dataset download and preparation, audio, images, manifests, model
checkpoints and results. Every step here starts from test-bed manifests and audio that you supply
(`docs/DATA_FORMAT.md`). The training-sample generators produce text, tool calls, device states and screenshots only.

## Setup

```bash
conda create -p ./envs/hbf python=3.12 && conda activate ./envs/hbf
pip install -r requirements.txt
playwright install chromium                     # only for the VoiceCmd screenshot renderer

# Full-Duplex-Bench (official evaluator and mock APIs; used read-only, never copied)
git clone https://github.com/DanielLin94144/Full-Duplex-Bench third_party/Full-Duplex-Bench
# optional, corrected-transcript baseline: the released SAP-Hypo5 corrector code
git clone https://github.com/xiuwenz2/SAP-Hypo5 third_party/SAP-Hypo5
```

Environment variables (defaults in brackets):

| Variable | Meaning |
|---|---|
| `HBF_DATA` [`./data`] | audio, images, Ego4D frames, ASR caches, run outputs |
| `HBF_CKPT` [`./checkpoints`] | SFT / GRPO adapters (`init_adapter` in the configs is relative to it) |
| `FDB_V3_DIR` [`./third_party/Full-Duplex-Bench/v3`] | Full-Duplex-Bench v3 |
| `HBF_LLM_BASE_URL`, `HBF_LLM_API_KEY`, `HBF_LLM_MODEL` | optional hosted OpenAI-compatible API (cascade baseline, VoiceCmd text generation); keep keys in an untracked `.env` |

Models are served locally with vLLM inside each job: Qwen2.5-Omni-7B (policy), Qwen3-Omni-30B-A3B-Instruct and
Whisper-large-v3 → Qwen3.8-27B (zero-shot systems), gpt-oss-120b (judge for FDB-v3 and Ego4D; VoiceCmd is graded by
rules). Prefetch the weights into your Hugging Face cache before running GPU jobs.

## Running

Every launcher prints its stages when called without arguments. `DRY=1` runs any stage on 20 items with outputs under
the dry-run trees; do this first. On Slurm, wrap a stage with `scripts/slurm_gpu.sbatch` and request the GPUs noted in the
launcher (1 GPU for SFT and evaluation, 2 for GRPO and for the gpt-oss-120b judge; L40S-class 48 GB GPUs were used).

```bash
# 0. transcripts of the request tools for your manifests
scripts/asr.sh agentic manifests/conditions/fdb_v3_vc_atypical_*_v*.jsonl ...

# 1. zero-shot (Tables 1-2 and the zero-shot rows of Table 3)
scripts/zeroshot.sh fdb-sweep qwen3-omni-30b-a3b-instruct
scripts/zeroshot.sh fdb-score <run> <provider>  &&  scripts/zeroshot.sh fdb-table
scripts/zeroshot.sh q3 ego4d;  scripts/zeroshot.sh casc vsap;  scripts/zeroshot.sh judge agentic-q3 ...

# 2. SFT  (FDB shown; ego4d.sh and voicecmd.sh have the same stages)
scripts/fdb.sh oracle-v1 && scripts/fdb.sh oracle && scripts/fdb.sh build-sft && scripts/fdb.sh sft v3c

# 3. GRPO with counterfactual labels, dev selection, test
scripts/fdb.sh labels && scripts/fdb.sh grpo
for s in 20 40 60; do scripts/fdb.sh dev $s; done
scripts/fdb.sh judge-dev r5dev-fdbsft_s20 r5dev-fdbsft_s40 r5dev-fdbsft_s60
scripts/fdb.sh select r5dev-fdbsft_s20 r5dev-fdbsft_s40 r5dev-fdbsft_s60
scripts/fdb.sh test fdbsft_s60 $HBF_CKPT/agentic_grpo_r5_fdbsft/step_0060/vllm && scripts/fdb.sh judge-test r5test-fdbsft_s60 ...

# 4. baselines: base model with fixed request policies, SFT without requests, corrected transcripts
scripts/fdb.sh base;  scripts/ego4d.sh sftnr-test;  scripts/corrected.sh policy vsap lit-polAh2t-vsap-v3g20 <adapter>

# 5. tables and figure
scripts/analysis.sh
```

Results: per-episode rows in `results/raw/rl-<tag>/` and judge verdicts in `$HBF_DATA/rl_scores/`; tables and figures
in `results/`. Runs are append-only and resumable (items already present are skipped). Fixed request policies of a tag
`<tag>` are written as `<tag>-fx<STATE>`, e.g. `r5test-fdbsft_s60-fxAI` = always transcript + picture.

## License

MIT (see `LICENSE`). The license covers this code only. Full-Duplex-Bench, Ego4D, the Speech Accessibility Project data
and all models keep their own licenses and terms of use.

## Citation

```bibtex
@misc{rosero2026hearing,
  title  = {Hearing Beyond Fluency: Teaching Voice Agents When to Ask for Visual Cues under Atypical Speech},
  author = {Rosero, Karen and Gaytan-Villarreal, Daniel},
  year   = {2026},
  url    = {https://github.com/kgrosero/hearing-beyond-fluency}
}
```
