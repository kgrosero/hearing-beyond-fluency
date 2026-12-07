"""ASR caches (speech span + transcripts) for the VoiceCmd audio: the voice agent's caches (hbf.envs.request_tools.SpanCache /
ASRCache, $DATA_DIR/agent_cache), filled with the same recognisers and decoding as hbf.asr.transcripts, on GPU or CPU.

    python -m hbf.asr.voicecmd_asr --asr parakeet-sapc-soup parakeet-sapc12-syn parakeet-unified-en whisper-large-v3 \
        --manifests $DATA_DIR/voicecmd/manifests/sapcmd_test_v1.jsonl [--device cpu] [--shard k/n] [--threads 8] \
        [--limit 20] [--wer-out <json>]

Spans: real recordings (condition `original`, SAP-Cmd) = the Silero-VAD speech region (hbf.envs.fdb_offline.vad_span),
renders = the whole file, exactly as hbf.asr.transcripts. Whisper on CPU runs in float32 (hbf.asr.transcripts's WhisperASR is
float16, GPU only); same greedy English decoding. Each process appends to its own part files when AGENT_CACHE_PART is
set (here: vcmd<k> per shard; readers read all parts), so parallel shards and other agents' ASR jobs never write the
same file. Records already in the cache are skipped (resumable).
"""
from __future__ import annotations

import argparse
import json
import os

from hbf.asr.transcripts import ASR_MODELS, load_asr, records
from hbf.common.io_utils import load_audio_16k, now


class WhisperCPU:
    def __init__(self, threads: int):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
        torch.set_num_threads(threads)
        hf = ASR_MODELS["whisper-large-v3"]
        self.processor = AutoProcessor.from_pretrained(hf)
        m = AutoModelForSpeechSeq2Seq.from_pretrained(hf, dtype=torch.float32)
        self.pipe = pipeline("automatic-speech-recognition", model=m, tokenizer=self.processor.tokenizer,
                             feature_extractor=self.processor.feature_extractor, device="cpu", dtype=torch.float32)

    def __call__(self, wavs):
        outs = self.pipe([{"raw": w, "sampling_rate": 16000} for w in wavs], batch_size=4, chunk_length_s=30,
                         generate_kwargs={"language": "en", "task": "transcribe", "num_beams": 1, "do_sample": False})
        return [o["text"].strip() for o in outs]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", nargs="+", required=True, choices=list(ASR_MODELS))
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", default=None, help="k/n: this process's share of the audio files")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--wer-out", default=None)
    args = ap.parse_args(argv)
    from hbf.common.io_utils import DATA_DIR
    mans = [m.replace("$DATA_DIR", str(DATA_DIR)) for m in args.manifests]
    recs = records(mans, False, args.limit)
    recs = list({r["audio_path"]: r for r in recs}.values())
    recs.sort(key=lambda r: r["audio_path"])
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        recs = recs[k::n]
        os.environ.setdefault("AGENT_CACHE_PART", f"vcmd{k}")
    if args.device == "cpu":
        import torch
        torch.set_num_threads(args.threads)
    # import after AGENT_CACHE_PART is set (the part file name is fixed when a cache object is made)
    from hbf.envs.request_tools import ASRCache, SpanCache
    from hbf.envs.fdb_offline import cut, vad_span
    print(f"{len(recs)} audio files (part {os.environ.get('AGENT_CACHE_PART')})", flush=True)
    spans = SpanCache()
    for i, r in enumerate(recs):
        if spans.get(r["audio_path"]) is None:
            wav = load_audio_16k(r["audio_path"])
            spans.add(r["audio_path"], vad_span(wav)[0] if r["condition"] == "original" else (0.0, len(wav) / 16000))
        if i % 500 == 0:
            print(f"  vad {i}/{len(recs)}", flush=True)
    for name in args.asr:
        cache = ASRCache(name)
        need = [r for r in recs if cache.get(r["audio_path"]) is None]
        print(f"[{name}] {len(need)} to transcribe", flush=True)
        if not need:
            continue
        asr = WhisperCPU(args.threads) if (name == "whisper-large-v3" and args.device == "cpu") \
            else load_asr(name, args.device)
        for i in range(0, len(need), 16):
            chunk = need[i:i + 16]
            wavs = [cut(load_audio_16k(r["audio_path"]), spans.get(r["audio_path"])) for r in chunk]
            texts = asr(wavs)
            cache.add_many([{"audio_path": r["audio_path"], "span": list(spans.get(r["audio_path"])), "text": t,
                             "item_id": r["item_id"], "manifest": r["_manifest"], "asr": name,
                             "hf_id": ASR_MODELS[name], "timestamp": now()} for r, t in zip(chunk, texts)])
            print(f"  [{name}] {min(i + 16, len(need))}/{len(need)}", flush=True)
        del asr
        import gc
        gc.collect()
    if args.wer_out:
        import re

        import jiwer

        def _n(x):
            return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", (x or "").lower())).strip()

        def wer(ref, hyp):
            r = _n(ref)
            return float("nan") if not r else jiwer.wer(r, _n(hyp) or "<empty>")

        def said_text(r):
            m = r.get("meta") or {}
            return m.get("sap_transcript") or m.get("gen_text") or r["text"]
        out = {"computed_at": now(), "reference": "what the user said (SAP transcript / render text)",
               "metric": "WER (lowercase, punctuation removed; numbers as written), capped at 1 per item", "by": {}}
        for name in args.asr:
            cache = ASRCache(name)
            by = {}
            for r in recs:
                lvl = (r.get("meta") or {}).get("real_level") or r.get("severity") or r["condition"]
                h = cache.get(r["audio_path"])
                if h is None:
                    continue
                w = wer(said_text(r), h)
                by.setdefault(lvl, []).append(1.0 if w != w else min(1.0, w))
            out["by"][name] = {k: {"n": len(v), "wer": round(100 * sum(v) / len(v), 1)} for k, v in sorted(by.items())}
        os.makedirs(os.path.dirname(os.path.abspath(args.wer_out)), exist_ok=True)
        json.dump(out, open(args.wer_out, "w"), indent=1)
        print(json.dumps(out["by"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
