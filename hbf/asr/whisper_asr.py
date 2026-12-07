"""Whisper-large-v3 transcription (transformers pipeline, greedy, English), used by the FDB-v3 ASR
pass and by the Whisper cascade. Audio is downmixed and resampled to 16 kHz first.

    python -m hbf.asr.whisper_asr --manifest manifests/source/fdb_v3_v1.jsonl \
        --condition original --out $DATA_DIR/asr/fdb_v3_whisper-large-v3.jsonl [--word-timestamps] [--limit 20]

Output rows: {item_id, condition, severity, vc_model, audio_path, asr_text, asr_chunks?}; append-only,
items already present are skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hbf.common.schema import read_manifest
from hbf.common.io_utils import load_audio_16k, read_jsonl, row_key

MODEL = "openai/whisper-large-v3"


class WhisperASR:
    def __init__(self, model: str = MODEL, device: str = "cuda:0", batch_size: int = 8):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
        self.processor = AutoProcessor.from_pretrained(model)
        m = AutoModelForSpeechSeq2Seq.from_pretrained(model, dtype=torch.float16).to(device)
        self.pipe = pipeline("automatic-speech-recognition", model=m, tokenizer=self.processor.tokenizer,
                             feature_extractor=self.processor.feature_extractor, device=device,
                             dtype=torch.float16)
        self.batch_size = batch_size

    def normalize(self, text: str) -> str:
        """Whisper's EnglishTextNormalizer (what Whisper WER numbers are reported with)."""
        return self.processor.tokenizer.normalize(text)

    def __call__(self, wavs: list, word_timestamps: bool = False) -> list[dict]:
        inputs = [{"raw": w, "sampling_rate": 16000} for w in wavs]
        kw = dict(batch_size=self.batch_size, chunk_length_s=30,
                  generate_kwargs={"language": "en", "task": "transcribe", "num_beams": 1, "do_sample": False})
        if word_timestamps:
            kw["return_timestamps"] = "word"
        outs = self.pipe(inputs, **kw)
        res = []
        for o in outs:
            r = {"asr_text": o["text"].strip()}
            if word_timestamps:
                r["asr_chunks"] = [{"text": c["text"], "timestamp": list(c["timestamp"])} for c in o.get("chunks", [])]
            res.append(r)
        return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--condition", default="original")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--word-timestamps", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)

    recs = [r for r in read_manifest(args.manifest) if r["condition"] == args.condition and r["audio_path"]]
    if args.limit:
        recs = recs[: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {row_key(r) for r in read_jsonl(out)}
    recs = [r for r in recs if row_key(r) not in done]
    print(f"{len(recs)} items to transcribe -> {out}", flush=True)
    if not recs:
        return 0
    asr = WhisperASR(batch_size=args.batch_size)
    step = 32
    for i in range(0, len(recs), step):
        chunk = recs[i:i + step]
        hyps = asr([load_audio_16k(r["audio_path"]) for r in chunk], word_timestamps=args.word_timestamps)
        with open(out, "a", encoding="utf-8") as f:
            for r, h in zip(chunk, hyps):
                row = {k: r[k] for k in ("item_id", "condition", "severity", "vc_model", "audio_path")}
                row.update(model=MODEL, **h)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {min(i + step, len(recs))}/{len(recs)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
