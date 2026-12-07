"""Fill the voice agent's caches: speech spans (Silero VAD for real recordings, the whole file for
generated renders) and ASR transcripts of that span, for
every audio file the agent can hear (take 1 and the repeat takes), with one or more ASR models.
Also scores each ASR model against the manifest text (WER and insertion-free (S+D)/N).

    python -m hbf.asr.transcripts --asr whisper-large-v3 parakeet-sapc-soup \
        --manifests manifests/conditions/fdb_v3_vc_atypical_severe_catts-exp025_v2.jsonl ... \
        [--takes] [--limit 20] [--wer-out results/raw/agent-asr/asr_wer.json]

ASR models (name -> HF id; all greedy, English):
  whisper-large-v3            openai/whisper-large-v3 via hbf.asr.whisper_asr (the cascade's ASR)
  parakeet-sapc-soup          dys-asr/parakeet-rnnt-0.6b-all-syn-chunk-cutout-soup
  parakeet-sapc12-syn         dys-asr/parakeet-rnnt-0.6b-sapc12-syn
The parakeet checkpoints are open SAPC (Speech Accessibility Project Challenge) models trained on
the SAPC1/SAPC2 train (+ SAPC1 dev for "all") splits and synthetic speech.
Cache: $DATA_DIR/agent_cache/{vad_spans.jsonl, asr/<name>.jsonl} (append-only, keyed by real path).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hbf.envs.request_tools import ASRCache, SpanCache, take_manifests
from hbf.common.schema import read_manifest
from hbf.common.io_utils import REPO, load_audio_16k, now

ASR_MODELS = {
    "whisper-large-v3": "openai/whisper-large-v3",
    "parakeet-sapc-soup": "dys-asr/parakeet-rnnt-0.6b-all-syn-chunk-cutout-soup",
    "parakeet-sapc12-syn": "dys-asr/parakeet-rnnt-0.6b-sapc12-syn",
    # typical-ASR control (T): the SAPC soup's declared base_model, a transformers conversion of
    # nvidia/parakeet-unified-en-0.6b (typical speech only; same 128-mel FastConformer-RNNT as the soup)
    "parakeet-unified-en": "extraordinarylab/parakeet-unified-en-0.6b",
}


class ParakeetASR:
    def __init__(self, hf_id: str, device: str = "cuda:0"):
        import torch
        from transformers import AutoProcessor, ParakeetForRNNT
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(hf_id)
        self.model = ParakeetForRNNT.from_pretrained(hf_id).to(device).eval()
        self.device = device

    def __call__(self, wavs: list) -> list[str]:
        out = []
        for w in wavs:  # the card's greedy generate() path, one utterance at a time
            inputs = self.processor(w, sampling_rate=16000, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                gen = self.model.generate(**inputs)
            seqs = gen.sequences if hasattr(gen, "sequences") else gen
            out.append(self.processor.batch_decode(seqs, skip_special_tokens=True)[0].strip())
        return out


def load_asr(name: str, device: str = "cuda:0"):
    if name == "whisper-large-v3":
        from hbf.asr.whisper_asr import WhisperASR
        w = WhisperASR(device=device, batch_size=8)
        return lambda wavs: [h["asr_text"] for h in w(wavs)]
    return ParakeetASR(ASR_MODELS[name], device=device)


def records(manifests: list[str], takes: bool, limit: int | None) -> list[dict]:
    recs = []
    for m in manifests:
        paths = [REPO / m] + (list(take_manifests(m).values()) if takes else [])
        for p in paths:
            rs = [dict(r, _manifest=p.name) for r in read_manifest(p) if r.get("audio_path")]
            rs.sort(key=lambda r: r["item_id"])
            recs += rs[:limit] if limit else rs
    return recs


def wer_stats(pairs: list[tuple[str, str]], normalize) -> dict:
    import jiwer
    refs, hyps = [], []
    for ref, hyp in pairs:
        r, h = normalize(ref), normalize(hyp)
        if r.strip():
            refs.append(r)
            hyps.append(h if h.strip() else "<empty>")
    o = jiwer.process_words(refs, hyps)
    n = o.hits + o.substitutions + o.deletions
    return {"n_utts": len(refs), "n_words": n, "wer": round(100 * (o.substitutions + o.deletions + o.insertions) / n, 2),
            "err_sd": round(100 * (o.substitutions + o.deletions) / n, 2)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", nargs="+", required=True, choices=list(ASR_MODELS))
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--takes", action="store_true", help="also the *_take{2,3}.jsonl next to each manifest")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--wer-out", default=None)
    ap.add_argument("--device", default="cuda:0", help="cpu works for parakeet (CPU jobs)")
    args = ap.parse_args(argv)

    recs = records(args.manifests, args.takes, args.limit)
    print(f"{len(recs)} audio records", flush=True)
    spans = SpanCache()
    from hbf.envs.fdb_offline import cut, vad_span
    for i, r in enumerate(recs):
        if spans.get(r["audio_path"]) is None:
            wav = load_audio_16k(r["audio_path"])
            # Real FDB-v3 recordings carry 12-40 s of trailing silence: keep the evaluation harness's
            # Silero-VAD speech region. Generated renders hold only the utterance, and Silero misses
            # much of the moderate/severe synthetic speech (span < 50 % of the file for 15 moderate and
            # 29 severe v2 items), so they are used whole.
            spans.add(r["audio_path"], vad_span(wav)[0] if r["condition"] == "original" else (0.0, len(wav) / 16000))
        if i % 200 == 0:
            print(f"  vad {i}/{len(recs)}", flush=True)

    for name in args.asr:
        cache = ASRCache(name)
        need = [r for r in recs if cache.get(r["audio_path"]) is None]
        need = list({r["audio_path"]: r for r in need}.values())
        print(f"[{name}] {len(need)} to transcribe", flush=True)
        if need:
            asr = load_asr(name, args.device)
            for i in range(0, len(need), 16):
                chunk = need[i:i + 16]
                wavs = [cut(load_audio_16k(r["audio_path"]), spans.get(r["audio_path"])) for r in chunk]
                texts = asr(wavs)
                cache.add_many([{"audio_path": r["audio_path"], "span": list(spans.get(r["audio_path"])),
                                 "text": t, "item_id": r["item_id"], "manifest": r["_manifest"], "asr": name,
                                 "hf_id": ASR_MODELS[name], "timestamp": now()} for r, t in zip(chunk, texts)])
                print(f"  [{name}] {min(i + 16, len(need))}/{len(need)}", flush=True)
            del asr
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()

    if args.wer_out:
        from transformers import WhisperTokenizer
        normalize = WhisperTokenizer.from_pretrained(ASR_MODELS["whisper-large-v3"]).normalize
        by_manifest = {}
        for r in recs:
            by_manifest.setdefault(r["_manifest"], []).append(r)
        out = {"computed_at": now(), "reference": "manifest `text` (FDB generated: the request script)",
               "normalizer": "Whisper EnglishTextNormalizer", "audio": "Silero-VAD speech region", "by_manifest": {}}
        for name in args.asr:
            cache = ASRCache(name)
            for m, rs in sorted(by_manifest.items()):
                out["by_manifest"].setdefault(m, {})[name] = wer_stats(
                    [(r["text"], cache.get(r["audio_path"]) or "") for r in rs], normalize)
        p = Path(args.wer_out)
        p = p if p.is_absolute() else REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(p, "w"), indent=1)
        for m, d in out["by_manifest"].items():
            print(m, json.dumps(d))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
