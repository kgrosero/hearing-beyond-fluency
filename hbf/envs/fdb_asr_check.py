"""Settle two open questions about the benchmark audio from a Whisper pass over FDB-v3 input.wav:

  (a) does input.wav contain user turn 1 (meta.turn1_text) before the request turn?
  (b) WER of the request turn against the script in metadata.json (manifest `text`).

Uses the original pipeline's turn-split rule (run_tool_benchmark.py:351-363): the first gap > 2 s
between ASR words ends user turn 1. Text is normalized with Whisper's EnglishTextNormalizer.

    python -m hbf.envs.fdb_asr_check --asr $DATA_DIR/asr/fdb_v3_original_whisper-large-v3.jsonl \
        --manifest manifests/source/fdb_v3_v1.jsonl --out results/fdb_v3/asr_check.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from hbf.common.schema import read_manifest
from hbf.common.io_utils import read_jsonl

GAP_S = 2.0


def split_turns(chunks: list[dict], gap: float = GAP_S):
    """Return (turn1_chunks, rest_chunks, split_time) using the first inter-word gap > `gap` s."""
    for i in range(len(chunks) - 1):
        end, nxt = chunks[i]["timestamp"][1], chunks[i + 1]["timestamp"][0]
        if end is not None and nxt is not None and nxt - end > gap:
            return chunks[: i + 1], chunks[i + 1:], end
    return chunks, [], None


def wer_counts(ref: str, hyp: str):
    import jiwer
    if not ref.strip():
        return {"wer": None, "ref_words": 0}
    o = jiwer.process_words(ref, hyp if hyp.strip() else "<empty>")
    n = o.hits + o.substitutions + o.deletions
    return {"wer": (o.substitutions + o.deletions + o.insertions) / n, "ref_words": n,
            "sub": o.substitutions, "del": o.deletions, "ins": o.insertions}


def pooled(rows, key):
    num = sum(r[key]["sub"] + r[key]["del"] + r[key]["ins"] for r in rows if r[key].get("wer") is not None)
    den = sum(r[key]["ref_words"] for r in rows if r[key].get("wer") is not None)
    return num / den if den else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    from huggingface_hub import hf_hub_download
    spelling = json.load(open(hf_hub_download("openai/whisper-large-v3", "normalizer.json")))
    norm = EnglishTextNormalizer(spelling)

    man = {r["item_id"]: r for r in read_manifest(args.manifest) if r["condition"] == "original"}
    rows = []
    for a in read_jsonl(args.asr):
        m = man[a["item_id"]]
        t1, req = m["meta"]["turn1_text"], m["text"]
        chunks = a.get("asr_chunks") or []
        seg1, seg2, split_t = split_turns(chunks)
        seg1_txt = "".join(c["text"] for c in seg1)
        seg2_txt = "".join(c["text"] for c in seg2)
        full = norm(a["asr_text"])
        n_t1, n_req = norm(t1), norm(req)
        speech_end = chunks[-1]["timestamp"][1] if chunks else None
        rows.append({
            "item_id": a["item_id"],
            "asr_text": a["asr_text"],
            "turn1_script": t1,
            "request_script": req,
            "split_time_s": split_t,
            "speech_end_s": speech_end,
            "duration_s": m["meta"].get("duration_s"),
            "seg1_text": seg1_txt.strip(),
            "seg2_text": seg2_txt.strip(),
            # (a) whole transcript against turn1+request vs request only
            "wer_full_vs_both": wer_counts(f"{n_t1} {n_req}", full),
            "wer_full_vs_request": wer_counts(n_req, full),
            # (b) split segments against their scripts
            "wer_seg1_vs_turn1": wer_counts(n_t1, norm(seg1_txt)),
            "wer_seg2_vs_request": wer_counts(n_req, norm(seg2_txt)),
        })

    has_t1 = [r for r in rows if r["wer_full_vs_both"]["wer"] < r["wer_full_vs_request"]["wer"]]
    split_found = [r for r in rows if r["split_time_s"] is not None]
    summary = {
        "n": len(rows),
        "n_full_closer_to_turn1_plus_request": len(has_t1),
        "n_gap_split_found": len(split_found),
        "pooled_wer_full_vs_both": pooled(rows, "wer_full_vs_both"),
        "pooled_wer_full_vs_request": pooled(rows, "wer_full_vs_request"),
        "pooled_wer_seg1_vs_turn1": pooled(split_found, "wer_seg1_vs_turn1"),
        "pooled_wer_seg2_vs_request": pooled(split_found, "wer_seg2_vs_request"),
        "median_wer_seg2_vs_request": statistics.median(r["wer_seg2_vs_request"]["wer"] for r in split_found) if split_found else None,
        "median_split_time_s": statistics.median(r["split_time_s"] for r in split_found) if split_found else None,
        "median_speech_end_s": statistics.median(r["speech_end_s"] for r in rows if r["speech_end_s"]),
        "normalizer": "Whisper EnglishTextNormalizer (openai/whisper-large-v3 normalizer.json)",
        "gap_rule_s": GAP_S,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "items": rows}, open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
