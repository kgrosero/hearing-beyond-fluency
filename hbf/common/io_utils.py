"""Shared helpers: configs, provenance, append-only results, audio I/O."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parents[2]
# Inputs: test-bed manifests in REPO/manifests; audio, images and caches under HBF_DATA.
DATA_DIR = Path(os.environ.get("HBF_DATA", REPO / "data"))
CKPT_DIR = Path(os.environ.get("HBF_CKPT", REPO / "checkpoints"))
FDB_V3 = Path(os.environ.get("FDB_V3_DIR", REPO / "third_party" / "Full-Duplex-Bench" / "v3"))

RESULT_KEYS = ("item_id", "condition", "severity", "vc_model")
_OWN = ("hbf", "configs")


def load_config(path: str | os.PathLike) -> dict:
    import yaml
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: config must be a mapping")
    if "seed" not in cfg:
        raise ValueError(f"{path}: config needs a fixed seed")
    return cfg


def config_hash(config: dict) -> str:
    """First 12 hex chars of sha256 over json.dumps(config, sort_keys=True) ."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def git_commit() -> str:
    """Short HEAD commit, with '+dirty' if the code (hbf/, configs/)
    differs from HEAD."""
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", *_OWN]).returncode
        untracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--others", "--exclude-standard", *_OWN],
                                   capture_output=True, text=True).stdout.strip()
        return head + ("+dirty" if dirty or untracked else "")
    except Exception:
        return "unknown"


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def row_key(rec: dict) -> tuple:
    return tuple(rec.get(k) for k in RESULT_KEYS)


def results_path(cfg: dict, dry: bool) -> Path:
    """results/{raw|dryrun}/<model>/<condition><results_suffix>.jsonl. The suffix (e.g. `_v3`) keeps a
    re-evaluation's rows out of the earlier version's results file (results are append-only)."""
    return REPO / "results" / ("dryrun" if dry else "raw") / cfg["model"] / f"{cfg['condition']}{cfg.get('results_suffix', '')}.jsonl"


def is_rerendered(rec: dict) -> bool:
    """True for a condition-manifest record whose clip was re-rendered in a later manifest version
    (speech-generation sets meta.v2_audio_path on re-rendered records; unchanged records keep the
    earlier audio_path and carry no v2_audio_path)."""
    old = (rec.get("meta") or {}).get("v2_audio_path")
    return old is not None and old != rec.get("audio_path")


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class ResultWriter:
    """Append-only JSONL results file; rows already present (same item/condition/severity/vc_model
    and model) are skipped rather than rewritten.

    With `manifest` (the input manifest's file name), rows also record it and only rows from the
    same manifest count as done: v1 and v2 condition manifests share (item_id, condition, severity,
    vc_model) keys (e.g. CATTS v1 pilot vs v2 sweep), so the key alone cannot tell them apart.
    Older rows without a `manifest` field count as done only if their config_hash matches."""

    def __init__(self, path: str | os.PathLike, model: str, cfg_hash: str, commit: str,
                 manifest: str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.model, self.cfg_hash, self.commit, self.manifest = model, cfg_hash, commit, manifest
        rows = [r for r in read_jsonl(self.path) if r.get("model") == model]
        if manifest is not None:
            rows = [r for r in rows if r.get("manifest") == manifest
                    or ("manifest" not in r and r.get("config_hash") == cfg_hash)]
        self.done = {row_key(r) for r in rows}

    def todo(self, records: Iterable[dict]) -> list[dict]:
        return [r for r in records if row_key(r) not in self.done]

    def write(self, rec: dict, prediction, **extra) -> dict:
        row = {k: rec[k] for k in RESULT_KEYS}
        row.update(model=self.model, prediction=prediction, config_hash=self.cfg_hash,
                   git_commit=self.commit, timestamp=now())
        if self.manifest is not None:
            row["manifest"] = self.manifest
        row.update(extra)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        self.done.add(row_key(rec))
        return row


def load_audio_16k(path: str | os.PathLike):
    """Read any wav, downmix to mono and resample to 16 kHz float32 (FDB-v3 files are mixed
    48 kHz mono/stereo 32-bit and 16 kHz 16-bit)."""
    import numpy as np
    import soundfile as sf
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        g = np.gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g).astype("float32")
    return wav


def wav_bytes(wav, sr: int = 16000) -> bytes:
    import io
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def audio_data_url(wav, sr: int = 16000) -> str:
    import base64
    return "data:audio/wav;base64," + base64.b64encode(wav_bytes(wav, sr)).decode()
