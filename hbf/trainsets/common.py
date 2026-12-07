"""Helpers shared by the training-set generators."""
from __future__ import annotations

import os
import re
import string
import unicodedata
from pathlib import Path
from typing import Any

from hbf.common.schema import FIELDS, read_manifest, write_manifest

from hbf.common.io_utils import DATA_DIR, REPO

PROJECT = DATA_DIR  # source inputs (FDB-v3 benchmark json, Ego4D narration table) are read relative to HBF_DATA
RAW = DATA_DIR / "raw"
DRYRUN = DATA_DIR / "dryrun" / "manifests"
SOURCE_DIR = REPO / "manifests" / "source"


def record(item_id: str, source: str, condition: str, text: str, reference: Any,
           split: str, audio_path: str | None = None, meta: dict | None = None) -> dict:
    """Build one manifest record with all ten keys (generated-condition keys null)."""
    rec = {k: None for k in FIELDS}
    rec.update(item_id=item_id, source=source, condition=condition, text=text,
               reference=reference, split=split, audio_path=audio_path)
    if meta:
        rec["meta"] = meta
    return rec


def text_and_original(item_id: str, source: str, text: str, reference: Any, split: str,
                      audio_path: str | None, meta: dict | None) -> list[dict]:
    """Return the `text` record and, if audio exists, the `original` record of one item."""
    out = [record(item_id, source, "text", text, reference, split, None, meta)]
    if audio_path is not None:
        out.append(record(item_id, source, "original", text, reference, split, audio_path, meta))
    return out


def output_path(name: str, version: int, limit: int | None) -> Path:
    """Final manifest path, or a dry-run path under $DATA_DIR/dryrun when --limit is set."""
    if limit:
        return DRYRUN / f"{name}_v{version}.limit{limit}.jsonl"
    return SOURCE_DIR / f"{name}_v{version}.jsonl"


def write(path: Path, records: list[dict], check_files: bool = True) -> None:
    """Write (dry-run files may be replaced; final manifests never) and re-validate from disk."""
    dry = DRYRUN in path.parents
    n = write_manifest(path, records, overwrite=dry)
    read_manifest(path, check_files=check_files)
    print(f"wrote {n} records -> {path}")


_PUNCT = str.maketrans("", "", string.punctuation + "‘’“”")


def normalize_question(q: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace (for leakage checks)."""
    q = unicodedata.normalize("NFKD", q)
    q = "".join(c for c in q if not unicodedata.combining(c)).lower().translate(_PUNCT)
    return re.sub(r"\s+", " ", q).strip()
