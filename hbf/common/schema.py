"""Manifest schema shared by every pipeline stage.

One JSONL record per (item, condition); the field rules are tabled in docs/DATA_FORMAT.md.
Stages never import each other's code, only this module.

    python3 -m hbf.common.schema FILE.jsonl [FILE ...] [--check-files]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable

FIELDS = (
    "item_id", "source", "condition", "severity", "vc_model",
    "audio_path", "text", "reference", "image_path", "split",
)
OPTIONAL_FIELDS = ("meta",)

CONDITIONS = ("text", "original", "clean_tts", "vc_typical", "vc_atypical")
GENERATED_CONDITIONS = ("clean_tts", "vc_typical", "vc_atypical")
SEVERITIES = ("mild", "moderate", "severe")
SPLITS = ("train", "dev", "test")

# Unique within one manifest: the same item may appear once per condition variant.
KEY_FIELDS = ("item_id", "condition", "severity", "vc_model")

_SOURCE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*(/[a-z0-9][a-z0-9_.-]*)?$")


class ManifestError(ValueError):
    """Raised when a manifest fails validation; the message lists every error."""


def _is_str(v: Any) -> bool:
    return isinstance(v, str) and v.strip() != ""


def validate_record(rec: Any, check_files: bool = False) -> list[str]:
    """Return the list of problems with one record (empty if valid)."""
    if not isinstance(rec, dict):
        return [f"record is {type(rec).__name__}, not an object"]

    errors = []
    missing = [k for k in FIELDS if k not in rec]
    extra = [k for k in rec if k not in FIELDS and k not in OPTIONAL_FIELDS]
    if missing:
        errors.append(f"missing keys {missing}")
    if extra:
        errors.append(f"unknown keys {extra} (put extras in 'meta')")
    if missing:
        return errors

    item_id = rec["item_id"]
    if not _is_str(item_id) or any(c.isspace() for c in item_id):
        errors.append(f"item_id must be a non-empty string without whitespace, got {item_id!r}")

    if not isinstance(rec["source"], str) or not _SOURCE_RE.match(rec["source"]):
        errors.append(f"source must look like 'dataset' or 'dataset/subset' (lowercase), got {rec['source']!r}")

    condition = rec["condition"]
    if condition not in CONDITIONS:
        errors.append(f"condition must be one of {CONDITIONS}, got {condition!r}")

    severity = rec["severity"]
    if condition == "vc_atypical":
        if severity not in SEVERITIES:
            errors.append(f"vc_atypical needs severity in {SEVERITIES}, got {severity!r}")
    elif severity is not None:
        errors.append(f"severity must be null for condition {condition!r}, got {severity!r}")

    vc_model = rec["vc_model"]
    if condition in GENERATED_CONDITIONS:
        if not _is_str(vc_model):
            errors.append(f"{condition} needs vc_model (the TTS/VC generator), got {vc_model!r}")
    elif vc_model is not None:
        errors.append(f"vc_model must be null for condition {condition!r}, got {vc_model!r}")

    audio_path = rec["audio_path"]
    if condition == "text":
        if audio_path is not None:
            errors.append(f"audio_path must be null for condition 'text', got {audio_path!r}")
    elif condition in CONDITIONS:
        if not _is_str(audio_path) or not os.path.isabs(audio_path):
            errors.append(f"audio_path must be an absolute path for {condition!r}, got {audio_path!r}")
        elif check_files and not os.path.isfile(audio_path):
            errors.append(f"audio_path does not exist: {audio_path}")

    if not _is_str(rec["text"]):
        errors.append(f"text must be a non-empty string, got {rec['text']!r}")

    reference = rec["reference"]
    if reference is not None and not isinstance(reference, (str, list, dict)):
        errors.append(f"reference must be str, list, dict or null, got {type(reference).__name__}")

    image_path = rec["image_path"]
    if image_path is not None:
        if not _is_str(image_path) or not os.path.isabs(image_path):
            errors.append(f"image_path must be null or an absolute path, got {image_path!r}")
        elif check_files and not os.path.isfile(image_path):
            errors.append(f"image_path does not exist: {image_path}")

    if rec["split"] not in SPLITS:
        errors.append(f"split must be one of {SPLITS}, got {rec['split']!r}")

    if "meta" in rec and not isinstance(rec["meta"], dict):
        errors.append(f"meta must be an object, got {type(rec['meta']).__name__}")

    return errors


def validate_records(records: Iterable[Any], check_files: bool = False) -> list[str]:
    """Validate every record plus uniqueness of KEY_FIELDS; errors are prefixed 'record N'."""
    errors = []
    seen: dict[tuple, int] = {}
    for n, rec in enumerate(records, 1):
        errors += [f"record {n}: {e}" for e in validate_record(rec, check_files)]
        if isinstance(rec, dict) and all(k in rec for k in KEY_FIELDS):
            key = tuple(rec[k] for k in KEY_FIELDS)
            if key in seen:
                errors.append(f"record {n}: duplicate {dict(zip(KEY_FIELDS, key))} (first at record {seen[key]})")
            else:
                seen[key] = n
    return errors


def read_manifest(path: str | os.PathLike, check_files: bool = False) -> list[dict]:
    """Load and validate a JSONL manifest; raise ManifestError listing all problems."""
    records, errors = [], []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                errors.append(f"line {lineno}: blank line")
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append(f"line {lineno}: invalid JSON ({e.msg})")
    if errors:
        raise ManifestError(f"{path}:\n  " + "\n  ".join(errors))
    errors = validate_records(records, check_files)
    if errors:
        raise ManifestError(f"{path}:\n  " + "\n  ".join(errors))
    return records


def write_manifest(path: str | os.PathLike, records: Iterable[dict], overwrite: bool = False) -> int:
    """Validate and write records as JSONL with canonical key order; return the count.

    Refuses to replace an existing file unless overwrite=True, because manifests
    are versioned by file name rather than edited in place.
    """
    records = list(records)
    errors = validate_records(records)
    if errors:
        raise ManifestError(f"{path}:\n  " + "\n  ".join(errors))
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; write a new version instead of editing it")
    path.parent.mkdir(parents=True, exist_ok=True)
    order = FIELDS + OPTIONAL_FIELDS
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps({k: rec[k] for k in order if k in rec}, ensure_ascii=False) + "\n")
    return len(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate JSONL manifests against the project schema.")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--check-files", action="store_true", help="also require audio_path/image_path to exist")
    args = parser.parse_args(argv)

    status = 0
    for path in args.paths:
        try:
            n = len(read_manifest(path, check_files=args.check_files))
            print(f"OK {path}: {n} records")
        except (ManifestError, OSError) as e:
            print(f"FAIL {e}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
