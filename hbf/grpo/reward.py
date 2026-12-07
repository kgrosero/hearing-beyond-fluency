"""Exact-match / alias reward for spoken QA (train only; no judge), and the episode reward.

    correct(prediction, reference) -> bool
    episode_reward(correct, n_requests, lam) = correct - lam * n_requests

Match rule (fixed before any training run; checked against the gpt-oss-120b judge on the OpenAudioBench
state runs, see `python -m hbf.grpo.reward agree`):
  * normalise like the TriviaQA / SQuAD scripts: lower case, strip punctuation and the articles a/an/the,
    collapse whitespace (plus unicode NFKD accent folding);
  * correct iff some normalised reference alias occurs in the normalised prediction on word boundaries;
  * the prediction is cut to its first MAX_WORDS words before matching, so listing many candidates does not pay;
  * a prediction that is still a request (`<request>...`) is never correct.
"""
from __future__ import annotations

import re
import string
import unicodedata

MAX_WORDS = 40
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—"}


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = "".join(" " if c in _PUNCT else c for c in s)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def aliases(reference) -> list[str]:
    if reference is None:
        return []
    if isinstance(reference, str):
        reference = [reference]
    if isinstance(reference, dict):
        reference = list(reference.values())
    out = []
    for r in reference:
        n = normalize(r)
        if n and n not in out:
            out.append(n)
    return out


def correct(prediction: str, reference) -> bool:
    if prediction is None or "<request" in prediction:
        return False
    pred = " " + " ".join(normalize(prediction).split()[:MAX_WORDS]) + " "
    return any(f" {a} " in pred for a in aliases(reference))


_ABSENT = re.compile(r"\b(not (there|here|in (the|this) (picture|image|scene|photo))|(do not|don t|cannot|can t|could not|couldn t)"
                     r" (see|find|spot)|is(n t| not) (there|here|visible|present|in)|there is no|there s no|no \w+( \w+)? "
                     r"(in|on) (the|this) (picture|image|scene|photo)|not (visible|present))\b")


def grounded_correct(prediction: str, reference: dict) -> bool:
    """Grounded-command train reward (manifests/source/grounded_cmd_train_v2.jsonl; orchestrator note 2026-10-29).
    target_present=true: the stated action names the reference object and its attribute (normalised words, both
    present) and does not claim the object is absent. target_present=false (~265 v2 items): correct iff the reply
    says the object is not there (_ABSENT) or asks the user back (ends with a question), so the policy learns
    when not to commit. The judge's slot match is the evaluation metric; this is the train-time proxy."""
    if prediction is None or "<request" in prediction:
        return False
    p = " " + normalize(prediction) + " "
    absent = bool(_ABSENT.search(normalize(prediction))) or prediction.strip().endswith("?")
    if reference.get("target_present") is False:
        return absent
    words = [normalize(reference.get("object") or ""), normalize(reference.get("attribute") or "")]
    return (not absent) and all(f" {w} " in p for w in words if w)


def episode_reward(is_correct: bool, n_requests: int, lam: float) -> float:
    return float(is_correct) - lam * n_requests


def _agree(argv=None):
    """Agreement of `correct` with the judge verdicts of the voice agent's OAB state runs."""
    import json

    from hbf.common.schema import read_manifest
    from hbf.common.io_utils import DATA_DIR, REPO, read_jsonl
    ref = {}
    for s in ("llama_questions", "trivia_qa", "web_questions"):
        for r in read_manifest(REPO / f"manifests/source/openaudiobench_{s}_v1.jsonl"):
            ref[r["item_id"]] = r["reference"]
    model = "qwen2.5-omni-7b"
    tab = {}
    for f in sorted((DATA_DIR / "agent_runs_qa" / model).glob("*/*.jsonl")):
        rows = read_jsonl(f)
        vt = "_".join(x for x in (rows[0]["condition"], rows[0]["severity"], rows[0]["vc_model"]) if x)
        items = DATA_DIR / "agent_scores_qa" / model / f"openaudiobench_{rows[0]['model']}_{vt}.items.jsonl"
        ver = {r["item_id"]: r["verdict"] for r in read_jsonl(items)}
        for r in rows:
            v = ver.get(r["item_id"])
            if v is None or ref.get(r["item_id"]) is None:
                continue
            sub = r["item_id"].split("-")[1]
            c = correct(r["prediction"], ref[r["item_id"]])
            t = tab.setdefault(sub, [0, 0, 0, 0])  # tp fp fn tn (judge = truth)
            t[(0 if c else 2) + (0 if v else 1)] += 1
    for sub, (tp, fp, fn, tn) in tab.items():
        n = tp + fp + fn + tn
        print(json.dumps({"subset": sub, "n": n, "agree": round((tp + tn) / n, 3), "em_rate": round((tp + fp) / n, 3),
                          "judge_rate": round((tp + fn) / n, 3), "em_precision": round(tp / max(1, tp + fp), 3),
                          "em_recall": round(tp / max(1, tp + fn), 3)}))


if __name__ == "__main__":
    _agree()
