"""Literature-method baselines:

  L1  SAPC-ASR cascade: the user's audio is replaced by the 1-best transcript of the Speech Accessibility Project
      Challenge recogniser our A tool uses (parakeet-sapc-soup = dys-asr/parakeet-rnnt-0.6b-all-syn-chunk-cutout-soup),
      then the B3 cascade LLM (Qwen3.8-27B-FP8, thinking off) in the same env / harness. Needs no code here: the
      configs set `speech_asr: parakeet-sapc-soup` (hbf.evaluate.eval_lit adds Ego4D support).
  L2  LLM post-ASR correction over the 5-best (Zheng et al. 2026, arXiv 2601.21347, SAP-Hypo5): the SAPC Parakeet's
      5-best (beam search, this module) -> a corrector LLM -> corrected transcript -> the same cascade LLM.
      Correctors:
        h2t-llama   the authors' RELEASED corrector xiuwenz2/Llama-3.1-8B-ft-SAP-Hypo5 (LoRA r16 on Llama-3.1-8B,
                    fine-tuned on SAP-Hypo5) with their released H2T prompt (third_party/SAP-Hypo5/templates/H2T-LoRA.json),
                    greedy, their repeated-phrase post-processing
        je-qwen     zero-shot Judge-Editor agent, Qwen3.8-27B (the cascade LLM), a prompt written from the paper's stated
                    policy (keep spans the hypotheses agree on, rewrite / fuse only uncertain spans, never invent names or
                    numbers); thinking off, greedy
      Corrected transcripts are written as ASR caches (agent_cache/asr/lit-<corrector>.jsonl, ASRCache format), so the
      envs' `speech_asr` reads them unchanged.

    python -m hbf.evaluate.lit_baselines records --sets all                     # count episodes / audio per set (CPU)
    python -m hbf.evaluate.lit_baselines nbest --sets all [--shard k/n] [--beam 10] [--limit 20] [--threads 8] [--device cpu]
    python -m hbf.evaluate.lit_baselines correct --corrector h2t-llama|je-qwen --base-url URL --model NAME [--limit 20]
    python -m hbf.evaluate.lit_baselines wer [--sets all] [--out results/rl_lit/wer.json] [--dry]

Dry runs (--limit) write under $DATA_DIR/dryrun/lit_baselines (n-best) and AGENT_CACHE=$DATA_DIR/dryrun/agent_cache.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from hbf.common.io_utils import DATA_DIR, REPO, load_config, now, read_jsonl

SAPC = "parakeet-sapc-soup"
SAPC_HF = "dys-asr/parakeet-rnnt-0.6b-all-syn-chunk-cutout-soup"
HYPO5_REPO = Path(os.environ.get("SAP_HYPO5_REPO", REPO / "third_party" / "SAP-Hypo5"))
# v2 n-best composition (2026-11-28 16:10): the 1-best is the recogniser's GREEDY output (= the A tool / L1 transcript),
# then the beam's next distinct non-empty hypotheses (kbest). The raw beam top-1 (no length normalisation) deletes words:
# shorter than 70 % of the greedy output on 189 / 5,300 clips, empty on 15. Caches of the v1 composition (beam top-5 as
# ranked; lit-sapc5best-*) are kept, superseded.
CORRECTORS = {"h2t-llama": "lit-sapc5g-h2tllama", "je-qwen": "lit-sapc5g-jeqwen"}

# set name -> (config, bed); tests are the four beds of the comparison, devs only for the pre-registered corrector choice
SETS = {
    "fdb_test": ("configs/rl/agentic_test_photo_v2_casc2_v4.yaml", "fdb"),
    "ego4d_test": ("configs/rl/agentic_test_v4.yaml", "ego4d"),
    "vcmd_syn_test": ("configs/rl/voicecmd_test_syn_v1.yaml", "voicecmd"),
    "sapcmd_test": ("configs/rl/voicecmd_test_sap_v1.yaml", "voicecmd"),
    "fdb_dev": ("configs/rl/agentic_dev_r5.yaml", "fdb"),
    "vcmd_syn_dev": ("configs/rl/voicecmd_dev_v1.yaml", "voicecmd"),
}
DEV_SETS = ("fdb_dev", "vcmd_syn_dev")


def dry_root() -> Path:
    return DATA_DIR / "dryrun" / "lit_baselines"


def nbest_path(beam: int, dry: bool, part: str | None = None) -> Path:
    root = dry_root() if dry else DATA_DIR / "lit_baselines"
    return root / "nbest" / (f"{SAPC}_b{beam}" + (f".part{part}" if part else "") + ".jsonl")


def read_nbest(beam: int, dry: bool) -> dict:
    out = {}
    paths = [nbest_path(beam, False)] + sorted((DATA_DIR / "lit_baselines" / "nbest").glob(f"{SAPC}_b{beam}.part*.jsonl"))
    if dry:
        paths += [nbest_path(beam, True)] + sorted((dry_root() / "nbest").glob(f"{SAPC}_b{beam}.part*.jsonl"))
    for p in paths:
        if p.exists():
            for r in read_jsonl(p):
                out[r["audio_key"]] = r
    return out


def said_text(rec: dict) -> str:
    """What the user said: the SAP transcript (SAP-Cmd), else the render text (meta.gen_text), else the manifest text."""
    m = rec.get("meta") or {}
    return m.get("sap_transcript") or m.get("gen_text") or rec["text"]


def tier_of(rec: dict) -> str:
    m = rec.get("meta") or {}
    if m.get("real_level"):
        return m["real_level"]
    return rec.get("severity") or "typical"


def records(sets: list[str], limit: int | None = None) -> list[dict]:
    """Every (set, episode) of the test / dev beds, built by the beds' own builders (exactly the evaluated tasks)."""
    from hbf.envs import env_voicecmd as V
    V.install()
    from hbf.envs import env_agentic as EA
    out = []
    for s in sets:
        cfg_path, bed = SETS[s]
        cfg = load_config(cfg_path)
        cfg["beds"] = {bed: cfg["beds"][bed]}
        tasks, _ = EA.build(cfg, limit=limit, beds=[bed])
        for t in tasks:
            rec = t["rec"]
            if not rec.get("audio_path"):
                continue
            out.append({"set": s, "bed": bed, "cond_tag": t["cond_tag"], "item_id": rec["item_id"],
                        "task_id": t["task_id"], "tier": tier_of(rec), "audio_path": rec["audio_path"],
                        "audio_key": os.path.realpath(rec["audio_path"]), "ref": said_text(rec),
                        "item_key": (rec.get("meta") or {}).get("command_id") or (rec.get("meta") or {}).get("example_id")
                        or rec["item_id"]})
    return out


# ----------------------------------------------------------------------------- RNN-T beam search (SAPC Parakeet)
class ParakeetBeam:
    """N-best for a transformers ParakeetForRNNT checkpoint. transformers' generate() is greedy only
    (_supported_generation_modes = [GREEDY_SEARCH]), so the search is written here from the model's own parts
    (encoder + projector, LSTM prediction net, joint): a time-synchronous beam search (the k2 / icefall "modified beam
    search" with up to `max_sym` non-blank emissions per frame): at every encoder frame each hypothesis either emits blank
    (moves to the next frame) or one of its top tokens (stays, up to max_sym times); identical token sequences are merged
    (log-sum-exp); `beam` hypotheses survive each frame. An expansion whose score is already below the beam-th best
    finished score of the frame is pruned (a continuation can only lose probability). The start symbol is blank, as in the
    checkpoint's greedy generate (decoder_start_token_id = blank_token_id = 1024)."""

    def __init__(self, hf_id: str = SAPC_HF, device: str = "cpu", threads: int | None = None):
        import torch
        from transformers import AutoProcessor, ParakeetForRNNT
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(hf_id)
        self.model = ParakeetForRNNT.from_pretrained(hf_id).to(device).eval()
        self.device = device
        self.blank = self.model.config.blank_token_id
        self.max_symbols = self.model.config.max_symbols_per_step

    def encode(self, wav):
        inputs = self.processor(wav, sampling_rate=16000, return_tensors="pt").to(self.device)
        enc = self.model.get_audio_features(input_features=inputs["input_features"],
                                            attention_mask=inputs.get("attention_mask"), output_attention_mask=True)
        h = enc.pooler_output[0]
        n = int(enc.attention_mask[0].sum()) if enc.attention_mask is not None else h.shape[0]
        return h[:n]

    def dec_step(self, tokens, state):
        """tokens (H,) long; state (h, c) each (L, H, D) or None -> dec_out (H, D), new state."""
        m = self.model.decoder
        emb = m.embedding(tokens[:, None])
        out, (h, c) = m.lstm(emb, state)
        return m.decoder_projector(out[:, 0]), (h, c)

    def logp(self, dec_out, enc_t):
        return self.torch.log_softmax(self.model.joint(dec_out, enc_t[None, :]).float(), dim=-1)

    def greedy(self, wav) -> str:
        """The checkpoint's greedy decoding re-implemented on the same parts (parity check vs the A-tool cache)."""
        torch = self.torch
        with torch.inference_mode():
            enc = self.encode(wav)
            dec, st = self.dec_step(torch.tensor([self.blank], device=self.device), None)
            toks, t, sym = [], 0, 0
            while t < enc.shape[0]:
                v = int(self.logp(dec, enc[t])[0].argmax())
                if v == self.blank or sym + 1 >= self.max_symbols:
                    if v != self.blank:
                        toks.append(v)
                        dec, st = self.dec_step(torch.tensor([v], device=self.device), st)
                    t, sym = t + 1, 0
                    continue
                toks.append(v)
                sym += 1
                dec, st = self.dec_step(torch.tensor([v], device=self.device), st)
        return self.processor.batch_decode([toks], skip_special_tokens=True)[0].strip()

    def nbest(self, wav, beam: int = 10, max_sym: int = 4) -> list[dict]:
        torch = self.torch
        with torch.inference_mode():
            enc = self.encode(wav)
            d0, s0 = self.dec_step(torch.tensor([self.blank], device=self.device), None)
            # hyp: tokens tuple -> (score, dec_out (D,), h (L,D), c (L,D))
            hyps = {(): (0.0, d0[0], s0[0][:, 0], s0[1][:, 0])}
            for t in range(enc.shape[0]):
                done: dict = {}
                active = hyps
                for s in range(max_sym + 1):
                    if not active:
                        break
                    keys = list(active)
                    dec = torch.stack([active[k][1] for k in keys])
                    lp = self.logp(dec, enc[t])                       # (H, V)
                    for i, k in enumerate(keys):
                        sc = active[k][0] + float(lp[i, self.blank])
                        if k in done:
                            sc = float(torch.logaddexp(torch.tensor(sc), torch.tensor(done[k][0])))
                        done[k] = (sc,) + active[k][1:]
                    if s == max_sym:
                        break
                    floor = sorted((v[0] for v in done.values()), reverse=True)[beam - 1] if len(done) >= beam \
                        else -math.inf
                    lpn = lp.clone()
                    lpn[:, self.blank] = -math.inf
                    base = torch.tensor([active[k][0] for k in keys], device=lp.device)[:, None]
                    tot = (base + lpn).flatten()
                    kk = min(beam, tot.numel())
                    vals, idx = tot.topk(kk)
                    cand = [(float(v), int(j) // lp.shape[1], int(j) % lp.shape[1]) for v, j in zip(vals, idx)
                            if float(v) > floor]
                    if not cand:
                        break
                    toks = torch.tensor([v for _, _, v in cand], device=self.device)
                    hh = torch.stack([active[keys[i]][2] for _, i, _ in cand], dim=1)
                    cc = torch.stack([active[keys[i]][3] for _, i, _ in cand], dim=1)
                    nd, (nh, nc) = self.dec_step(toks, (hh.contiguous(), cc.contiguous()))
                    nxt: dict = {}
                    for j, (sc, i, v) in enumerate(cand):
                        k = keys[i] + (v,)
                        if k in nxt:
                            sc = float(torch.logaddexp(torch.tensor(sc), torch.tensor(nxt[k][0])))
                            nxt[k] = (sc,) + nxt[k][1:]
                        else:
                            nxt[k] = (sc, nd[j], nh[:, j], nc[:, j])
                    active = nxt
                hyps = dict(sorted(done.items(), key=lambda kv: -kv[1][0])[:beam])
        ranked = sorted(hyps.items(), key=lambda kv: -kv[1][0])
        out, seen = [], set()
        for toks, v in ranked:
            text = self.processor.batch_decode([list(toks)], skip_special_tokens=True)[0].strip()
            key = norm_hyp(text)
            if key in seen:
                continue
            seen.add(key)
            out.append({"text": text, "score": round(v[0], 4)})
        return out


def kbest(row: dict, k: int = 5) -> list[str]:
    """The k hypotheses given to the correctors (normalised): the greedy 1-best first, then the beam's distinct
    non-empty hypotheses in beam order. An empty greedy output is kept as [""] (nothing to correct)."""
    g = norm_hyp(row.get("greedy_cache") or "")
    if not g:
        return [""]
    out = [g]
    for h in row["hyps"]:
        t = norm_hyp(h["text"])
        if t and t not in out:
            out.append(t)
        if len(out) == k:
            break
    return out


def norm_hyp(s: str) -> str:
    """SAP-Hypo5 transcript normalisation (lowercase, punctuation removed except apostrophes / quotes)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", (s or "").lower())).strip()


def cmd_records(args):
    import collections
    recs = records(args.sets, args.limit)
    c = collections.Counter((r["set"], r["tier"]) for r in recs)
    for k, v in sorted(c.items()):
        print(k, v)
    print("episodes", len(recs), "distinct audio", len({r["audio_key"] for r in recs}))
    return 0


def cmd_nbest(args):
    from hbf.envs.request_tools import ASRCache, SpanCache
    from hbf.common.io_utils import load_audio_16k
    from hbf.envs.fdb_offline import cut
    dry = args.limit is not None
    recs = records(args.sets, args.limit)
    uniq = sorted({r["audio_key"]: r for r in recs}.values(), key=lambda r: r["audio_key"])
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        uniq = uniq[k::n]
    have = read_nbest(args.beam, dry)
    todo = [r for r in uniq if r["audio_key"] not in have]
    part = (args.shard.replace("/", "of") if args.shard else None)
    out = nbest_path(args.beam, dry, part)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[nbest] {len(uniq)} audio in scope, {len(todo)} to decode -> {out}", flush=True)
    spans, greedy_cache = SpanCache(), ASRCache(SAPC)
    bs = ParakeetBeam(device=args.device, threads=args.threads)
    t0, agree = time.time(), [0, 0]
    with open(out, "a") as f:
        for i, r in enumerate(todo):
            span = spans.get(r["audio_path"])
            if span is None:
                raise KeyError(f"no VAD span for {r['audio_path']}")
            wav = cut(load_audio_16k(r["audio_path"]), span)
            hyps = bs.nbest(wav, beam=args.beam, max_sym=args.max_sym)
            row = {"audio_key": r["audio_key"], "audio_path": r["audio_path"], "span": list(span), "asr": SAPC,
                   "hf_id": SAPC_HF, "beam": args.beam, "max_sym": args.max_sym, "hyps": hyps,
                   "greedy_cache": greedy_cache.get(r["audio_path"]), "timestamp": now()}
            if args.check_greedy:
                row["greedy_reimpl"] = bs.greedy(wav)
                agree[0] += row["greedy_reimpl"] == (row["greedy_cache"] or "")
                agree[1] += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {i + 1}/{len(todo)} {time.time() - t0:.0f}s  n={len(hyps)}"
                      + (f" greedy parity {agree[0]}/{agree[1]}" if args.check_greedy else ""), flush=True)
    if args.check_greedy:
        print(f"[nbest] greedy re-implementation == A-tool cache: {agree[0]}/{agree[1]}", flush=True)
    return 0


# ----------------------------------------------------------------------------- correction
K_BEST = 5             # the paper's k (top-5 unique hypotheses)
H2T_MAX_TOKENS = 256   # the authors used 64 new tokens for 4-32 word utterances; FDB requests run longer


def hypo5_postprocess():
    sys.path.insert(0, str(HYPO5_REPO))
    try:
        import editdistance  # noqa: F401  (their module imports it at top level; only their WER helper uses it)
    except ImportError:
        import types
        sys.modules["editdistance"] = types.SimpleNamespace(eval=lambda a, b: __import__("jiwer").process_words(
            " ".join(b) or "<e>", " ".join(a) or "<e>").substitutions)  # never called by remove_repeated_phrase
    from utils.postprocessing import remove_repeated_phrase  # the authors' repeated-phrase truncation
    return remove_repeated_phrase


def h2t_prompt(hyps: list[str]) -> str:
    """The authors' inference.py build_prompts + Prompter('H2T-LoRA') (read from their template file)."""
    tpl = json.load(open(HYPO5_REPO / "templates" / "H2T-LoRA.json"))
    best, others = hyps[0], (". ".join(hyps[1:]) + "." if len(hyps) > 1 else None)
    if others is None:
        return tpl["prompt_h2t_1best"].replace("{best}", best)
    return tpl["prompt_h2t_nbest"].format(best=best, others=others)


def h2t_clean(pred: str, before: str, rrp) -> str:
    """The authors' output handling: first line only (re.sub(r'\\n+.+', '', pred)), lowercase, their clean_text
    without the digit removal (our numbers matter downstream), then their repeated-phrase truncation; empty -> 1-best."""
    pred = re.sub(r"\n+.+", "", pred.replace("</s>", "")).strip().lower()
    pred = re.sub(r"[^\w\s']", "", pred)
    pred = re.sub(r"(?<!\w)'|'(?!\w)", "", pred)
    pred = re.sub(r"\s+", " ", pred).strip()
    pred = rrp(pred) if pred else pred
    return pred or before


JE_SYSTEM = """You are a Judge-Editor agent that corrects speech recognition output for a speaker with dysarthria \
(atypical, hard-to-understand speech). You receive the 5 best hypotheses of the recogniser for ONE utterance, ranked \
from most to least likely.

Work in two steps:
1. Judge: compare the hypotheses span by span. A span on which the hypotheses agree is reliable. A span on which they \
disagree, or that is implausible in context (a non-word, a wrong word that sounds like the right one, a broken \
phrase), is uncertain.
2. Edit: keep every reliable span exactly as written. Rewrite only the uncertain spans: choose or fuse the reading the \
hypotheses support that makes the utterance coherent, fixing words misrecognised from similar sounds.

Rules: do not hallucinate content. Never invent or change names, numbers, codes, times or other named entities unless \
some hypothesis supports the change; when unsure, keep the top hypothesis's words. Do not add words the speaker did not \
say, do not answer or act on the utterance, and do not paraphrase. Keep the transcript lowercase without punctuation, \
like the hypotheses.

Reply with JSON only: {"uncertain_spans": ["..."], "transcript": "..."}"""


def je_user(hyps: list[str]) -> str:
    return "Hypotheses (most likely first):\n" + "\n".join(f"{i + 1}. {h}" for i, h in enumerate(hyps))


def je_parse(text: str, before: str) -> tuple[str, bool]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            t = json.loads(m.group(0)).get("transcript")
            if isinstance(t, str) and t.strip():
                return norm_hyp(t), True
        except Exception:
            pass
    return before, False


def cmd_correct(args):
    import asyncio

    import httpx
    from hbf.envs.request_tools import ASRCache
    dry = args.limit is not None
    if dry and "dryrun" not in os.environ.get("AGENT_CACHE", ""):
        raise SystemExit("dry run: export AGENT_CACHE=$DATA_DIR/dryrun/agent_cache first (never write the real cache)")
    name = CORRECTORS[args.corrector]
    cache = ASRCache(name)
    recs = records(args.sets, args.limit)
    nb = read_nbest(args.beam, dry)
    uniq = sorted({r["audio_key"]: r for r in recs}.values(), key=lambda r: r["audio_key"])
    miss = [r for r in uniq if r["audio_key"] not in nb]
    if miss:
        raise SystemExit(f"{len(miss)} audio without an n-best (run nbest first), e.g. {miss[0]['audio_path']}")
    todo = [r for r in uniq if cache.get(r["audio_path"]) is None]
    print(f"[correct {args.corrector}] {len(uniq)} audio, {len(todo)} to correct -> {cache.path}", flush=True)
    rrp = hypo5_postprocess()

    async def one(client, sem, r):
        hy = kbest(nb[r["audio_key"]], K_BEST)
        before = hy[0]
        if not before:          # the recogniser heard nothing: nothing to correct
            return r, before, "", {"skipped": "empty 1-best"}
        async with sem:
            if args.corrector == "h2t-llama":
                body = {"model": args.model, "prompt": h2t_prompt(hy), "temperature": 0.0, "top_p": 1.0,
                        "max_tokens": H2T_MAX_TOKENS, "seed": 0}
                for attempt in range(4):
                    try:
                        resp = await client.post(f"{args.base_url}/completions", json=body, timeout=300)
                        resp.raise_for_status()
                        raw = resp.json()["choices"][0]["text"]
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == 3:
                            raise
                        print("retry", e, flush=True)
                        await asyncio.sleep(5)
                return r, h2t_clean(raw, before, rrp), raw, {"n_hyps": len(hy)}
            body = {"model": args.model, "messages": [{"role": "system", "content": JE_SYSTEM},
                                                      {"role": "user", "content": je_user(hy)}],
                    "temperature": 0.0, "top_p": 1.0, "max_tokens": 512, "seed": 0,
                    "chat_template_kwargs": {"enable_thinking": False}}
            for attempt in range(4):
                try:
                    resp = await client.post(f"{args.base_url}/chat/completions", json=body, timeout=300)
                    resp.raise_for_status()
                    raw = resp.json()["choices"][0]["message"]["content"] or ""
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    print("retry", e, flush=True)
                    await asyncio.sleep(5)
            text, ok = je_parse(raw, before)
            return r, text, raw, {"n_hyps": len(hy), "parsed": ok}

    async def main():
        sem = asyncio.Semaphore(args.concurrency)
        async with httpx.AsyncClient() as client:
            done = 0
            for i in range(0, len(todo), 256):
                res = await asyncio.gather(*[one(client, sem, r) for r in todo[i:i + 256]])
                cache.add_many([{"audio_path": r["audio_path"], "text": text, "raw": raw, "corrector": args.corrector,
                                 "model": args.model, "nbest_beam": args.beam, "source_asr": SAPC, **info,
                                 "item_id": r["item_id"], "timestamp": now()} for r, text, raw, info in res])
                done += len(res)
                print(f"  {done}/{len(todo)}", flush=True)
    asyncio.run(main())
    return 0


# ----------------------------------------------------------------------------- WER
def cmd_wer(args):
    """Corpus WER (Whisper EnglishTextNormalizer on both sides, as hbf.asr.transcripts) of the SAPC 1-best (greedy = the A
    tool / L1 transcript), the beam 1-best, the n-best oracle and each corrector, per set x tier and pooled atypical;
    also the per-utterance capped mean and the share of utterances the corrector changed / improved / worsened."""
    import collections

    import jiwer
    from transformers import WhisperTokenizer
    dry = args.dry
    from hbf.envs.request_tools import ASRCache
    normalize = WhisperTokenizer.from_pretrained("openai/whisper-large-v3").normalize
    recs = records(args.sets, 5 if dry else None)
    nb = read_nbest(args.beam, dry)
    sys_names = {"sapc_1best": None, "beam_1best": None, "nbest_oracle": None}
    caches = {"sapc_1best": ASRCache(SAPC), "whisper_1best": ASRCache("whisper-large-v3")}
    for c, n in CORRECTORS.items():
        caches[c] = ASRCache(n)

    def hyp(sysname, r):
        if sysname in caches:
            return caches[sysname].get(r["audio_path"])
        e = nb.get(r["audio_key"])
        if e is None:
            return None
        if sysname == "beam_1best":
            return e["hyps"][0]["text"] if e["hyps"] else ""
        if sysname == "nbest_oracle":   # the best of the k hypotheses the correctors see
            ref = normalize(r["ref"])
            return min(kbest(e, K_BEST), key=lambda h: jiwer.wer(ref, normalize(h) or "<empty>") if ref.strip() else 0)
    systems = ["whisper_1best", "sapc_1best", "beam_1best", "nbest_oracle"] + list(CORRECTORS)
    del sys_names
    out = {"computed_at": now(), "normalizer": "Whisper EnglishTextNormalizer (both sides)",
           "reference": "what the user said (SAP transcript / render text / manifest text)", "by": {}}
    groups = collections.defaultdict(list)
    for r in recs:
        groups[(r["set"], r["tier"])].append(r)
        if r["tier"] in ("mild", "moderate", "severe"):
            groups[(r["set"], "atypical")].append(r)
    seen_audio = collections.defaultdict(set)
    for (s, tier), rs in sorted(groups.items()):
        # one row per distinct audio within a group (FDB / Ego4D tasks share audio only across beds, never within)
        rs = [r for r in rs if not (r["audio_key"] in seen_audio[(s, tier)] or seen_audio[(s, tier)].add(r["audio_key"]))]
        row = {"n": len(rs)}
        for sysname in systems:
            pairs = [(normalize(r["ref"]), hyp(sysname, r)) for r in rs]
            if any(h is None for _, h in pairs):
                row[sysname] = None
                continue
            pairs = [(a, normalize(h) or "<empty>") for a, h in pairs if a.strip()]
            o = jiwer.process_words([a for a, _ in pairs], [h for _, h in pairs])
            nw = o.hits + o.substitutions + o.deletions
            capped = [min(1.0, jiwer.wer(a, h)) for a, h in pairs]
            row[sysname] = {"wer": round(100 * (o.substitutions + o.deletions + o.insertions) / nw, 2),
                            "mean_capped": round(100 * sum(capped) / len(capped), 2)}
        for c in CORRECTORS:
            if row.get(c) is None:
                continue
            ch = im = wo = 0
            for r in rs:
                a, b0, b1 = normalize(r["ref"]), normalize(hyp("sapc_1best", r) or ""), normalize(hyp(c, r) or "")
                if not a.strip():
                    continue
                if b0 != b1:
                    ch += 1
                    w0, w1 = jiwer.wer(a, b0 or "<empty>"), jiwer.wer(a, b1 or "<empty>")
                    im += w1 < w0
                    wo += w1 > w0
            row[c].update(changed=ch, improved=im, worsened=wo)
        out["by"][f"{s}/{tier}"] = row
        print(s, tier, json.dumps({k: (v["wer"] if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
    p = Path(args.out)
    p = p if p.is_absolute() else REPO / p
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)
    return 0


def cmd_select(args):
    """Pre-registered corrector choice: the lower pooled-atypical corpus WER on
    the dev sets (FDB dev + VoiceCmd synthetic dev, mild + moderate + severe; Whisper normaliser); tie -> h2t-llama (the
    paper's released artifact). Writes results/rl_lit/selection.json and prints the winner's stage name (h2t / je)."""
    import jiwer
    from transformers import WhisperTokenizer

    from hbf.envs.request_tools import ASRCache
    normalize = WhisperTokenizer.from_pretrained("openai/whisper-large-v3").normalize
    recs = [r for r in records(list(DEV_SETS)) if r["tier"] in ("mild", "moderate", "severe")]
    res = {}
    for c, n in CORRECTORS.items():
        cache = ASRCache(n)
        hy = [cache.get(r["audio_path"]) for r in recs]
        if any(h is None for h in hy):
            raise SystemExit(f"{c}: {sum(h is None for h in hy)} dev transcripts missing")
        pairs = [(normalize(r["ref"]), normalize(h) or "<empty>") for r, h in zip(recs, hy) if normalize(r["ref"]).strip()]
        o = jiwer.process_words([a for a, _ in pairs], [b for _, b in pairs])
        res[c] = round(100 * (o.substitutions + o.deletions + o.insertions) / (o.hits + o.substitutions + o.deletions), 3)
    base = ASRCache(SAPC)
    pairs = [(normalize(r["ref"]), normalize(base.get(r["audio_path"]) or "") or "<empty>") for r in recs
             if normalize(r["ref"]).strip()]
    o = jiwer.process_words([a for a, _ in pairs], [b for _, b in pairs])
    res["sapc_1best"] = round(100 * (o.substitutions + o.deletions + o.insertions) / (o.hits + o.substitutions + o.deletions), 3)
    win = "h2t-llama" if res["h2t-llama"] <= res["je-qwen"] else "je-qwen"
    stage = {"h2t-llama": "h2t", "je-qwen": "je"}[win]
    out = {"computed_at": now(), "rule": "lower pooled-atypical dev corpus WER (fdb_dev + vcmd_syn_dev); tie -> h2t-llama",
           "n_clips": len(pairs), "dev_wer": res, "winner": win, "stage": stage}
    p = REPO / "results" / "rl_lit" / "selection.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(out), flush=True)
    print(stage)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["records", "nbest", "correct", "wer", "select"])
    ap.add_argument("--sets", nargs="+", default=["all"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard")
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--max-sym", type=int, default=4)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--check-greedy", action="store_true")
    ap.add_argument("--corrector", choices=list(CORRECTORS))
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--out", default="results/rl_lit/wer.json")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)
    if args.sets == ["all"]:
        args.sets = list(SETS)
    return {"records": cmd_records, "nbest": cmd_nbest, "correct": cmd_correct, "wer": cmd_wer,
            "select": cmd_select}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
