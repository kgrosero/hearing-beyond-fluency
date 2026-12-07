"""HF + PEFT side of the backend: the Qwen2.5-Omni thinker with a LoRA on the language model, episode ->
tensors, token log-probs of the assistant turns, and the adapter export that vLLM serves.

LoRA targets the thinker's text decoder only (q/k/v/o/gate/up/down of `model.layers.*`); the audio and vision
towers stay frozen and un-adapted, as vLLM applies LoRA to the language model only.
Adapter export for vLLM: PEFT names the weights `base_model.model.model.layers...` (thinker as the root);
vLLM's Qwen2.5-Omni thinker maps `thinker.model.` -> `language_model.model.`, so the exported copy is renamed to
`base_model.model.thinker.model.layers...` (verified by the dry run's vLLM-vs-HF log-prob check).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from hbf.common.io_utils import REPO

CHAT_TEMPLATE = REPO / "configs/eval/chat_templates/qwen2.5-omni-7b.jinja"
LORA_TARGETS = r"model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
LORA_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(hf_id: str, lora: dict, adapter: str | None = None, device: str = "cuda:0", grad_ckpt: bool = True):
    """-> (peft model, processor). `adapter`: a PEFT dir to continue from (SFT init / resume)."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    proc = Qwen2_5OmniProcessor.from_pretrained(hf_id)
    proc.chat_template = CHAT_TEMPLATE.read_text()
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(hf_id, dtype=torch.bfloat16,
                                                                        attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
        # VoiceCmd GRPO v1 (11317243) and v3 (11328728) started from lora_B = 0 although this call got the SFT adapter
        # (intermittent; dry runs and v2 loaded fine; root cause not found). Check, repair from the file, else stop.
        bmax = _lora_b_max(model)
        if bmax == 0.0:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            sd = load_file(str(Path(adapter) / "adapter_model.safetensors"), device="cpu")
            res = set_peft_model_state_dict(model, sd)
            bmax = _lora_b_max(model)
            print(f"[model] WARNING adapter {adapter} loaded with lora_B = 0; reloaded from the file: max|lora_B| = "
                  f"{bmax:.6f} (unexpected keys {len(getattr(res, 'unexpected_keys', []) or [])})", flush=True)
            if bmax == 0.0:
                raise RuntimeError(f"adapter {adapter}: lora_B still zero after reload (fresh-LoRA start refused)")
        print(f"[model] init adapter {adapter}: max|lora_B| = {bmax:.6f}", flush=True)
    else:
        model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora.get("dropout", 0.0),
                                                 target_modules=LORA_TARGETS, bias="none"))
    model.print_trainable_parameters()
    return model, proc


def _lora_b_max(model) -> float:
    m = 0.0
    for n, p in model.named_parameters():
        if "lora_B" in n:
            m = max(m, float(p.detach().abs().max()))
    return m


def find_assistant_spans(ids: list[int], tok) -> list[tuple[int, int]]:
    """[start, end) of every assistant turn's content tokens incl. its closing <|im_end|>."""
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    head = tok.encode("assistant\n", add_special_tokens=False)
    spans = []
    i = 0
    while i < len(ids):
        if ids[i] == im_start and ids[i + 1:i + 1 + len(head)] == head:
            s = i + 1 + len(head)
            e = s
            while e < len(ids) and ids[e] != im_end:
                e += 1
            spans.append((s, min(e + 1, len(ids))))
            i = e
        i += 1
    return spans


# Qwen2.5-Omni never trained its <tool_call>/</tool_call> added tokens (151657/151658): their input embeddings are
# exactly zero and their lm_head rows equal the unused padding rows, so the model cannot emit them; it writes tool
# calls as plain BPE pieces ('<','tool','_call','>\n'), which the HF tokenizer re-merges into the dead ids on
# re-encode. Training on the dead ids taught the 2026-11-06 agentic SFT (job 11066818) to flatten its distribution
# there (FDB 0.0). Fix: inside assistant turns, re-spell them with the pieces the model actually samples.
# vLLM still tokenizes earlier assistant turns in the prompt with the dead ids (input-side only; same for the base).
DEAD_TAGS = ("<tool_call>", "</tool_call>")
_PLAIN = {}


def _plain_tokenizer(tok):
    """The fast tokenizer without the dead added tokens (cached per tokenizer)."""
    key = id(tok)
    if key not in _PLAIN:
        from tokenizers import Tokenizer
        d = json.loads(tok.backend_tokenizer.to_str())
        d["added_tokens"] = [a for a in d["added_tokens"] if a["content"] not in DEAD_TAGS]
        _PLAIN[key] = (Tokenizer.from_str(json.dumps(d)), {tok.convert_tokens_to_ids(t) for t in DEAD_TAGS})
    return _PLAIN[key]


def _respell_dead_tags(ids: list[int], tok) -> list[int]:
    plain, dead = _plain_tokenizer(tok)
    if not dead.intersection(ids):
        return ids
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    out, prev = [], 0
    for s, e in find_assistant_spans(ids, tok):
        seg = ids[s:e]
        if not dead.intersection(seg):
            continue
        tail = [im_end] if seg and seg[-1] == im_end else []
        body = seg[:-1] if tail else seg
        out += ids[prev:s] + plain.encode(tok.decode(body), add_special_tokens=False).ids + tail
        prev = e
    return out + ids[prev:]


def encode(proc, messages: list) -> dict:
    """Neutral episode messages (hbf.envs.env) -> processor tensors + loss mask over assistant tokens."""
    import torch

    from hbf.envs.env import to_hf
    msgs, audios, images = to_hf(messages)
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    kw = {"text": [text], "return_tensors": "pt", "padding": False}
    if audios:
        kw["audio"] = audios
    if images:
        kw["images"] = images
    enc = proc(**kw)
    ids = enc["input_ids"][0].tolist()
    ids = _respell_dead_tags(ids, proc.tokenizer)
    if len(ids) != enc["input_ids"].shape[1]:
        enc["input_ids"] = torch.tensor([ids], dtype=enc["input_ids"].dtype)
        enc["attention_mask"] = torch.ones_like(enc["input_ids"])
    mask = torch.zeros(len(ids), dtype=torch.bool)
    spans = find_assistant_spans(ids, proc.tokenizer)
    for s, e in spans:
        mask[s:e] = True
    enc["loss_mask"] = mask[None]
    enc["n_turns"] = len(spans)
    enc["spans"] = spans
    return enc


def token_logprobs(model, enc: dict, device="cuda:0"):
    """Log-probs of the masked (assistant) tokens, shape [n_masked], in sequence order."""
    import torch
    inputs = {k: v.to(device) for k, v in enc.items()
              if k not in ("loss_mask", "n_turns", "spans") and hasattr(v, "to")}
    out = model(**inputs, use_cache=False)
    logits = out.logits[0, :-1]
    tgt = inputs["input_ids"][0, 1:]
    m = enc["loss_mask"][0, 1:].to(device)
    sel = logits[m].float()
    lp = torch.log_softmax(sel, dim=-1).gather(-1, tgt[m][:, None])[:, 0]
    return lp


def save_adapter(model, out_dir: Path, base_id: str) -> Path:
    """Save the PEFT adapter (resume copy) and a vLLM copy with renamed keys; returns the vLLM dir."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    out_dir = Path(out_dir)
    peft_dir, vllm_dir = out_dir / "peft", out_dir / "vllm"
    model.save_pretrained(peft_dir)
    sd = get_peft_model_state_dict(model)
    ren = {}
    for k, v in sd.items():
        assert k.startswith("base_model.model.model.layers."), k
        ren["base_model.model.thinker." + k[len("base_model.model."):]] = v.detach().to("cpu").contiguous()
    vllm_dir.mkdir(parents=True, exist_ok=True)
    save_file(ren, str(vllm_dir / "adapter_model.safetensors"))
    cfg = json.load(open(peft_dir / "adapter_config.json"))
    cfg["target_modules"] = LORA_NAMES
    cfg["base_model_name_or_path"] = base_id
    json.dump(cfg, open(vllm_dir / "adapter_config.json", "w"), indent=1)
    return vllm_dir


def atomic_link(target: Path, link: Path):
    tmp = link.with_name(link.name + ".tmp")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(target, tmp)
    os.replace(tmp, link)


def rmtree_quiet(p: Path):
    shutil.rmtree(p, ignore_errors=True)
