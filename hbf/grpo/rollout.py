"""Run episodes against a vLLM OpenAI server (base model or a served LoRA adapter).

`run_episode`: reset, alternate agent step / env step until done;
an episode whose model call fails after retries is abandoned and counted as a failure. The agent is the
chat-completions call itself: the policy renders through the server's chat template, so rollouts and the
HF trainer (hbf/sft/model.py) share one template (configs/eval/chat_templates/qwen2.5-omni-7b.jinja).
"""
from __future__ import annotations

import asyncio
import time

from hbf.envs.env import Episode, QAEnv, to_openai
from hbf.grpo.reward import correct, episode_reward


MAX_MODEL_CALLS = 16  # agentic episodes: requests (+ unserved ones) + up to 7 tool rounds


def env_for(envs: dict, task: dict):
    """QA envs are keyed by cond_tag, agentic ones (hbf.envs.env_agentic) by (bed, cond_tag)."""
    return envs[(task["bed"], task["cond_tag"])] if "bed" in task else envs[task["cond_tag"]]


async def run_episode(client, model: str, env: QAEnv, task: dict, gen: dict, seed: int | None,
                      sem: asyncio.Semaphore, lam: float, prefix_state: str | None = None,
                      lock: bool = False) -> Episode:
    """lock (round 5 baselines, hbf.evaluate.eval_agentic --lock-requests): a FIXED request policy. The episode starts from
    the servable part of `prefix_state` (hbf.envs.env_agentic.forced_subset; ep.forced_missing = the letters skipped)
    and every further request is refused (ep.locked, ep.refused). gen["extra_body"] is passed to the server."""
    if lock:
        from hbf.envs.env_agentic import forced_subset
        ep, missing = forced_subset(env, task, prefix_state or "none")
        ep.locked, ep.refused, ep.forced_missing = True, 0, "".join(missing)
    else:
        ep = env.forced(task, prefix_state) if prefix_state else env.reset(task)
    ep.vllm_logprobs = []
    ep.error = None
    while not ep.done:
        if len(ep.vllm_logprobs) >= MAX_MODEL_CALLS:
            ep.done = True
            break
        msgs = to_openai(ep.messages)
        for attempt in range(3):
            try:
                async with sem:
                    resp = await client.chat.completions.create(
                        model=model, messages=msgs, temperature=gen["temperature"], top_p=gen.get("top_p", 1.0),
                        max_tokens=gen["max_tokens"], seed=seed, logprobs=True, extra_body=gen.get("extra_body"))
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    ep.error = f"{type(e).__name__}: {e}"[:300]
                    ep.done = True
                    break
                await asyncio.sleep(3)
        if ep.error:
            break
        ch = resp.choices[0]
        lp = [t.logprob for t in (ch.logprobs.content or [])] if ch.logprobs else []
        ep.vllm_logprobs.append({"sum": float(sum(lp)), "n": len(lp), "finish": ch.finish_reason})
        env.step(ep, task, reply_text(ch.message))
    if hasattr(env, "correct"):  # agentic envs score their own episodes (hbf.grpo.reward_agentic)
        ep.correct = bool(not ep.error and env.correct(ep, task))
    else:
        ep.correct = bool(ep.answer is not None and correct(ep.answer, task["rec"]["reference"]))
    ep.reward = episode_reward(ep.correct, ep.n_requests, lam) if not ep.error else 0.0
    if getattr(ep, "cost", None) is not None and not ep.error:  # per-request prices (+ voi charge), hbf.envs.env_agentic
        ep.reward = float(ep.correct) - ep.cost
    return ep


def reply_text(msg) -> str:
    """The reply as raw text. Round 5 (B3 cascade, dry run 11196349): a server started with a tool-call / reasoning parser
    (Qwen3.8-27B: qwen3_coder + qwen3) moves the calls into message.tool_calls and, with thinking off, can return the
    whole reply as reasoning_content; both are put back as text (calls in the canonical <tool_call> JSON rendering).
    Servers without parsers (every Qwen2.5-Omni run) return content only, unchanged."""
    text = msg.content or ""
    if not text.strip():
        text = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    tcs = getattr(msg, "tool_calls", None) or []
    if tcs:
        from hbf.envs.env_agentic import tool_call_text
        text = "\n".join([text.strip()] if text.strip() else []
                         + [tool_call_text(tc.function.name, tc.function.arguments) for tc in tcs])
    return text


async def run_many(base_url: str, model: str, envs: dict, jobs: list, gen: dict, lam: float,
                   concurrency: int = 64, lock: bool = False) -> list[Episode]:
    """jobs: [(task, seed, prefix_state|None)] -> episodes in the same order."""
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=base_url, api_key="local", timeout=900)
    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()
    eps = await asyncio.gather(*[run_episode(client, model, env_for(envs, t), t, gen, s, sem, lam, ps, lock)
                                 for t, s, ps in jobs])
    await client.close()
    n_err = sum(e.error is not None for e in eps)
    print(f"[rollout] {len(eps)} episodes in {time.time() - t0:.0f}s ({n_err} errors)", flush=True)
    return eps


def episode_row(ep: Episode, task: dict) -> dict:
    rec = task["rec"]
    extra = {}
    if "bed" in task:
        extra = {"bed": task["bed"], "actual_calls": getattr(ep, "actual_calls", None),
                 "tool_errors": getattr(ep, "tool_errors", None)}
    return {**extra, "task_id": ep.task_id, "item_id": ep.item_id, "cond_tag": ep.cond_tag, "condition": rec["condition"],
            "severity": rec["severity"], "vc_model": rec["vc_model"], "source": rec["source"],
            "state": ep.state, "n_requests": ep.n_requests, "answer": ep.answer, "correct": ep.correct,
            "reward": ep.reward, "turns": ep.turns, "error": ep.error,
            "vllm_logprobs": getattr(ep, "vllm_logprobs", None)}
