"""Verl / Mint / GRPO trajectory conversion and parallel rollout helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Callable

from .client import AsyncDshRlClient, RolloutRequest, RolloutResult


def to_verl_sample(result: RolloutResult) -> dict[str, Any]:
    """Convert a `RolloutResult` into a Verl / Mint training sample dictionary.

    Guarantees exact alignment between `input_ids`, `attention_mask`, `loss_mask`,
    and `rollout_log_probs` so training consumes the exact rollout token stream with
    zero retokenization mismatch.
    """
    n = len(result.token_ids)
    loss_mask = list(result.loss_mask)
    logprobs = list(result.logprobs)
    if len(loss_mask) < n:
        loss_mask.extend([0] * (n - len(loss_mask)))
    if len(logprobs) < n:
        logprobs.extend([0.0] * (n - len(logprobs)))

    return {
        "trajectory_id": result.trajectory_id,
        "parent_trajectory_id": result.parent_trajectory_id,
        "fork_seq": result.fork_seq,
        "input_ids": result.token_ids,
        "attention_mask": [1] * n,
        "loss_mask": loss_mask[:n],
        "rollout_log_probs": logprobs[:n],
        "reward": result.reward,
        "stop_reason": result.stop_reason,
        "steps": result.steps,
        "tool_calls_count": result.tool_calls_count,
        "wall_ms": result.wall_ms,
        "usage": result.usage,
        "final_answer": result.final_answer,
        "messages": result.messages,
        "metadata": result.metadata,
    }


class VerlRolloutAdapter:
    """High-level Verl / Mint rollout driver built on `AsyncDshRlClient`."""

    def __init__(self, client: AsyncDshRlClient) -> None:
        self.client = client

    async def run_grpo_group(
        self,
        prompts: list[str],
        *,
        n_samples: int = 8,
        cwd: str = ".",
        temperature: float = 0.7,
        reward_fn: Callable[[RolloutResult], float] | None = None,
        **request_kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Generate `len(prompts) * n_samples` concurrent GRPO rollouts in one Rust daemon."""
        requests: list[RolloutRequest] = []
        for idx, prompt in enumerate(prompts):
            for sample_idx in range(n_samples):
                meta = dict(request_kwargs.get("metadata", {}))
                meta.update({"prompt_index": idx, "sample_index": sample_idx})
                kw = {k: v for k, v in request_kwargs.items() if k != "metadata"}
                requests.append(
                    RolloutRequest(
                        prompt=prompt,
                        cwd=cwd,
                        temperature=temperature,
                        metadata=meta,
                        **kw,
                    )
                )
        results = await self.client.run_batch(requests, reward_fn=reward_fn)
        return [to_verl_sample(r) for r in results]

    async def fork_grpo_branches(
        self,
        parent_log_path: str | Path,
        fork_seq: int,
        *,
        n_branches: int = 8,
        cwd: str = ".",
        temperature: float = 0.7,
        continuation_prompt: str | None = None,
        reward_fn: Callable[[RolloutResult], float] | None = None,
        **request_kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Deterministically fork `n_branches` parallel GRPO trajectories from `fork_seq`."""
        coros = []
        for branch_idx in range(n_branches):
            meta = dict(request_kwargs.get("metadata", {}))
            meta.update({"branch_index": branch_idx, "fork_seq": fork_seq})
            kw = {k: v for k, v in request_kwargs.items() if k != "metadata"}
            req = RolloutRequest(
                prompt=continuation_prompt or "",
                cwd=cwd,
                temperature=temperature,
                metadata=meta,
                **kw,
            )
            coros.append(
                self.client.fork(
                    parent_log_path,
                    fork_seq,
                    req,
                    continuation_prompt=continuation_prompt,
                )
            )
        results = await asyncio.gather(*coros)
        if reward_fn is not None:
            for r in results:
                r.reward = float(reward_fn(r))
        return [to_verl_sample(r) for r in results]
