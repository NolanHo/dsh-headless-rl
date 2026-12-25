"""Zero-dependency NDJSON RPC client driving a single long-lived `dsh-rl serve-rpc` Rust daemon.

One ~15-20 MB Rust process multiplexes hundreds of concurrent RL rollouts and GRPO forks
with zero Node.js / V8 memory overhead.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class RolloutRequest:
    """Parameters for a single headless RL rollout."""

    prompt: str
    cwd: str = "."
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    session_id: str | None = None
    session_log_path: str | None = None
    system_prompt: str | None = None
    temperature: float | None = 0.0
    top_p: float | None = None
    max_tokens: int | None = 8192
    seed: int | None = None
    max_steps: int = 64
    max_wall_ms: int = 600_000
    max_total_tokens: int = 1_000_000
    stream: bool = True
    logprobs: bool = True
    top_logprobs: int | None = None
    return_token_ids: bool = True
    reasoning_effort: str | None = None
    context_window: int | None = None
    compaction_trigger_tokens: int | None = None
    clear_thinking_on_new_turn: bool | None = None
    enable_tier_a: bool = True
    enable_tier_b: bool = True
    enable_sol_pi: bool = True
    hybrid_ptc: bool = True
    closed_book_mode: bool | None = None
    strict_rl_hygiene: bool | None = None
    plugins: dict[str, bool] = field(default_factory=dict)
    disable_plugins: list[str] = field(default_factory=list)
    enable_plugins: list[str] = field(default_factory=list)
    goal: str | None = None
    goal_max_rounds: int = 8
    skill_roots: list[str] = field(default_factory=list)
    extra_body: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_params(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": self.prompt,
            "cwd": self.cwd,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "max_steps": self.max_steps,
            "max_wall_ms": self.max_wall_ms,
            "max_total_tokens": self.max_total_tokens,
            "stream": self.stream,
            "logprobs": self.logprobs,
            "return_token_ids": self.return_token_ids,
            "enable_tier_a": self.enable_tier_a,
            "enable_tier_b": self.enable_tier_b,
            "enable_sol_pi": self.enable_sol_pi,
            "hybrid_ptc": self.hybrid_ptc,
            "goal_max_rounds": self.goal_max_rounds,
        }
        for key in (
            "model",
            "base_url",
            "api_key",
            "session_id",
            "session_log_path",
            "system_prompt",
            "top_p",
            "seed",
            "top_logprobs",
            "reasoning_effort",
            "context_window",
            "compaction_trigger_tokens",
            "clear_thinking_on_new_turn",
            "closed_book_mode",
            "strict_rl_hygiene",
            "goal",
        ):
            val = getattr(self, key)
            if val is not None:
                payload[key] = val
        if self.plugins:
            payload["plugins"] = self.plugins
        if self.disable_plugins:
            payload["disable_plugins"] = self.disable_plugins
        if self.enable_plugins:
            payload["enable_plugins"] = self.enable_plugins
        if self.skill_roots:
            payload["skill_roots"] = self.skill_roots
        if self.extra_body:
            payload["extra_body"] = self.extra_body
        if self.env:
            payload["env"] = self.env
        if self.metadata:
            payload["metadata"] = self.metadata
        return payload


@dataclass
class RolloutResult:
    """Normalized RL trajectory returned by `dsh-rl` (mirrors `VerlTrajectoryRecord`)."""

    trajectory_id: str
    model: str
    cwd: str
    stop_reason: str
    steps: int
    tool_calls_count: int
    wall_ms: int
    usage: dict[str, Any]
    token_ids: list[int]
    logprobs: list[float]
    loss_mask: list[int]
    step_traces: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    final_answer: str | None = None
    reward: float | None = None
    parent_trajectory_id: str | None = None
    fork_seq: int | None = None
    metadata: Any = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RolloutResult:
        return cls(
            trajectory_id=data["trajectory_id"],
            model=data["model"],
            cwd=data["cwd"],
            stop_reason=data["stop_reason"],
            steps=int(data.get("steps", 0)),
            tool_calls_count=int(data.get("tool_calls_count", 0)),
            wall_ms=int(data.get("wall_ms", 0)),
            usage=dict(data.get("usage", {})),
            token_ids=list(data.get("token_ids", [])),
            logprobs=list(data.get("logprobs", [])),
            loss_mask=list(data.get("loss_mask", [])),
            step_traces=list(data.get("step_traces", [])),
            messages=list(data.get("messages", [])),
            final_answer=data.get("final_answer"),
            reward=data.get("reward"),
            parent_trajectory_id=data.get("parent_trajectory_id"),
            fork_seq=data.get("fork_seq"),
            metadata=data.get("metadata"),
            raw=data,
        )


def resolve_binary(binary: str | Path | None = None) -> str:
    """Locate the `dsh-rl` binary from explicit path, env var, or PATH."""
    if binary is not None:
        return str(binary)
    env_bin = os.environ.get("DSH_RL_BIN")
    if env_bin:
        return env_bin
    found = shutil.which("dsh-rl")
    if found:
        return found
    raise FileNotFoundError(
        "dsh-rl binary not found; pass binary=..., set DSH_RL_BIN, or build via `cargo build --release`"
    )


class DshRlClient:
    """Thread-safe synchronous client over a single persistent `dsh-rl serve-rpc` daemon."""

    def __init__(
        self,
        binary: str | Path | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_concurrent: int = 64,
        extra_args: list[str] | None = None,
    ) -> None:
        bin_path = resolve_binary(binary)
        cmd = [bin_path, "serve-rpc", "--max-concurrent", str(max_concurrent)]
        if base_url:
            cmd.extend(["--base-url", base_url])
        if api_key:
            cmd.extend(["--api-key", api_key])
        if model:
            cmd.extend(["--model", model])
        if extra_args:
            cmd.extend(extra_args)

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, tuple[threading.Event, list[Any]]] = {}
        self._closed = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            rpc_id = msg.get("id")
            if not rpc_id:
                continue
            with self._pending_lock:
                entry = self._pending.pop(rpc_id, None)
            if entry is not None:
                ev, slot = entry
                slot.append(msg)
                ev.set()

        # Wake any waiting callers if daemon exited unexpectedly.
        with self._pending_lock:
            for ev, slot in self._pending.values():
                slot.append({"error": "dsh-rl serve-rpc closed stdout unexpectedly"})
                ev.set()
            self._pending.clear()

    def call(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        if self._closed:
            raise RuntimeError("DshRlClient is closed")
        rpc_id = str(uuid.uuid4())
        ev = threading.Event()
        slot: list[Any] = []
        with self._pending_lock:
            self._pending[rpc_id] = (ev, slot)

        payload = json.dumps({"id": rpc_id, "method": method, "params": params or {}}) + "\n"
        with self._write_lock:
            assert self._proc.stdin is not None
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()

        if not ev.wait(timeout=timeout):
            with self._pending_lock:
                self._pending.pop(rpc_id, None)
            raise TimeoutError(f"RPC {method} timed out after {timeout}s")

        resp = slot[0]
        if resp.get("error"):
            raise RuntimeError(f"dsh-rl RPC {method} failed: {resp['error']}")
        return resp.get("result")

    def health(self) -> dict[str, Any]:
        return self.call("health")

    def list_plugins(self) -> list[dict[str, Any]]:
        """Return the catalog of all individually toggleable plugins for RL ablation."""
        return self.call("plugins.list")

    def run(self, request: RolloutRequest, timeout: float | None = None) -> RolloutResult:
        res = self.call("rollout.run", request.to_params(), timeout=timeout)
        return RolloutResult.from_dict(res)

    def fork(
        self,
        parent_log_path: str | Path,
        fork_seq: int,
        request: RolloutRequest,
        *,
        continuation_prompt: str | None = None,
        timeout: float | None = None,
    ) -> RolloutResult:
        params = request.to_params()
        params["parent_log_path"] = str(parent_log_path)
        params["fork_seq"] = fork_seq
        if continuation_prompt is not None:
            params["continuation_prompt"] = continuation_prompt
        res = self.call("rollout.fork", params, timeout=timeout)
        return RolloutResult.from_dict(res)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()
            self._proc.wait(timeout=5)
        for pipe in (self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def __enter__(self) -> DshRlClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class AsyncDshRlClient:
    """Asyncio client multiplexing many concurrent RL rollouts over one `dsh-rl serve-rpc` daemon."""

    def __init__(
        self,
        binary: str | Path | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_concurrent: int = 64,
        extra_args: list[str] | None = None,
    ) -> None:
        self._bin = resolve_binary(binary)
        self._cmd = [self._bin, "serve-rpc", "--max-concurrent", str(max_concurrent)]
        if base_url:
            self._cmd.extend(["--base-url", base_url])
        if api_key:
            self._cmd.extend(["--api-key", api_key])
        if model:
            self._cmd.extend(["--model", model])
        if extra_args:
            self._cmd.extend(extra_args)
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Future[Any]] = {}

    async def start(self) -> AsyncDshRlClient:
        if self._proc is not None:
            return self
        self._proc = await asyncio.create_subprocess_exec(
            *self._cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=64 * 1024 * 1024,
        )
        self._reader_task = asyncio.create_task(self._read_loop())
        return self

    async def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            raw = await self._proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            rpc_id = msg.get("id")
            fut = self._pending.pop(rpc_id, None) if rpc_id else None
            if fut and not fut.done():
                if msg.get("error"):
                    fut.set_exception(RuntimeError(str(msg["error"])))
                else:
                    fut.set_result(msg.get("result"))

        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(RuntimeError("dsh-rl serve-rpc closed stdout"))
        self._pending.clear()

    async def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if self._proc is None:
            await self.start()
        assert self._proc is not None and self._proc.stdin is not None
        rpc_id = str(uuid.uuid4())
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[rpc_id] = fut

        payload = (json.dumps({"id": rpc_id, "method": method, "params": params or {}}) + "\n").encode()
        async with self._write_lock:
            self._proc.stdin.write(payload)
            await self._proc.stdin.drain()
        return await fut

    async def health(self) -> dict[str, Any]:
        return await self.call("health")

    async def list_plugins(self) -> list[dict[str, Any]]:
        """Return the catalog of all individually toggleable plugins for RL ablation."""
        return await self.call("plugins.list")

    async def run(self, request: RolloutRequest) -> RolloutResult:
        return RolloutResult.from_dict(await self.call("rollout.run", request.to_params()))

    async def run_batch(
        self,
        requests: list[RolloutRequest],
        reward_fn: Callable[[RolloutResult], float] | None = None,
    ) -> list[RolloutResult]:
        results = await asyncio.gather(*(self.run(req) for req in requests))
        if reward_fn is not None:
            for r in results:
                r.reward = float(reward_fn(r))
        return list(results)

    async def fork(
        self,
        parent_log_path: str | Path,
        fork_seq: int,
        request: RolloutRequest,
        *,
        continuation_prompt: str | None = None,
    ) -> RolloutResult:
        params = request.to_params()
        params["parent_log_path"] = str(parent_log_path)
        params["fork_seq"] = fork_seq
        if continuation_prompt is not None:
            params["continuation_prompt"] = continuation_prompt
        return RolloutResult.from_dict(await self.call("rollout.fork", params))

    async def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.stdin:
            self._proc.stdin.close()
        self._proc.terminate()
        try:
            await asyncio.wait_for(self._proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            self._proc.kill()
        if self._reader_task:
            self._reader_task.cancel()
        self._proc = None

    async def __aenter__(self) -> AsyncDshRlClient:
        return await self.start()

    async def __aexit__(self, *_: Any) -> None:
        await self.close()
