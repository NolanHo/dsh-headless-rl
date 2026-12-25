"""End-to-end tests for Python Verl/Mint bridge against `dsh-rl serve-rpc` + mock vLLM SSE server."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

from dsh_headless_rl import (
    AsyncDshRlClient,
    DshRlClient,
    RolloutRequest,
    VerlRolloutAdapter,
    to_verl_sample,
)


class _MockVllmServer(http.server.ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], handler_cls: type[http.server.BaseHTTPRequestHandler]) -> None:
        super().__init__(server_address, handler_cls)
        self.tool_names_lock = threading.Lock()
        self.last_tool_names: list[str] = []


class _MockVllmHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        messages = body.get("messages", [])
        tools = body.get("tools", [])
        tool_names = [
            t.get("function", {}).get("name", "")
            for t in tools
            if isinstance(t, dict)
        ]
        if isinstance(self.server, _MockVllmServer):
            with self.server.tool_names_lock:
                self.server.last_tool_names = tool_names
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        stream = bool(body.get("stream", True))

        if not has_tool_result:
            # Step 1: request official DSH `write` tool call with exact vLLM token_ids + logprobs
            prompt_tids = [101, 102, 103, 104]
            resp_tids = [201, 202, 203]
            resp_lps = [-0.11, -0.22, -0.33]
            tool_args = json.dumps({"file_path": "hello.txt", "content": "from-rl-tool\n"})
            if stream:
                self._send_sse(
                    [
                        {
                            "id": "chatcmpl-step1",
                            "prompt_token_ids": prompt_tids,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "reasoning_content": "Let me create hello.txt.",
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_write_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "write",
                                                    "arguments": tool_args,
                                                },
                                            }
                                        ],
                                    },
                                    "token_ids": resp_tids,
                                    "logprobs": {
                                        "content": [
                                            {"token_id": tid, "logprob": lp}
                                            for tid, lp in zip(resp_tids, resp_lps)
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                            "usage": {"prompt_tokens": 4, "completion_tokens": 3},
                        }
                    ]
                )
                return
        else:
            # Step 2: prefix extends turn 1 ([101..104, 201..203] + tool observation [301, 302])
            prompt_tids = [101, 102, 103, 104, 201, 202, 203, 301, 302]
            resp_tids = [401, 402]
            resp_lps = [-0.05, -0.02]
            if stream:
                self._send_sse(
                    [
                        {
                            "id": "chatcmpl-step2",
                            "prompt_token_ids": prompt_tids,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "content": "Created hello.txt successfully.",
                                    },
                                    "token_ids": resp_tids,
                                    "logprobs": {
                                        "content": [
                                            {"token_id": tid, "logprob": lp}
                                            for tid, lp in zip(resp_tids, resp_lps)
                                        ]
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 9, "completion_tokens": 2},
                        }
                    ]
                )
                return

        self.send_response(400)
        self.end_headers()

    def _send_sse(self, events: list[dict[str, object]]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for ev in events:
            line = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
            self.wfile.write(line)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestVerlBridge(unittest.TestCase):
    server: _MockVllmServer
    thread: threading.Thread
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _MockVllmServer(("127.0.0.1", 0), _MockVllmHandler)
        port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def _binary(self) -> str:
        env = os.environ.get("DSH_RL_BIN")
        if env:
            return env
        repo_root = Path(__file__).resolve().parents[3]
        for profile in ("release", "debug"):
            cand = repo_root / "target" / profile / "dsh-rl"
            if cand.exists():
                return str(cand)
        self.skipTest("dsh-rl binary not built yet")
        return ""

    def test_sync_client_rollout_and_verl_stitching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "episode.v4.jsonl.zstd"
            with DshRlClient(
                self._binary(),
                base_url=self.base_url,
                api_key="test-key",
                model="mock-vllm",
            ) as client:
                health = client.health()
                self.assertTrue(health.get("ok"))

                res = client.run(
                    RolloutRequest(
                        prompt="Write hello.txt",
                        cwd=tmp,
                        session_log_path=str(log_path),
                    )
                )
                self.assertEqual(res.stop_reason, "completed")
                self.assertEqual(res.steps, 2)
                self.assertEqual(res.tool_calls_count, 1)
                self.assertEqual(res.final_answer, "Created hello.txt successfully.")
                self.assertTrue((Path(tmp) / "hello.txt").exists())
                self.assertTrue(log_path.exists())

                sample = to_verl_sample(res)
                self.assertEqual(
                    sample["input_ids"],
                    [101, 102, 103, 104, 201, 202, 203, 301, 302, 401, 402],
                )
                self.assertEqual(
                    sample["loss_mask"],
                    [0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1],
                )
                self.assertEqual(
                    sample["rollout_log_probs"],
                    [0.0, 0.0, 0.0, 0.0, -0.11, -0.22, -0.33, 0.0, 0.0, -0.05, -0.02],
                )
                with self.server.tool_names_lock:
                    default_tools = set(self.server.last_tool_names)
                for expected in ("read", "write", "edit", "apply_patch", "todo_write", "run_code", "goal"):
                    self.assertIn(expected, default_tools)

                # Toggle hybrid_ptc=False: removes `run_code` while keeping Tier B (`goal`) active
                res_no_ptc = client.run(
                    RolloutRequest(
                        prompt="Write hello.txt without PTC",
                        cwd=tmp,
                        hybrid_ptc=False,
                    )
                )
                self.assertEqual(res_no_ptc.stop_reason, "completed")
                with self.server.tool_names_lock:
                    no_ptc_tools = set(self.server.last_tool_names)
                self.assertNotIn("run_code", no_ptc_tools)
                self.assertIn("goal", no_ptc_tools)
                self.assertIn("write", no_ptc_tools)

    def test_per_plugin_ablation_catalog_leave_one_out_additive_and_unknown_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with DshRlClient(
                self._binary(),
                base_url=self.base_url,
                api_key="test-key",
                model="mock-vllm",
            ) as client:
                catalog = client.list_plugins()
                self.assertEqual(len(catalog), 17)
                ids = {entry["id"] for entry in catalog}
                for expected_id in (
                    "bash",
                    "jobs",
                    "fs",
                    "apply_patch",
                    "search",
                    "todo",
                    "admission",
                    "thrash_guard",
                    "spill_policy",
                    "micro_compact",
                    "compaction",
                    "code_structure",
                    "subagent",
                    "ptc",
                    "skills",
                    "mcp",
                    "goal",
                ):
                    self.assertIn(expected_id, ids)

                # Leave-one-out ablation: remove 5 tool-bearing plugins while keeping core fs/bash/search/ptc
                res_loo = client.run(
                    RolloutRequest(
                        prompt="Write hello.txt with leave-one-out ablation",
                        cwd=tmp,
                        disable_plugins=[
                            "code_structure",
                            "subagent",
                            "goal",
                            "todo",
                            "apply_patch",
                        ],
                    )
                )
                self.assertEqual(res_loo.stop_reason, "completed")
                with self.server.tool_names_lock:
                    loo_tools = set(self.server.last_tool_names)
                for removed in (
                    "code_structure",
                    "subagent",
                    "wait_agent",
                    "list_agents",
                    "goal",
                    "todo_write",
                    "apply_patch",
                ):
                    self.assertNotIn(removed, loo_tools)
                for kept in ("read", "write", "edit", "bash", "run_code", "glob", "grep"):
                    self.assertIn(kept, loo_tools)
                self.assertIsInstance(res_loo.metadata, dict)
                ablation_loo = res_loo.metadata["ablation"]
                self.assertEqual(
                    set(ablation_loo["disabled_plugins"]),
                    {"code_structure", "subagent", "goal", "todo", "apply_patch"},
                )

                # Additive ablation: disable all Tier A + B, then enable ONLY `ptc` and `admission`
                res_add = client.run(
                    RolloutRequest(
                        prompt="Write hello.txt with additive ablation",
                        cwd=tmp,
                        enable_tier_a=False,
                        enable_tier_b=False,
                        enable_plugins=["ptc", "admission"],
                    )
                )
                self.assertEqual(res_add.stop_reason, "completed")
                with self.server.tool_names_lock:
                    add_tools = set(self.server.last_tool_names)
                self.assertIn("run_code", add_tools)
                self.assertIn("write", add_tools)
                for excluded in ("code_structure", "subagent", "wait_agent", "list_agents", "goal", "skill"):
                    self.assertNotIn(excluded, add_tools)
                ablation_add = res_add.metadata["ablation"]
                self.assertIn("ptc", ablation_add["active_plugins"])
                self.assertIn("admission", ablation_add["active_plugins"])
                self.assertIn("subagent", ablation_add["disabled_plugins"])
                self.assertIn("goal", ablation_add["disabled_plugins"])

                # Unknown plugin ID fails loud
                with self.assertRaises(RuntimeError) as ctx:
                    client.run(
                        RolloutRequest(
                            prompt="Should fail on unknown plugin",
                            cwd=tmp,
                            disable_plugins=["typo_plugin"],
                        )
                    )
                self.assertIn("unknown plugin", str(ctx.exception))

    def test_async_grpo_batch_and_fork(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                parent_log = Path(tmp) / "parent.v4.jsonl.zstd"
                async with AsyncDshRlClient(
                    self._binary(),
                    base_url=self.base_url,
                    api_key="test-key",
                    model="mock-vllm",
                    max_concurrent=16,
                ) as client:
                    adapter = VerlRolloutAdapter(client)
                    # First create parent log
                    parent = await client.run(
                        RolloutRequest(
                            prompt="Write hello.txt",
                            cwd=tmp,
                            session_log_path=str(parent_log),
                        )
                    )
                    self.assertEqual(parent.stop_reason, "completed")

                    # Run 8 concurrent GRPO samples in a single Rust daemon
                    batch = await adapter.run_grpo_group(
                        ["Prompt A", "Prompt B"],
                        n_samples=4,
                        cwd=tmp,
                        reward_fn=lambda r: 1.0 if r.stop_reason == "completed" else 0.0,
                    )
                    self.assertEqual(len(batch), 8)
                    self.assertTrue(all(s["reward"] == 1.0 for s in batch))

                    # Deterministically fork 4 branches right after tool/result (seq 6)
                    branches = await adapter.fork_grpo_branches(
                        parent_log,
                        fork_seq=6,
                        n_branches=4,
                        cwd=tmp,
                        reward_fn=lambda r: 1.0 if r.final_answer else 0.0,
                    )
                    self.assertEqual(len(branches), 4)
                    for b in branches:
                        self.assertEqual(b["parent_trajectory_id"], parent.trajectory_id)
                        self.assertEqual(b["fork_seq"], 6)
                        self.assertEqual(b["reward"], 1.0)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
