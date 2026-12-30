# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Executor capability, registration gating, standalone smoke, and fatal-error invariants."""

from __future__ import annotations

import asyncio
import queue
import threading
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.config.types import (
    DecodeBatch,
    DecodeResult,
    ExecutorFatalError,
    GenerateConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    PrefillBatch,
    PrefillResult,
    RuntimeConfig,
)
from pypto_serving.model.common.executor.executor import ModelExecutor
from pypto_serving.model.registry import CacheOffloadHook, ModelRegistration
from pypto_serving.serving.engine.async_engine import AsyncLLMEngine, EngineConfig, ReplicaEngineCore
from pypto_serving.serving.reasoning import OutputParserSpec
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities, sampling_capabilities
from pypto_serving.serving.server.ipc import (
    PLACEHOLDER_TOKEN,
    DecodeRequest,
    NewRequestData,
    PrefillRequest,
    ReleaseResult,
    ShutdownCommand,
    StepCommand,
    StepResult,
    decode_result,
    encode_command,
)
from pypto_serving.serving.server.server import ChatCompletionRequest, ChatMessage, ServingServer
from pypto_serving.serving.server.serving_worker import WorkerProcess


class _StandaloneExecutor(ModelExecutor):
    """Minimal standalone ModelExecutor without PyptoExecutor or ModelRunner."""

    def __init__(
        self,
        *,
        async_mode: bool = False,
        fail_dispatch_step: int | None = None,
        fail_reclaim_step: int | None = None,
    ):
        super().__init__()
        self.async_mode = async_mode
        self.fail_dispatch_step = fail_dispatch_step
        self.fail_reclaim_step = fail_reclaim_step
        self.dispatch_calls = 0
        self.prepared_slots: list[int] = []
        self.released_ids: list[str] = []

    @property
    def supports_device_embedding(self) -> bool:
        return True

    @property
    def supports_device_sampling(self) -> bool:
        return True

    @property
    def supports_async_decode_prepare(self) -> bool:
        return self.async_mode or self.fail_dispatch_step is not None or self.fail_reclaim_step is not None

    @property
    def supports_async_decode_reclaim(self) -> bool:
        return self.supports_async_decode_prepare

    @property
    def supports_async_finished_release(self) -> bool:
        return self.async_mode

    def prepared_decode_requires_token(self, prepared: object) -> bool:
        return False

    def prepare_decode(self, model, batch: DecodeBatch, *, buffer_slot: int) -> object:
        self.prepared_slots.append(buffer_slot)
        return batch.prepared_step_id

    def dispatch_prepared_decode(self, model, batch: DecodeBatch, prepared: object) -> object:
        self.dispatch_calls += 1
        if self.fail_dispatch_step == prepared:
            raise ExecutorFatalError(f"dispatch fatal on step {prepared}")
        return (prepared, len(batch.request_ids))

    def reclaim_prepared_decode(self, pending: object) -> DecodeResult:
        step_id, count = pending
        if self.fail_reclaim_step == step_id:
            raise ExecutorFatalError(f"reclaim fatal on step {step_id}")
        return DecodeResult(hidden_states=None, logits=None, sampled_token_ids=torch.full((count,), 10 + step_id))

    def run_prefill(self, model, batch: PrefillBatch) -> PrefillResult:
        return PrefillResult(last_hidden=None, logits=None, sampled_token_ids=torch.full((len(batch.request_ids),), 7))

    def run_decode(self, model, batch: DecodeBatch) -> DecodeResult:
        return DecodeResult(hidden_states=None, logits=None, sampled_token_ids=torch.full((len(batch.request_ids),), 8))

    def release_finished_requests(self, request_ids) -> None:
        self.released_ids.extend(request_ids)


def _make_worker(executor: ModelExecutor) -> WorkerProcess:
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True, executor_kwargs={})
    worker._sampling_capabilities = SamplingCapabilities()
    worker.input_queue = queue.Queue()
    worker.output_queue = queue.Queue()
    worker.profile_output_queue = None
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = executor
    worker.sampler = None
    worker.model_record = SimpleNamespace(
        config=SimpleNamespace(vocab_size=32),
        runtime_model=SimpleNamespace(runtime=SimpleNamespace(device="cpu")),
        tokenizer=None,
    )
    worker._req_cache, worker._last_tokens, worker._constraint_states = {}, {}, {}
    worker._accepted_output_lengths = {}
    worker._xgrammar_provider = worker._eplb_reclaim_error = worker._executor_fatal_error = None
    worker._decode_metrics = None
    return worker


def test_registry_drives_serving_capabilities_without_core_edits(monkeypatch):
    import pypto_serving.model.registry as registry

    synthetic = ModelRegistration(
        name="synthetic_a5",
        family="synthetic_a5",
        executor_cls="SyntheticA5Executor",
        parser_id="synthetic_parser",
        parser_supports_tool_calls=True,
        parser_supports_response_format=True,
        parser_constrains_serial_tool_calls=True,
        constraint_format_id="synthetic_parser",
        supports_host_build_graph=True,
        requires_homogeneous_prefill_decode=True,
        max_batched_tokens_per_partition=2048,
        cache_offload=CacheOffloadHook(
            factory_target="unused:factory",
            prefix_cacheable_only=True,
            supports_ssd_offload=True,
            ssd_platforms=("a5",),
        ),
        sampling_capabilities=lambda num_spec: SamplingCapabilities(
            top_p_on_device=True,
            supports_top_k=False,
            supports_stochastic_speculation=num_spec > 0,
            constraint_mode="host" if num_spec == 0 else "none",
        ),
    )
    orig = registry.discover_registrations
    monkeypatch.setattr(registry, "discover_registrations", lambda: (*orig(), synthetic))
    monkeypatch.setattr(
        "pypto_serving.serving.server.server.importlib.util.find_spec",
        lambda name: object() if name == "xgrammar" else None,
    )

    resolved = EngineConfig(
        executor_cls="SyntheticA5Executor",
        platform="a5",
        max_num_scheduled_tokens=8192,
        enable_prefix_cache=True,
        runtime_config=RuntimeConfig(
            chip_runtime="host_build_graph",
            max_num_batched_tokens=4096,
            kv_cache_groups=(KVCacheGroupSpec("main", (0,), KVCacheSpec(16, 1, 1), 4, 8, 2, prefix_cacheable=True),),
        ),
    ).resolve_runtime_config()
    assert resolved.requires_homogeneous_prefill_decode is True
    assert (resolved.max_num_batched_tokens_per_partition, resolved.max_num_batched_tokens) == (2048, 4096)
    assert resolved.max_prefill_tokens_per_request == 2048
    assert sampling_capabilities("SyntheticA5Executor", 0).constraint_mode == "host"
    assert sampling_capabilities("SyntheticA5Executor", 5).constraint_mode == "none"

    with pytest.raises(ValueError, match="SSD offload requires a supported executor/platform"):
        ReplicaEngineCore(
            EngineConfig(
                executor_cls="SyntheticA5Executor",
                platform="a3",
                enable_prefix_cache=True,
                runtime_config=RuntimeConfig(kv_offload_bytes=1 << 20, kv_ssd_bytes=1 << 20, kv_ssd_path="/tmp/ssd"),
            ),
            SimpleNamespace(),
        )
    with pytest.raises(ValueError, match="HBG is unsupported"):
        EngineConfig(
            executor_cls="UnknownExecutor",
            runtime_config=RuntimeConfig(chip_runtime="host_build_graph"),
        ).resolve_runtime_config()

    seen: list[dict[str, object]] = []
    engine = SimpleNamespace(
        tokenizer=SimpleNamespace(
            output_parser_id="synthetic_parser",
            apply_chat_template=lambda _m, **kw: (seen.append(kw), "prompt")[1],
        ),
        config=SimpleNamespace(
            executor_cls="SyntheticA5Executor",
            runtime_config=RuntimeConfig(num_speculative_tokens=0),
            model_dir="/unused",
        ),
    )
    server = ServingServer(engine, "synthetic", GenerateConfig())
    server._apply_chat_template([ChatMessage(role="user", content="hi")], response_format={"type": "json_object"})
    assert seen[-1]["response_format"] == {"type": "json_object"}
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], response_format={"type": "json_object"})
    assert server._constraint_spec(req, OutputParserSpec("synthetic_parser", "content")).format_id == "synthetic_parser"
    engine.config.runtime_config = RuntimeConfig(num_speculative_tokens=5)
    with pytest.raises(ValueError, match="unavailable"):
        server._constraint_spec(req, OutputParserSpec("synthetic_parser", "content"))

    core = ReplicaEngineCore(
        EngineConfig(
            executor_cls="SyntheticA5Executor",
            platform="a5",
            max_num_scheduled_tokens=8192,
            runtime_config=RuntimeConfig(max_num_batched_tokens=4096),
        ),
        SimpleNamespace(),
    )
    assert core.scheduler.config.max_num_scheduled_tokens == 2048


def test_standalone_executor_runs_serial_worker_loop():
    executor = _StandaloneExecutor()
    worker = _make_worker(executor)
    worker.input_queue.put(encode_command(StepCommand([NewRequestData("r1", [1, 2], 0.0, 1.0, None)], [PrefillRequest("r1", [1, 2], 0, [])], [], [], 1)))
    worker.input_queue.put(encode_command(StepCommand([], [], [DecodeRequest("r1", 7, 3, [])], [], 2)))
    worker.input_queue.put(encode_command(StepCommand([], [], [], ["r1"], 3)))
    worker.input_queue.put(encode_command(ShutdownCommand()))
    worker._serial_busy_loop()
    msgs = [decode_result(worker.output_queue.get_nowait()) for _ in range(worker.output_queue.qsize())]
    assert [type(m) for m in msgs] == [StepResult, StepResult, ReleaseResult, StepResult]
    assert msgs[0].new_tokens == {"r1": [7]} and msgs[1].new_tokens == {"r1": [8]}
    assert msgs[2].request_ids == ["r1"] and executor.released_ids == ["r1"]


def test_standalone_executor_async_pipeline_preserves_order_and_release():
    executor = _StandaloneExecutor(async_mode=True)
    worker = _make_worker(executor)
    worker._req_cache = {
        "a": NewRequestData("a", [1], 0.0, 1.0, None),
        "b": NewRequestData("b", [2], 0.0, 1.0, None),
    }
    thread = threading.Thread(target=worker._pipelined_busy_loop, daemon=True)
    thread.start()
    try:
        for step_id, finished in ((1, []), (2, ["b"]), (3, [])):
            worker.input_queue.put(
                encode_command(StepCommand([], [], [DecodeRequest("a", PLACEHOLDER_TOKEN, 2 + step_id, [])], finished, step_id))
            )
        worker.input_queue.put(encode_command(ShutdownCommand()))
        thread.join(timeout=5)
        assert not thread.is_alive()
    finally:
        thread.join(timeout=5)

    msgs = [decode_result(worker.output_queue.get_nowait()) for _ in range(worker.output_queue.qsize())]
    assert [type(m) for m in msgs] == [StepResult, ReleaseResult, StepResult, StepResult]
    assert [m.step_id for m in msgs] == [1, 2, 2, 3]
    assert [m.new_tokens for m in msgs if isinstance(m, StepResult)] == [{"a": [11]}, {"a": [12]}, {"a": [13]}]
    assert msgs[1].request_ids == ["b"] and executor.released_ids == ["b"]
    assert executor.prepared_slots == [1, 0, 1]


@pytest.mark.parametrize("fail_stage", ["dispatch", "reclaim"])
def test_executor_fatal_error_latches_and_blocks_followup_compute(fail_stage: str):
    executor = _StandaloneExecutor(
        fail_dispatch_step=1 if fail_stage == "dispatch" else None,
        fail_reclaim_step=1 if fail_stage == "reclaim" else None,
    )
    worker = _make_worker(executor)
    worker._req_cache = {"a": NewRequestData("a", [1], 0.0, 1.0, None)}
    thread = threading.Thread(target=worker._pipelined_busy_loop, daemon=True)
    thread.start()
    try:
        for step_id in (1, 2):
            worker.input_queue.put(encode_command(StepCommand([], [], [DecodeRequest("a", PLACEHOLDER_TOKEN, 2 + step_id, [])], [], step_id)))
        r1 = decode_result(worker.output_queue.get(timeout=5))
        r2 = decode_result(worker.output_queue.get(timeout=5))
        worker.input_queue.put(encode_command(StepCommand([], [], [], ["a"], 3)))
        worker.input_queue.put(encode_command(ShutdownCommand()))
        thread.join(timeout=5)
        assert not thread.is_alive()
    finally:
        thread.join(timeout=5)

    assert r1.step_id == 1 and r1.executor_fatal is True and fail_stage in r1.error
    if fail_stage == "dispatch":
        assert r2.step_id == 2 and r2.executor_fatal is True and executor.dispatch_calls == 1
    assert worker._executor_fatal_error is not None
    cleanup = [decode_result(worker.output_queue.get(timeout=5)) for _ in range(worker.output_queue.qsize())]
    assert [type(m) for m in cleanup] == [ReleaseResult, StepResult]
    assert cleanup[0].request_ids == ["a"] and cleanup[1].error is None and executor.released_ids == ["a"]

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._running, core._executor_fatal_error = True, None
    core._worker_process = SimpleNamespace(is_alive=lambda: True)
    core._loop_task = core._detokenizer = core._detok_task = None
    core._request_contexts, core._pending_free_ids, core._batch_queue = {}, [], deque()
    core._discard_result_step_ids = set()
    core.scheduler = SimpleNamespace(requests={}, abort_request=lambda _rid: None)
    core._handle_executor_fatal("fatal device error")
    assert core.is_ready() is False
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine._cores = [core]
    assert engine.is_ready() is False

    async def _admit():
        async for _ in core.add_request("after", [1], GenerateConfig(max_new_tokens=1)):
            pass

    with pytest.raises(RuntimeError, match="fatal device error"):
        asyncio.run(_admit())
