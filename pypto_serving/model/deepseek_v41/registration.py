# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Registration metadata for DeepSeek V4.1 (A5)."""

from __future__ import annotations

from pathlib import Path

from pypto_serving.model.registry import CacheOffloadHook, ModelRegistration, read_model_config
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities


def _sampling_capabilities(num_speculative_tokens: int) -> SamplingCapabilities:
    return SamplingCapabilities(
        honor_min_tokens=num_speculative_tokens == 0,
        top_p_on_device=True,
        supports_top_k=False,
        supports_stochastic_speculation=num_speculative_tokens > 0,
        constraint_mode="host" if num_speculative_tokens == 0 else "none",
        constraint_unavailable_reason=(
            None
            if num_speculative_tokens == 0
            else "constrained generation on DeepSeek V4.1 currently requires K0 "
            "(num_speculative_tokens=0); K5 device grammar_mask is not yet available"
        ),
    )


def is_deepseek_v41_config(config_data: dict[str, object]) -> bool:
    """Identify V4.1 before the V4 and generic Hugging Face paths."""
    architectures = config_data.get("architectures", ())
    return str(config_data.get("model_type", "")).lower() == "deepseek_v41" or (
        isinstance(architectures, (list, tuple))
        and any(str(name).lower() == "deepseekv41forcausallm" for name in architectures)
    )


def _match_loader(model_path: Path) -> bool:
    return (model_path / "config.json").exists() and is_deepseek_v41_config(read_model_config(model_path))


def resolve_executor_cls() -> type:
    """Lazily resolve the real or calibrated mock executor for DeepSeek V4.1."""
    from pypto_serving.serving.utils.env import v41_mock_sim_enabled

    if v41_mock_sim_enabled():
        from pypto_serving.model.deepseek_v41.mock_sim import DeepSeekV41TimedMockExecutor

        return DeepSeekV41TimedMockExecutor
    from pypto_serving.model.deepseek_v41.npu_executor import DeepSeekV41PyptoExecutor

    return DeepSeekV41PyptoExecutor


REGISTRATION = ModelRegistration(
    name="deepseek_v41",
    family="deepseek_v41",
    priority=10,
    match_config=is_deepseek_v41_config,
    executor_cls="PyptoDeepSeekV41Executor",
    executor_target="pypto_serving.model.deepseek_v41.registration:resolve_executor_cls",
    select_target="pypto_serving.model.deepseek_v41.serving_config:select_model",
    loader_formats=("deepseek_v41", "deepseek-v41", "dsv41"),
    loader_target="pypto_serving.model.deepseek_v41.npu_executor:DeepSeekV41DirectoryLoader",
    loader_match=_match_loader,
    loader_priority=20,
    strict_format_label="a V4.1 checkpoint",
    tokenizer_target="pypto_serving.model.deepseek_v41.encoding:DeepSeekV41TokenizerAdapter",
    parser_id="deepseek_v41",
    parser_target="pypto_serving.serving.reasoning.parser:create_deepseek_v41_parser",
    parser_supports_tool_calls=True,
    parser_supports_response_format=True,
    parser_constrains_serial_tool_calls=True,
    constraint_format_id="deepseek_v41",
    chat_kwargs_target="pypto_serving.model.deepseek_v41.encoding:resolve_chat_kwargs",
    pd_adapter_target="pypto_serving.model.deepseek_v41.pd:V41Adapter",
    cache_offload=CacheOffloadHook(
        factory_target="pypto_serving.model.deepseek_v41.cache_offload:V41CacheOffload",
        prefix_cacheable_only=True,
        supports_ssd_offload=True,
        ssd_platforms=("a5",),
    ),
    supports_host_build_graph=True,
    requires_homogeneous_prefill_decode=True,
    max_batched_tokens_per_partition=8192,
    sampling_capabilities=_sampling_capabilities,
)
