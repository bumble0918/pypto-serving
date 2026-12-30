# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Registration metadata for DeepSeek V4.1 (A2/A3 W8A8_DYNAMIC)."""

from __future__ import annotations

import json
from pathlib import Path

from pypto_serving.model.deepseek_v41.registration import is_deepseek_v41_config
from pypto_serving.model.registry import CacheOffloadHook, ModelRegistration, read_model_config
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities


def _sampling_capabilities(num_speculative_tokens: int) -> SamplingCapabilities:
    return SamplingCapabilities(
        honor_min_tokens=num_speculative_tokens == 0,
        top_p_on_device=True,
        supports_top_k=False,
        supports_stochastic_speculation=num_speculative_tokens > 0,
        constraint_mode="host",
    )


def is_deepseek_v41_a3_checkpoint(model_path: Path) -> bool:
    """Return whether ``model_path`` holds a DeepSeek V4.1 A3 W8A8_DYNAMIC checkpoint."""
    config = read_model_config(model_path)
    if not config or not is_deepseek_v41_config(config):
        return False
    quant = config.get("quantization_config", {})
    if not isinstance(quant, dict):
        return False
    kind = quant.get("model_quant_type")
    if kind is None and quant.get("quant_method") == "ascend":
        description = model_path / "quant_model_description.json"
        if description.is_file():
            try:
                kind = json.loads(description.read_text(encoding="utf-8")).get("model_quant_type")
            except (json.JSONDecodeError, OSError):
                return False
    return kind == "W8A8_DYNAMIC"


REGISTRATION = ModelRegistration(
    name="deepseek_v41_a3",
    family="deepseek_v41",
    priority=15,
    platforms=("a2a3", "a3"),
    executor_cls="PyptoDeepSeekV41A3Executor",
    executor_target="pypto_serving.model.deepseek_v41_a3.npu_executor:DeepSeekV41A3PyptoExecutor",
    select_target="pypto_serving.model.deepseek_v41_a3.serving_config:select_model",
    loader_formats=("deepseek_v41_a3", "deepseek-v41-a3", "dsv41-a3"),
    loader_target="pypto_serving.model.deepseek_v41_a3.npu_executor:DeepSeekV41A3DirectoryLoader",
    loader_match=is_deepseek_v41_a3_checkpoint,
    loader_priority=15,
    strict_format_label="a V4.1 checkpoint",
    constraint_format_id="deepseek_v41",
    pd_adapter_target="pypto_serving.model.deepseek_v41_a3.pd_adapter:DeepSeekV41A3",
    cache_offload=CacheOffloadHook(
        factory_target="pypto_serving.model.deepseek_v41_a3.cache_offload:A3CacheOffload",
        prefix_cacheable_only=True,
        requires_tp_size_match=True,
    ),
    requires_homogeneous_prefill_decode=True,
    max_batched_tokens_per_partition=8192,
    sampling_capabilities=_sampling_capabilities,
)
