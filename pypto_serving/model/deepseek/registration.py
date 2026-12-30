# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Registration metadata for DeepSeek V4 Flash W8A8 (AR/MTP)."""

from __future__ import annotations

from pathlib import Path

from pypto_serving.model.registry import ModelRegistration, read_model_config
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities


def _sampling_capabilities(num_speculative_tokens: int) -> SamplingCapabilities:
    # The V4 MTP fused sampler does not yet accept a stop-token mask.
    return SamplingCapabilities(honor_min_tokens=num_speculative_tokens == 0)


def is_deepseek_v4_config(config_data: dict[str, object]) -> bool:
    """Return whether config metadata names DeepSeek V4."""
    model_type = str(config_data.get("model_type") or "").lower()
    raw_architectures = config_data.get("architectures") or ()
    architectures = (
        {str(item).lower() for item in raw_architectures}
        if isinstance(raw_architectures, (list, tuple))
        else set()
    )
    return model_type == "deepseek_v4" or "deepseekv4forcausallm" in architectures


def _match_loader(model_path: Path) -> bool:
    if not (model_path / "config.json").exists() or not (model_path / "model.safetensors.index.json").exists():
        return False
    return is_deepseek_v4_config(read_model_config(model_path))


REGISTRATION = ModelRegistration(
    name="deepseek_v4",
    family="deepseek_v4",
    priority=30,
    match_config=is_deepseek_v4_config,
    executor_cls="PyptoDeepSeekV4Executor",
    executor_target="pypto_serving.model.deepseek.npu_executor:DeepSeekV4PyptoExecutor",
    select_target="pypto_serving.model.deepseek.serving_config:select_model",
    loader_formats=("deepseek_v4_w8a8", "deepseek-v4-w8a8", "dsv4-w8a8"),
    loader_target="pypto_serving.model.deepseek.loader:DeepSeekV4W8A8DirectoryLoader",
    loader_match=_match_loader,
    loader_priority=30,
    tokenizer_target="pypto_serving.model.deepseek.encoding:DeepSeekV4TokenizerAdapter",
    parser_id="deepseek_v4",
    parser_target="pypto_serving.serving.reasoning.parser:create_deepseek_v4_parser",
    parser_supports_tool_calls=True,
    chat_kwargs_target="pypto_serving.model.deepseek.encoding:resolve_chat_kwargs",
    requires_homogeneous_prefill_decode=True,
    sampling_capabilities=_sampling_capabilities,
)
