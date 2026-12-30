# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Registration metadata for Qwen2/Qwen3 Hugging Face decoder models."""

from __future__ import annotations

from pathlib import Path

from pypto_serving.model.registry import ModelRegistration
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities


def _match_loader(model_path: Path) -> bool:
    if not (model_path / "config.json").exists():
        return False
    return (model_path / "model.safetensors.index.json").exists() or any(model_path.glob("*.safetensors"))


REGISTRATION = ModelRegistration(
    name="qwen",
    family="qwen",
    priority=1000,
    match_config=lambda _cfg: True,
    executor_cls="PyptoQwen14BExecutor",
    executor_target="pypto_serving.model.qwen.npu_executor:Qwen314BPyptoExecutor",
    configure_target="pypto_serving.model.qwen.serving_config:configure",
    loader_formats=("huggingface", "hf"),
    loader_target="pypto_serving.model.model_loader:HuggingFaceDirectoryLoader",
    loader_match=_match_loader,
    loader_priority=1000,
    tokenizer_match=lambda cfg: cfg.get("model_type") == "qwen3",
    tokenizer_target="pypto_serving.model.qwen.encoding:Qwen3TokenizerAdapter",
    parser_id="qwen3",
    parser_target="pypto_serving.model.qwen.tool_parser:create_tool_parser",
    parser_supports_tool_calls=True,
    supports_host_build_graph=True,
    sampling_capabilities=SamplingCapabilities(),
)
