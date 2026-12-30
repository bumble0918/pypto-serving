# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Registration metadata for hybrid Qwen checkpoints (Qwen3.5-0.8B and Qwen3.8-27B)."""

from __future__ import annotations

from pathlib import Path

from pypto_serving.model.registry import ModelRegistration, read_model_config
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities


def qwen38_text_config(config_data: dict[str, object]) -> dict[str, object]:
    """Return the text model fields from a flat or multimodal Qwen config."""
    text = config_data.get("text_config")
    return text if isinstance(text, dict) else config_data


def _has_qwen_name(config_data: dict[str, object], text: dict[str, object], family: str) -> bool:
    """Match dotted or underscored Qwen names in checkpoint metadata."""
    names = [config_data.get("model_type"), text.get("model_type")]
    architectures = config_data.get("architectures")
    if isinstance(architectures, (list, tuple)):
        names.extend(architectures)
    return any(family in name.lower().replace(".", "_") for name in names if isinstance(name, str))


def is_qwen35_0_8b_config(config_data: dict[str, object]) -> bool:
    """Recognise the hybrid Qwen3.5-0.8B checkpoint before Qwen3.8-27B."""
    text = qwen38_text_config(config_data)
    return (
        text.get("hidden_size") == 1024
        and text.get("num_hidden_layers") == 24
        and _has_qwen_name(config_data, text, "qwen3_5")
    )


def is_qwen38_config(config_data: dict[str, object]) -> bool:
    """Recognise the hybrid Qwen3.8 family before the Qwen3-14B fallback."""
    text = qwen38_text_config(config_data)
    hybrid = "linear_num_value_heads" in text or "full_attention_interval" in text
    named = _has_qwen_name(config_data, text, "qwen3_8")
    # Some multimodal configs expose only the text dimensions. Keep those on
    # this family so validation can reject a malformed checkpoint explicitly.
    identified_dimensions = (
        text.get("hidden_size") == 5120
        and text.get("num_hidden_layers") == 64
        and text.get("num_attention_heads") == 24
    )
    return named or (hybrid and identified_dimensions)


def _match_qwen35_loader(model_path: Path) -> bool:
    return (model_path / "config.json").exists() and is_qwen35_0_8b_config(read_model_config(model_path))


def _match_qwen38_loader(model_path: Path) -> bool:
    if not (model_path / "config.json").exists():
        return False
    config_data = read_model_config(model_path)
    return not is_qwen35_0_8b_config(config_data) and is_qwen38_config(config_data)


QWEN35_0_8B_REGISTRATION = ModelRegistration(
    name="qwen3_5_0_8b",
    family="qwen3_5_0_8b",
    priority=38,
    match_config=is_qwen35_0_8b_config,
    configure_target="pypto_serving.model.qwen3_8_27b.serving_config:configure",
    loader_formats=("qwen3_5_0_8b",),
    loader_target="pypto_serving.model.qwen3_8_27b.loader:Qwen35DirectoryLoader",
    loader_match=_match_qwen35_loader,
    loader_priority=45,
    # Deliberately None: hybrid Qwen uses TransformersTokenizerAdapter with no tool parser.
    tokenizer_target=None,
)

QWEN38_27B_REGISTRATION = ModelRegistration(
    name="qwen3_8_27b",
    family="qwen3_8_27b",
    priority=40,
    match_config=is_qwen38_config,
    executor_cls="PyptoQwen38Executor",
    executor_target="pypto_serving.model.qwen3_8_27b.npu_executor:Qwen38PyptoExecutor",
    configure_target="pypto_serving.model.qwen3_8_27b.serving_config:configure",
    loader_formats=("qwen3_8_w8a8", "qwen3.8-w8a8"),
    loader_target="pypto_serving.model.qwen3_8_27b.loader:Qwen38W8A8DirectoryLoader",
    loader_match=_match_qwen38_loader,
    loader_priority=40,
    # Deliberately None: Qwen3.8 uses TransformersTokenizerAdapter with no tool parser.
    tokenizer_target=None,
    sampling_capabilities=SamplingCapabilities(),
)

REGISTRATIONS = (QWEN35_0_8B_REGISTRATION, QWEN38_27B_REGISTRATION)
