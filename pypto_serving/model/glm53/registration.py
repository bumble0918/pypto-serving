# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Registration metadata for GLM-5.3-Flash W8A8."""

from __future__ import annotations

from pathlib import Path

from pypto_serving.model.registry import ModelRegistration, read_model_config
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities


def is_glm53_config(config_data: dict[str, object]) -> bool:
    """Identify GLM-5.3's conditional-generation checkpoint metadata."""
    architectures = config_data.get("architectures") or ()
    return str(config_data.get("model_type", "")).lower() == "glm5_next" or (
        isinstance(architectures, (list, tuple))
        and "glm5nextforconditionalgeneration" in {str(item).lower() for item in architectures}
    )


def _match_loader(model_path: Path) -> bool:
    return (model_path / "config.json").exists() and is_glm53_config(read_model_config(model_path))


REGISTRATION = ModelRegistration(
    name="glm53",
    family="glm53",
    priority=20,
    match_config=is_glm53_config,
    executor_cls="PyptoGlm53Executor",
    executor_target="pypto_serving.model.glm53.npu_executor:Glm53PyptoExecutor",
    configure_target="pypto_serving.model.glm53.kernel_api:configure_serving",
    loader_formats=("glm53_w8a8", "glm53-w8a8"),
    loader_target="pypto_serving.model.glm53.loader:Glm53W8A8DirectoryLoader",
    loader_match=_match_loader,
    loader_priority=10,
    tokenizer_target="pypto_serving.model.glm53.encoding:Glm53TokenizerAdapter",
    sampling_capabilities=SamplingCapabilities(),
)
