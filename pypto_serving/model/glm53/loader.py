# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Format loader for GLM-5.3-Flash W8A8 checkpoints."""

from __future__ import annotations

from pathlib import Path

from pypto_serving.config.types import LoadedModel
from pypto_serving.model.glm53.registration import is_glm53_config
from pypto_serving.model.model_family import read_model_config
from pypto_serving.model.model_loader import ModelLoadRequest, SafetensorsDirectoryLoader


class Glm53W8A8DirectoryLoader(SafetensorsDirectoryLoader):
    """Load GLM metadata before executor-owned kernel and weight preparation."""

    format_names = ("glm53_w8a8", "glm53-w8a8")

    def _recognises(self, model_path: Path) -> bool:
        return is_glm53_config(read_model_config(model_path))

    def load(self, request: ModelLoadRequest) -> LoadedModel:
        from pypto_serving.model.glm53.weight_loader import load_checkpoint

        return load_checkpoint(request.model_id, request.model_dir, request.runtime_config)
