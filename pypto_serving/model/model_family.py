# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read checkpoint config metadata and delegate family detection to the registry."""

from __future__ import annotations

from pypto_serving.model.registry import (
    detect_model_family as _registry_detect_model_family,
    read_model_config,
)

ModelFamily = str


def detect_model_family(config_data: dict[str, object]) -> ModelFamily:
    """Return the serving model family inferred from registered config matchers."""
    return _registry_detect_model_family(config_data)


__all__ = ["ModelFamily", "detect_model_family", "read_model_config"]
