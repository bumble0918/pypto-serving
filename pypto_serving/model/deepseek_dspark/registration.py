# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Registration metadata for DeepSeek V4 DSpark."""

from __future__ import annotations

from pypto_serving.model.registry import CacheOffloadHook, ModelRegistration
from pypto_serving.serving.sampling.capabilities import SamplingCapabilities

REGISTRATION = ModelRegistration(
    name="deepseek_v4_dspark",
    family="deepseek_v4_dspark",
    priority=35,
    executor_cls="PyptoDeepSeekV4DSparkExecutor",
    executor_target="pypto_serving.model.deepseek_dspark.npu_executor:DeepSeekV4DSparkPyptoExecutor",
    constraint_format_id="deepseek_v4",
    pd_adapter_target="pypto_serving.model.deepseek_dspark.pd_adapter:DeepSeekDSpark",
    cache_offload=CacheOffloadHook(
        factory_target="pypto_serving.model.deepseek_dspark.cache_offload:CacheOffloadExtension",
        executor_kwarg="runner_extension_factory",
        chain_previous=True,
        prefix_cacheable_only=False,
    ),
    supports_host_build_graph=True,
    sampling_capabilities=SamplingCapabilities(
        prefill_stop_mask="device",
        decode_stop_mask="device",
        constraint_mode="device",
    ),
)
