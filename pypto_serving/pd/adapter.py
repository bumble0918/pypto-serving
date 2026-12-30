# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Model-specific transfer semantics; generic PD code only consumes this interface."""

from __future__ import annotations

from typing import Protocol

from pypto_serving.model.registry import resolve_pd_adapter_cls
from .planner import rank_mapping
from .protocol import Contract, Prefix


class ModelAdapter(Protocol):
    partial_pages = False
    needs_prompt_history = False
    commit_received_state = False
    overlap_decode_restore = False
    independent_state_operations: tuple[str, ...] = ()
    mapping = staticmethod(rank_mapping)

    def validate_mapping(self, source, destination, placement, mapping):
        if not mapping or mapping != self.mapping(
                source, destination, source.partition(mapping[0][0]), placement.partition):
            raise ValueError("invalid PD partition/TP slot mapping")

    def prefill_options(self, engine_config):
        """Return scheduler and worker-extension options for a standalone Prefill node."""
        return {}, {}

    def deployment(self, engine_config, config, role): ...
    def prefix_spec(self, tokens, cache) -> Prefix: ...
    def state_ranges(self, groups, end): ...
    def contract(self, model, geometry) -> Contract: ...
    def state_slot_capacity(self, geometry) -> int: ...
    def worker_factory(self, **kwargs): ...


def cache_prefix(tokens, cache):
    groups = tuple(g.name for g in cache.group_specs if g.sliding_window is None)
    hashes = (cache.compute_group_block_hashes(tokens, group_names=groups)
              if cache.enable_prefix_cache else {})
    return Prefix(len(tokens), cache.group_prefix_cache_alignment, hashes)


class A3Adapter(ModelAdapter):
    requires_speculative_pd = False
    prefix_spec = staticmethod(cache_prefix)

    def deployment(self, engine_config, config, role):
        tokens = engine_config.runtime_config.num_speculative_tokens
        if self.requires_speculative_pd and tokens <= 0:
            raise ValueError("PD deployment requires speculative decoding")
        if self.requires_speculative_pd and role == "decode" and tokens not in (5, 7):
            raise ValueError(f"PD Decode requires DSpark K5 or K7, got K{tokens}")
        if config.provider not in ("mooncake", "hccs"):
            raise ValueError("A2/A3 PD requires Mooncake or native HCCS")
        prefill = role == "prefill"
        capture = prefill and tokens > 0
        tokens = 0 if prefill else tokens
        return tokens, dict(execution_role=role, num_speculative_tokens=tokens, capture_prefill_tail=capture)


def select_adapter(executor):
    """Instantiate the registered PD adapter for ``executor``."""
    adapter_cls = resolve_pd_adapter_cls(executor)
    if adapter_cls is None:
        raise ValueError(f"no PD model adapter for {executor}")
    return adapter_cls()
