# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Lazy in-repo model registration and lookup.

This module uses only the Python standard library at import time and never
imports model-family packages or ``torch`` until a caller explicitly resolves
one selected target.
"""

from __future__ import annotations

import functools
import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pypto_serving.serving.sampling.capabilities import SamplingCapabilities

NON_FAMILY_MODEL_DIRS: frozenset[str] = frozenset({"common"})


def read_model_config(model_dir: str | Path) -> dict[str, object]:
    """Read model config metadata used for family detection and validation."""
    config_path = Path(model_dir) / "config.json"
    if not config_path.exists():
        return {}
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


@dataclass(frozen=True)
class CacheOffloadHook:
    """Declarative wiring between tiering integration and a model offload hook."""

    factory_target: str
    executor_kwarg: str = "cache_offload_factory"
    chain_previous: bool = False
    prefix_cacheable_only: bool = False
    supports_ssd_offload: bool = False
    ssd_platforms: tuple[str, ...] = ()
    requires_tp_size_match: bool = False


@dataclass(frozen=True)
class ModelRegistration:
    """Lazy metadata declaring how one model integration plugs into serving."""

    name: str
    family: str
    executor_cls: str | None = None
    executor_target: str | None = None
    priority: int = 100
    match_config: Callable[[dict[str, object]], bool] | None = None
    platforms: tuple[str, ...] = ()
    select_target: str | None = None
    configure_target: str | None = None
    loader_formats: tuple[str, ...] = ()
    loader_target: str | None = None
    loader_match: Callable[[Path], bool] | None = None
    loader_priority: int = 100
    strict_format_label: str = ""
    tokenizer_match: Callable[[dict[str, object]], bool] | None = None
    tokenizer_target: str | None = None
    parser_id: str | None = None
    parser_target: str | None = None
    parser_supports_tool_calls: bool = False
    parser_supports_response_format: bool = False
    parser_constrains_serial_tool_calls: bool = False
    constraint_format_id: str | None = None
    chat_kwargs_target: str | None = None
    pd_adapter_target: str | None = None
    cache_offload: CacheOffloadHook | None = None
    supports_host_build_graph: bool = False
    requires_homogeneous_prefill_decode: bool = False
    max_batched_tokens_per_partition: int | None = None
    sampling_capabilities: SamplingCapabilities | Callable[[int], SamplingCapabilities] | None = None


def load_symbol(target: str) -> Any:
    """Import and return ``attr`` from a ``module.path:attr`` target string."""
    module_name, sep, attr_name = target.partition(":")
    if not sep or not module_name or not attr_name:
        raise ValueError(f"Invalid lazy import target {target!r}; expected 'module:attr'")
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


@functools.lru_cache(maxsize=1)
def discover_registrations() -> tuple[ModelRegistration, ...]:
    """Discover ``pypto_serving/model/*/registration.py`` entries in deterministic order."""
    model_dir = Path(__file__).resolve().parent
    found: list[ModelRegistration] = []
    for entry in sorted(model_dir.iterdir(), key=lambda p: p.name):
        if (
            not entry.is_dir()
            or entry.name in NON_FAMILY_MODEL_DIRS
            or entry.name.startswith((".", "_"))
        ):
            continue
        if not (entry / "registration.py").is_file():
            continue
        module = importlib.import_module(f"pypto_serving.model.{entry.name}.registration")
        if hasattr(module, "REGISTRATIONS"):
            items = tuple(getattr(module, "REGISTRATIONS"))
        elif hasattr(module, "REGISTRATION"):
            items = (getattr(module, "REGISTRATION"),)
        else:
            raise ValueError(f"{module.__name__} must define REGISTRATION or REGISTRATIONS")
        found.extend(items)

    names: set[str] = set()
    executors: set[str] = set()
    parsers: set[str] = set()
    for reg in found:
        if reg.name in names:
            raise ValueError(f"Duplicate model registration name: {reg.name!r}")
        if reg.executor_cls is not None:
            if reg.executor_cls in executors:
                raise ValueError(f"Duplicate executor_cls registration: {reg.executor_cls!r}")
            executors.add(reg.executor_cls)
        if reg.parser_id is not None:
            if reg.parser_id in parsers:
                raise ValueError(f"Duplicate parser_id registration: {reg.parser_id!r}")
            parsers.add(reg.parser_id)
        names.add(reg.name)

    found.sort(key=lambda reg: (reg.priority, reg.name))
    return tuple(found)


def _match_registration(config_data: dict[str, object]) -> ModelRegistration | None:
    for reg in discover_registrations():
        if reg.match_config is not None and reg.match_config(config_data):
            return reg
    return None


def detect_model_family(config_data: dict[str, object]) -> str:
    """Return the first matching registered model family, falling back to ``'qwen'``."""
    reg = _match_registration(config_data)
    return reg.family if reg is not None else "qwen"


def find_serving_registration(family: str, platform: str = "") -> ModelRegistration:
    """Find the serving registration for ``family`` and optional ``platform``."""
    candidates = [
        reg
        for reg in discover_registrations()
        if reg.family == family and (reg.select_target is not None or reg.configure_target is not None)
    ]
    if platform:
        for reg in candidates:
            if platform in reg.platforms:
                return reg
    for reg in candidates:
        if not reg.platforms:
            return reg
    if candidates:
        return candidates[0]
    raise ValueError(f"Unknown model family: {family!r}")


def find_registration_by_executor(executor_cls: str | None) -> ModelRegistration | None:
    """Return the registration declaring ``executor_cls``, if any."""
    if not executor_cls:
        return None
    for reg in discover_registrations():
        if reg.executor_cls == executor_cls:
            return reg
    return None


def resolve_executor_cls(executor_cls: str) -> type | None:
    """Lazily resolve the executor class registered for ``executor_cls``."""
    reg = find_registration_by_executor(executor_cls)
    if reg is None or reg.executor_target is None:
        return None
    target = load_symbol(reg.executor_target)
    return target if isinstance(target, type) else target()


def loader_registrations() -> tuple[ModelRegistration, ...]:
    """Return registrations providing a format loader, ordered by ``loader_priority``."""
    loaders = [reg for reg in discover_registrations() if reg.loader_target is not None]
    loaders.sort(key=lambda reg: (reg.loader_priority, reg.name))
    return tuple(loaders)


def resolve_tokenizer_adapter_cls(model_config: dict[str, object]) -> type | None:
    """Lazily resolve the tokenizer adapter class for ``model_config``, if any."""
    reg = _match_registration(model_config)
    if reg is None or reg.tokenizer_target is None:
        return None
    if reg.tokenizer_match is not None and not reg.tokenizer_match(model_config):
        return None
    return load_symbol(reg.tokenizer_target)


def _find_parser_registration(parser_id: str | None) -> ModelRegistration | None:
    if not parser_id:
        return None
    for reg in discover_registrations():
        if reg.parser_id == parser_id:
            return reg
    return None


def is_registered_parser(parser_id: str | None) -> bool:
    """Return whether ``parser_id`` is registered by a model integration."""
    return _find_parser_registration(parser_id) is not None


def parser_supports_tool_calls(parser_id: str | None) -> bool:
    """Return whether the registered parser for ``parser_id`` supports tool calls."""
    reg = _find_parser_registration(parser_id)
    return bool(reg is not None and reg.parser_supports_tool_calls)


def parser_supports_response_format(parser_id: str | None) -> bool:
    """Return whether the registered parser template consumes ``response_format``."""
    reg = _find_parser_registration(parser_id)
    return bool(reg is not None and reg.parser_supports_response_format)


def parser_constrains_serial_tool_calls(parser_id: str | None) -> bool:
    """Return whether ``parallel_tool_calls=False`` requires structural constraints."""
    reg = _find_parser_registration(parser_id)
    return bool(reg is not None and reg.parser_constrains_serial_tool_calls)


def is_constraint_format(format_id: str | None) -> bool:
    """Return whether any registered executor supports constrained generation for ``format_id``."""
    if not format_id:
        return False
    return any(reg.constraint_format_id == format_id for reg in discover_registrations())


def resolve_output_parser_factory(parser_id: str) -> Callable[..., Any] | None:
    """Lazily resolve the output parser factory for ``parser_id``."""
    reg = _find_parser_registration(parser_id)
    if reg is None or reg.parser_target is None:
        return None
    return load_symbol(reg.parser_target)


def resolve_chat_kwargs_resolver(parser_id: str | None) -> Callable[..., Any] | None:
    """Lazily resolve the chat-kwargs resolver for ``parser_id``, if registered."""
    reg = _find_parser_registration(parser_id)
    if reg is None or reg.chat_kwargs_target is None:
        return None
    return load_symbol(reg.chat_kwargs_target)


def resolve_pd_adapter_cls(executor_cls: str) -> type | None:
    """Lazily resolve the PD model adapter class registered for ``executor_cls``."""
    for reg in discover_registrations():
        if reg.executor_cls == executor_cls and reg.pd_adapter_target is not None:
            return load_symbol(reg.pd_adapter_target)
    return None


def get_cache_offload_hook(executor_cls: str) -> CacheOffloadHook | None:
    """Return the cache offload hook metadata for ``executor_cls``, if registered."""
    for reg in discover_registrations():
        if reg.executor_cls == executor_cls:
            return reg.cache_offload
    return None
