# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for lazy in-repo model registration and cross-model isolation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pypto_serving.model.model_family import detect_model_family
from pypto_serving.model.registry import (
    discover_registrations,
    get_cache_offload_hook,
    is_registered_parser,
    parser_supports_tool_calls,
    resolve_chat_kwargs_resolver,
    resolve_output_parser_factory,
    resolve_tokenizer_adapter_cls,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_discovery_finds_registered_models_without_heavy_imports():
    script = (
        "import sys; "
        "from pypto_serving.model.registry import discover_registrations, loader_registrations; "
        "regs = discover_registrations(); "
        "loaders = loader_registrations(); "
        "assert 'torch' not in sys.modules; "
        "assert 'pypto_serving.model.deepseek_v41.weight_loader' not in sys.modules; "
        "assert 'pypto_serving.model.deepseek_v41.weight_spec' not in sys.modules; "
        "print(','.join(r.name for r in regs)); "
        "print(','.join(r.name for r in loaders))"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        text=True,
    ).splitlines()
    discovered = set(out[0].split(","))
    assert {
        "deepseek_v41",
        "deepseek_v41_a3",
        "glm53",
        "deepseek_v4",
        "deepseek_v4_dspark",
        "qwen3_5_0_8b",
        "qwen3_8_27b",
        "qwen",
    } <= discovered
    loader_names = out[1].split(",")
    assert loader_names.index("deepseek_v41_a3") < loader_names.index("deepseek_v41")
    assert loader_names.index("qwen3_8_27b") < loader_names.index("qwen3_5_0_8b")
    assert loader_names.index("qwen3_5_0_8b") < loader_names.index("qwen")
    assert loader_names[-1] == "qwen"


def test_model_loader_init_and_strict_v41_format_check(tmp_path):
    script = (
        "import sys; "
        "from pypto_serving.model.model_loader import ModelLoader; "
        "ModelLoader(); "
        "assert 'pypto_serving.model.deepseek_v41.weight_loader' not in sys.modules; "
        "assert 'pypto_serving.model.deepseek_v41.weight_spec' not in sys.modules"
    )
    subprocess.check_call([sys.executable, "-c", script], cwd=REPO_ROOT)

    from pypto_serving.model.model_loader import ModelLoader

    loader = ModelLoader()

    a3_dir = tmp_path / "a3"
    a3_dir.mkdir()
    (a3_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "quantization_config": {"model_quant_type": "W8A8_DYNAMIC"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="deepseek_v41_a3"):
        loader.load("v41-a3", str(a3_dir), model_format="deepseek_v41")

    a5_dir = tmp_path / "a5"
    a5_dir.mkdir()
    (a5_dir / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}), encoding="utf-8")
    with pytest.raises(ValueError, match="deepseek_v41"):
        loader.load("v41-a5", str(a5_dir), model_format="huggingface")


def test_detect_model_family_priority_and_fallback():
    assert detect_model_family({"model_type": "deepseek_v41"}) == "deepseek_v41"
    assert detect_model_family({"architectures": ["DeepseekV41ForCausalLM"]}) == "deepseek_v41"
    assert detect_model_family({"architectures": ["Glm5NextForConditionalGeneration"]}) == "glm53"
    assert detect_model_family({"model_type": "deepseek_v4"}) == "deepseek_v4"
    assert detect_model_family({"model_type": "qwen3_8"}) == "qwen3_8_27b"
    assert (
        detect_model_family(
            {
                "model_type": "qwen3_5",
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "num_attention_heads": 24,
                "linear_num_value_heads": 48,
            }
        )
        == "qwen3_8_27b"
    )
    assert (
        detect_model_family(
            {
                "model_type": "qwen3_5",
                "hidden_size": 1024,
                "num_hidden_layers": 24,
            }
        )
        == "qwen3_5_0_8b"
    )
    assert detect_model_family({"model_type": "qwen3"}) == "qwen"
    assert detect_model_family({}) == "qwen"


def test_v41_mock_sim_executor_resolved_lazily(monkeypatch):
    from pypto_serving.model.deepseek_v41.mock_sim import DeepSeekV41TimedMockExecutor
    from pypto_serving.model.registry import resolve_executor_cls

    monkeypatch.setenv("PYPTO_V41_MOCK_SIM", "1")
    assert resolve_executor_cls("PyptoDeepSeekV41Executor") is DeepSeekV41TimedMockExecutor


def test_qwen3_selection_does_not_import_v41():
    script = (
        "import sys; "
        "from pypto_serving.model.model_family import detect_model_family; "
        "from pypto_serving.model.serving_config import select_model; "
        "assert detect_model_family({'model_type': 'qwen3'}) == 'qwen'; "
        "selected = select_model('qwen', None, None, platform='a2a3'); "
        "assert selected.default_temperature == 0.0; "
        "assert 'pypto_serving.model.deepseek_v41.weight_loader' not in sys.modules; "
        "assert 'pypto_serving.model.deepseek_v41.weight_spec' not in sys.modules"
    )
    subprocess.check_call([sys.executable, "-c", script], cwd=REPO_ROOT)


def test_qwen38_tokenizer_deliberately_has_no_adapter():
    qwen38_cfg = {
        "model_type": "qwen3_5",
        "hidden_size": 5120,
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "linear_num_value_heads": 48,
    }
    assert resolve_tokenizer_adapter_cls(qwen38_cfg) is None
    assert resolve_tokenizer_adapter_cls({"model_type": "qwen2"}) is None


def test_select_model_across_families_and_speculative_rejection():
    from pypto_serving.model.serving_config import select_model

    v41_a5 = select_model("deepseek_v41", None, None, platform="a5")
    assert v41_a5.default_temperature == 1.0
    assert v41_a5.default_chat_max_new_tokens_to_max_len is True

    v41_a3 = select_model("deepseek_v41", {"method": "dspark", "num_speculative_tokens": 5}, None, platform="a2a3")
    assert v41_a3.num_speculative_tokens == 5
    assert v41_a3.default_temperature == 1.0

    dspark = select_model("deepseek_v4", {"method": "dspark", "num_speculative_tokens": 7}, None, platform="a2a3")
    assert dspark.num_speculative_tokens == 7
    assert dspark.supports_eplb is True

    with pytest.raises(ValueError, match="not supported"):
        select_model("qwen", {"method": "dspark", "num_speculative_tokens": 5}, None)


def test_parser_and_chat_kwargs_registry_entries():
    for parser_id in ("deepseek_v4", "deepseek_v41", "qwen3"):
        assert is_registered_parser(parser_id) is True
        assert parser_supports_tool_calls(parser_id) is True
        assert callable(resolve_output_parser_factory(parser_id))
    assert is_registered_parser("unknown_parser") is False
    assert parser_supports_tool_calls("unknown_parser") is False
    assert resolve_output_parser_factory("unknown_parser") is None
    assert callable(resolve_chat_kwargs_resolver("deepseek_v4"))
    assert callable(resolve_chat_kwargs_resolver("deepseek_v41"))
    assert resolve_chat_kwargs_resolver("qwen3") is None


def test_cache_offload_hooks_registered():
    v41_hook = get_cache_offload_hook("PyptoDeepSeekV41Executor")
    a3_hook = get_cache_offload_hook("PyptoDeepSeekV41A3Executor")
    dspark_hook = get_cache_offload_hook("PyptoDeepSeekV4DSparkExecutor")
    assert v41_hook is not None and v41_hook.prefix_cacheable_only is True and not v41_hook.chain_previous
    assert a3_hook is not None and a3_hook.prefix_cacheable_only is True and not a3_hook.chain_previous
    assert dspark_hook is not None and dspark_hook.chain_previous is True
    assert dspark_hook.executor_kwarg == "runner_extension_factory"
    assert get_cache_offload_hook("PyptoQwen14BExecutor") is None


def test_glm53_tokenizer_reads_generation_config_eos_ids(tmp_path, monkeypatch):
    from pypto_serving.model.glm53.encoding import Glm53TokenizerAdapter
    from pypto_serving.model.tokenizer import TransformersTokenizerAdapter

    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [151329, 151336]}))
    monkeypatch.setattr(
        TransformersTokenizerAdapter,
        "from_tokenizer_file",
        classmethod(lambda cls, _model_dir: cls(tokenizer=object())),
    )
    adapter = Glm53TokenizerAdapter.from_tokenizer_file(str(tmp_path))
    assert adapter.eos_token_ids == (151329, 151336)


def test_all_executors_and_pd_adapters_have_valid_lazy_target_format():
    for reg in discover_registrations():
        if reg.executor_target is not None:
            assert ":" in reg.executor_target
        if reg.pd_adapter_target is not None:
            assert ":" in reg.pd_adapter_target
        if reg.cache_offload is not None:
            assert ":" in reg.cache_offload.factory_target
