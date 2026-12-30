# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Format loaders for hybrid Qwen checkpoints (Qwen3.8-27B and Qwen3.5-0.8B)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from pypto_serving.config.types import LoadedModel, ModelConfig, RuntimeConfig, RuntimeModel
from pypto_serving.model.model_family import detect_model_family, read_model_config
from pypto_serving.model.model_loader import (
    ModelLoadRequest,
    SafetensorsDirectoryLoader,
    _build_layer_specs,
    _single_safetensors_weight_map,
)
from pypto_serving.model.qwen3_8_27b.registration import qwen38_text_config
from pypto_serving.model.tokenizer import load_tokenizer


class HybridQwenDirectoryLoader(SafetensorsDirectoryLoader):
    """Validate hybrid text metadata before staging weights in the executor."""

    family: str
    index_filename: str
    checkpoint_format: str

    def _recognises(self, model_path: Path) -> bool:
        return detect_model_family(read_model_config(model_path)) == self.family

    def _required_weights(self) -> set[str]:
        raise NotImplementedError

    def load(self, request: ModelLoadRequest) -> LoadedModel:
        from pypto_serving.model.qwen3_8_27b.kernel_api import model_config

        model_path = Path(request.model_dir)
        config_data = read_model_config(model_path)
        cfg = model_config(self.family)
        if detect_model_family(config_data) != self.family:
            raise ValueError(f"{model_path} is not a {cfg.name} checkpoint")
        index_path = model_path / self.index_filename
        single_path = model_path / "model.safetensors"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text()).get("weight_map")
            if not isinstance(weight_map, dict):
                raise ValueError(f"{index_path} has no weight_map object")
        elif self.family == "qwen3_5_0_8b" and single_path.is_file():
            weight_map = _single_safetensors_weight_map(single_path)
        else:
            raise FileNotFoundError(f"Missing {self.index_filename} in {model_path}")

        text = qwen38_text_config(config_data)
        expected = {name: getattr(cfg, name) for name in (
            "hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "linear_num_value_heads", "linear_num_key_heads", "linear_key_head_dim",
            "linear_value_head_dim", "linear_conv_kernel_dim", "full_attention_interval",
        )}
        mismatch = [
            f"{name}={text.get(name)!r} (expected {value})"
            for name, value in expected.items() if text.get(name) != value
        ]
        if mismatch:
            raise ValueError(f"Unsupported {cfg.name} text configuration: " + ", ".join(mismatch))

        fixed_options = {
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.25,
            "attention_bias": False,
            "hidden_act": "silu",
            "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", False),
        }
        for name, value in fixed_options.items():
            if text.get(name, value) != value:
                raise ValueError(f"Unsupported {cfg.name} {name}: {text[name]!r}; expected {value!r}")
        layer_types = list(cfg.layer_types)
        if text.get("layer_types", layer_types) != layer_types:
            raise ValueError(f"{cfg.name} layer_types must match the hybrid attention layout")
        rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
        if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError(f"{cfg.name} supports only default text RoPE")
        if rope.get("partial_rotary_factor", 0.25) != 0.25:
            raise ValueError(f"{cfg.name} RoPE partial_rotary_factor must be 0.25")
        rope_theta = float(rope.get("rope_theta", text.get("rope_theta", 10_000_000.0)))
        if not math.isfinite(rope_theta) or rope_theta <= 0:
            raise ValueError(f"{cfg.name} rope_theta must be finite and positive")

        missing = sorted(self._required_weights() - weight_map.keys())
        if missing:
            preview = ", ".join(missing[:8])
            raise KeyError(f"{cfg.name} checkpoint is missing {len(missing)} required tensors: {preview}")

        tokenizer = load_tokenizer(
            model_path,
            trust_remote_code=bool(request.loader_options.get("trust_remote_code", False)),
        )
        architectures = config_data.get("architectures")
        architecture = (
            str(architectures[0]) if isinstance(architectures, list) and architectures
            else "Qwen3_5ForConditionalGeneration"
        )
        config = ModelConfig(
            model_id=request.model_id,
            architecture=architecture,
            vocab_size=int(text["vocab_size"]),
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=int(text["num_attention_heads"]),
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=int(text["head_dim"]),
            max_position_embeddings=int(text.get("max_position_embeddings", 262144)),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            bos_token_id=config_data.get("bos_token_id", tokenizer.bos_token_id),
            eos_token_id=config_data.get("eos_token_id", tokenizer.eos_token_id),
            pad_token_id=config_data.get("pad_token_id", tokenizer.pad_token_id),
            torch_dtype=str(text.get("torch_dtype", "bfloat16")),
        )
        runtime = request.runtime_config or RuntimeConfig(max_seq_len=min(config.max_position_embeddings, 8192))
        placeholder = torch.empty(0, config.hidden_size, dtype=torch.bfloat16)
        runtime_model = RuntimeModel(
            config=config,
            runtime=runtime,
            embed_tokens=placeholder,
            final_norm_weight=torch.empty(0, dtype=torch.bfloat16),
            lm_head=placeholder,
            extra={
                "family": self.family,
                "checkpoint_format": self.checkpoint_format,
                "config_data": config_data,
                "weight_map": weight_map,
                "model_dir": str(model_path),
            },
        )
        return LoadedModel(
            model_id=request.model_id,
            model_dir=str(model_path),
            config=config,
            tokenizer=tokenizer,
            layer_specs=_build_layer_specs(config),
            runtime_model=runtime_model,
        )


class Qwen38W8A8DirectoryLoader(HybridQwenDirectoryLoader):
    """Eco-Tech Qwen3.8-27B ModelSlim weights."""

    family = "qwen3_8_27b"
    format_names = ("qwen3_8_w8a8", "qwen3.8-w8a8")
    index_filename = "quant_model_weights.safetensors.index.json"
    checkpoint_format = "w8a8-modelslim"

    def _required_weights(self) -> set[str]:
        from pypto_serving.model.qwen3_8_27b.kernel_api import model_config
        from pypto_serving.model.qwen3_8_27b.weight_spec import (
            QWEN38_GLOBAL_RULES,
            qwen38_layer_weight_names,
        )

        required = {rule.source for rule in QWEN38_GLOBAL_RULES}
        for layer_id in range(model_config(self.family).num_hidden_layers):
            required.update(qwen38_layer_weight_names(layer_id))
        return required


class Qwen35DirectoryLoader(HybridQwenDirectoryLoader):
    """Qwen3.5-0.8B BF16 weights with tied embeddings, packed by pypto-lib."""

    family = "qwen3_5_0_8b"
    format_names = ("qwen3_5_0_8b",)
    index_filename = "model.safetensors.index.json"
    checkpoint_format = "safetensors"

    def _required_weights(self) -> set[str]:
        from pypto_serving.model.qwen3_8_27b.kernel_api import load_module, model_config

        return {
            spec.name for spec in load_module("contract").text_weight_specs(model_config(self.family))
            if not spec.is_zero_offset and spec.role != "weight_scale" and spec.name != "lm_head.weight"
        }
