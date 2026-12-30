# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Format loader for DeepSeek V4 Flash W8A8 checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from pypto_serving.config.types import LoadedModel, ModelConfig, RuntimeConfig, RuntimeModel
from pypto_serving.model.deepseek.registration import is_deepseek_v4_config
from pypto_serving.model.model_family import read_model_config
from pypto_serving.model.model_loader import (
    ModelLoadRequest,
    SafetensorsDirectoryLoader,
    _build_layer_specs,
    _load_safetensors_weight_map,
)
from pypto_serving.model.tokenizer import TokenizerAdapter, load_tokenizer


class DeepSeekV4W8A8DirectoryLoader(SafetensorsDirectoryLoader):
    """Lazy loader for the local DeepSeekV4 Flash W8A8 checkpoint."""

    format_names = ("deepseek_v4_w8a8", "deepseek-v4-w8a8", "dsv4-w8a8")

    def _recognises(self, model_path: Path) -> bool:
        """Require a shard index and a config that names DeepSeekV4.

        Stricter than the Hugging Face loader on purpose: this one only claims a directory it
        can actually serve, so an unreadable config is a "no" rather than an error — the
        registry goes on to ask the next loader.
        """
        if not (model_path / "model.safetensors.index.json").exists():
            return False
        config_data = read_model_config(model_path)
        return is_deepseek_v4_config(config_data)

    def load(self, request: ModelLoadRequest) -> LoadedModel:
        """Load tokenizer and metadata without materializing all quantized weights."""
        model_path = Path(request.model_dir)
        config_path = model_path / "config.json"
        index_path = model_path / "model.safetensors.index.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing config.json in {model_path}")
        if not index_path.exists():
            raise FileNotFoundError(f"Missing model.safetensors.index.json in {model_path}")

        config_data = json.loads(config_path.read_text())
        if not is_deepseek_v4_config(config_data):
            raise ValueError(f"{model_path} is not a DeepSeekV4 checkpoint")
        quantization = config_data.get("quantization_config", {})
        if quantization.get("quant_method") != "compressed-tensors":
            raise ValueError(
                "DeepSeekV4 serving requires the W8A8 compressed-tensors checkpoint; "
                f"got quant_method={quantization.get('quant_method')!r}"
            )

        trust_remote_code = bool(request.loader_options.get("trust_remote_code", False))
        tokenizer = load_tokenizer(model_path, trust_remote_code=trust_remote_code)
        config = _build_deepseek_v4_model_config(request.model_id, config_data, tokenizer)
        runtime = request.runtime_config or RuntimeConfig(max_seq_len=min(config.max_position_embeddings, 8192))
        layer_specs = _build_layer_specs(config)
        weight_map = _load_safetensors_weight_map(model_path)
        _validate_deepseek_v4_weight_index(weight_map, config_data)

        placeholder = torch.empty(0, config.hidden_size, dtype=torch.bfloat16)
        runtime_model = RuntimeModel(
            config=config,
            runtime=runtime,
            embed_tokens=placeholder,
            final_norm_weight=torch.empty(0, dtype=torch.bfloat16),
            lm_head=placeholder,
            extra={
                "family": "deepseek_v4",
                "checkpoint_format": "w8a8-compressed-tensors",
                "config_data": config_data,
                "quantization_config": quantization,
                "weight_map": weight_map,
                "model_dir": str(model_path),
                "compress_ratios": tuple(int(ratio) for ratio in config_data["compress_ratios"]),
            },
        )

        return LoadedModel(
            model_id=request.model_id,
            model_dir=str(model_path),
            config=config,
            tokenizer=tokenizer,
            layer_specs=layer_specs,
            runtime_model=runtime_model,
        )


def _build_deepseek_v4_model_config(
    model_id: str,
    config_data: dict,
    tokenizer: TokenizerAdapter,
) -> ModelConfig:
    """Build internal metadata for DeepSeekV4 Flash."""
    return ModelConfig(
        model_id=model_id,
        architecture=str(config_data.get("architectures", ["DeepseekV4ForCausalLM"])[0]),
        vocab_size=int(config_data["vocab_size"]),
        hidden_size=int(config_data["hidden_size"]),
        intermediate_size=int(config_data["moe_intermediate_size"]),
        num_hidden_layers=int(config_data["num_hidden_layers"]),
        num_attention_heads=int(config_data["num_attention_heads"]),
        num_key_value_heads=int(config_data.get("num_key_value_heads", 1)),
        head_dim=int(config_data["head_dim"]),
        max_position_embeddings=int(config_data["max_position_embeddings"]),
        rms_norm_eps=float(config_data["rms_norm_eps"]),
        rope_theta=float(config_data["rope_theta"]),
        bos_token_id=config_data.get("bos_token_id", tokenizer.bos_token_id),
        eos_token_id=config_data.get("eos_token_id", tokenizer.eos_token_id),
        pad_token_id=config_data.get("pad_token_id", tokenizer.pad_token_id),
        torch_dtype=str(config_data.get("torch_dtype", "bfloat16")),
    )


def _validate_deepseek_v4_weight_index(weight_map: dict[str, str], config_data: dict) -> None:
    """Fail early if the W8A8 checkpoint does not expose required tensor names."""
    required = [
        "embed.weight",
        "norm.weight",
        "head.weight",
        "layers.0.attn.wq_b.weight",
        "layers.0.attn.wq_b.scale",
        "layers.0.attn.wo_b.weight",
        "layers.0.attn.wo_b.scale",
        "layers.0.ffn.experts.0.w1.weight",
        "layers.0.ffn.experts.0.w1.scale",
    ]
    missing = [name for name in required if name not in weight_map]
    if missing:
        raise KeyError(f"DeepSeekV4 W8A8 checkpoint is missing required tensors: {', '.join(missing)}")
    ratios = config_data.get("compress_ratios")
    # One entry per hidden layer plus one per MTP/DSpark draft layer.  The MTP
    # release ships a single extra entry, the DSpark release three; serving
    # consumes only the hidden-layer prefix, so anything at least that long
    # with the final entry present is valid.
    if not isinstance(ratios, list) or len(ratios) < int(config_data["num_hidden_layers"]) + 1:
        raise ValueError(
            "DeepSeekV4 config compress_ratios must include one entry per hidden layer "
            "plus the draft/final entries"
        )
