# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tokenizer adapter for GLM-5.3-Flash."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pypto_serving.model.tokenizer import TransformersTokenizerAdapter


def _load_termination_ids(model_dir: str) -> tuple[int, ...]:
    generation_path = Path(model_dir) / "generation_config.json"
    if not generation_path.exists():
        return ()
    eos = json.loads(generation_path.read_text()).get("eos_token_id")
    values = eos if isinstance(eos, list) else [] if eos is None else [eos]
    return tuple(int(value) for value in values)


@dataclass
class Glm53TokenizerAdapter(TransformersTokenizerAdapter):
    """GLM tokenizer with the published generation termination tokens."""

    termination_ids: tuple[int, ...] = ()

    @classmethod
    def from_pretrained(cls, model_dir: str, trust_remote_code: bool = False) -> "Glm53TokenizerAdapter":
        adapter = super().from_pretrained(model_dir, trust_remote_code=trust_remote_code)
        adapter.termination_ids = _load_termination_ids(model_dir)
        return adapter

    @classmethod
    def from_tokenizer_file(cls, model_dir: str) -> "Glm53TokenizerAdapter":
        adapter = super().from_tokenizer_file(model_dir)
        adapter.termination_ids = _load_termination_ids(model_dir)
        return adapter

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        return self.termination_ids or super().eos_token_ids
