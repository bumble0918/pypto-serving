# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for the AST one-way model-family import guard."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_guard_module():
    script_path = REPO_ROOT / "tests" / "lint" / "check_model_imports.py"
    spec = importlib.util.spec_from_file_location("check_model_imports", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_synthetic_repo(root: Path) -> None:
    _write(root / "pypto_serving" / "__init__.py", "")
    _write(root / "pypto_serving" / "model" / "__init__.py", "")
    _write(root / "pypto_serving" / "model" / "common" / "__init__.py", "")
    _write(root / "pypto_serving" / "model" / "alpha" / "__init__.py", "")


def test_repo_has_no_unapproved_or_stale_model_imports():
    guard = _load_guard_module()
    new_violations, stale_entries = guard.check_repo(REPO_ROOT)
    assert new_violations == []
    assert stale_entries == []


def test_detects_direct_from_relative_type_checking_and_literal_dynamic_imports(tmp_path):
    guard = _load_guard_module()
    _make_synthetic_repo(tmp_path)
    _write(
        tmp_path / "pypto_serving" / "serving" / "bad.py",
        "\n".join(
            [
                "import builtins",
                "import importlib",
                "from typing import TYPE_CHECKING",
                "import pypto_serving.model.alpha.x",
                "from pypto_serving.model.alpha import y",
                "from pypto_serving.model import alpha",
                "from ..model.alpha import z",
                "if TYPE_CHECKING:",
                "    from pypto_serving.model.alpha.types import T",
                "def load():",
                "    return importlib.import_module('pypto_serving.model.alpha.exec')",
                "def load_builtin():",
                "    return builtins.__import__('pypto_serving.model.alpha.dyn')",
            ]
        )
        + "\n",
    )

    new_violations, stale_entries = guard.check_repo(tmp_path, allowlist=frozenset())
    assert stale_entries == []
    targets = {v.target_module for v in new_violations}
    assert targets == {
        "pypto_serving.model.alpha.x",
        "pypto_serving.model.alpha",
        "pypto_serving.model.alpha.types",
        "pypto_serving.model.alpha.exec",
        "pypto_serving.model.alpha.dyn",
    }
    assert len(new_violations) == 7


def test_allows_common_shared_model_modules_and_dynamic_variables(tmp_path):
    guard = _load_guard_module()
    _make_synthetic_repo(tmp_path)
    _write(
        tmp_path / "pypto_serving" / "serving" / "good.py",
        "\n".join(
            [
                "import builtins",
                "import importlib",
                "from pypto_serving.model.common.executor.executor import ModelExecutor",
                "from pypto_serving.model.registry import resolve_executor_cls",
                "from pypto_serving.model.tokenizer import load_tokenizer",
                "def load(target: str):",
                "    return importlib.import_module(target)",
            ]
        )
        + "\n",
    )
    _write(
        tmp_path / "pypto_serving" / "model" / "alpha" / "internal.py",
        "from pypto_serving.model.alpha import helper\n",
    )

    new_violations, stale_entries = guard.check_repo(tmp_path, allowlist=frozenset())
    assert new_violations == []
    assert stale_entries == []


def test_stale_allowlist_entry_fails_shrink_only_check(tmp_path):
    guard = _load_guard_module()
    _make_synthetic_repo(tmp_path)
    _write(tmp_path / "pypto_serving" / "serving" / "clean.py", "X = 1\n")

    stale = ("pypto_serving/serving/removed.py", "pypto_serving.model.alpha.old")
    new_violations, stale_entries = guard.check_repo(tmp_path, allowlist=frozenset({stale}))
    assert new_violations == []
    assert stale_entries == [stale]
