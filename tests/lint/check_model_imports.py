# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check one-way import boundaries from shared layers into model-family packages."""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

GUARDED_PACKAGES: tuple[str, ...] = ("cli", "config", "serving", "pd", "router")
NON_FAMILY_MODEL_DIRS: frozenset[str] = frozenset({"common"})
DYNAMIC_IMPORT_NAMES: frozenset[str] = frozenset({"import_module", "__import__"})

# Shrink-only baseline of existing (file, target_module) reverse imports.
# Do not add new entries; remove entries as reverse imports are eliminated.
ALLOWLIST: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class Violation:
    """One forbidden import targeting a model-family package."""

    rel_path: str
    lineno: int
    target_module: str


def discover_model_families(repo_root: Path) -> frozenset[str]:
    """Return directory names under ``pypto_serving/model/`` representing model families."""
    model_dir = repo_root / "pypto_serving" / "model"
    if not model_dir.is_dir():
        return frozenset()
    return frozenset(
        entry.name
        for entry in model_dir.iterdir()
        if entry.is_dir()
        and entry.name not in NON_FAMILY_MODEL_DIRS
        and not entry.name.startswith((".", "_"))
    )


def _match_family_module(module: str, families: frozenset[str]) -> bool:
    """Return whether ``module`` names ``pypto_serving.model.<family>`` or a submodule."""
    parts = module.split(".")
    return (
        len(parts) >= 3
        and parts[0] == "pypto_serving"
        and parts[1] == "model"
        and parts[2] in families
    )


def _resolve_import_from(pkg_parts: tuple[str, ...], level: int, module: str | None) -> str:
    """Resolve an ``ast.ImportFrom`` node to its dotted module name."""
    if level == 0:
        return module or ""
    ascend = level - 1
    if ascend > len(pkg_parts):
        base: tuple[str, ...] = ()
    elif ascend == 0:
        base = pkg_parts
    else:
        base = pkg_parts[:-ascend]
    if module:
        return ".".join((*base, module))
    return ".".join(base)


def _is_dynamic_import_call(node: ast.Call) -> bool:
    """Return whether ``node`` calls ``import_module`` or ``__import__``."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in DYNAMIC_IMPORT_NAMES
    if isinstance(func, ast.Attribute):
        return func.attr in DYNAMIC_IMPORT_NAMES
    return False


def scan_file(path: Path, repo_root: Path, families: frozenset[str]) -> list[Violation]:
    """Scan one Python file for imports targeting ``pypto_serving.model.<family>``."""
    rel_path = path.relative_to(repo_root).as_posix()
    pkg_parts = tuple(rel_path.split("/")[:-1])
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)

    violations: list[Violation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _match_family_module(alias.name, families):
                    violations.append(Violation(rel_path, node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_import_from(pkg_parts, node.level, node.module)
            if _match_family_module(resolved, families):
                violations.append(Violation(rel_path, node.lineno, resolved))
            elif resolved == "pypto_serving.model":
                for alias in node.names:
                    if alias.name in families:
                        violations.append(
                            Violation(rel_path, node.lineno, f"pypto_serving.model.{alias.name}")
                        )
        elif isinstance(node, ast.Call) and _is_dynamic_import_call(node) and node.args:
            first_arg = node.args[0]
            if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                if _match_family_module(first_arg.value, families):
                    violations.append(Violation(rel_path, node.lineno, first_arg.value))
    violations.sort(key=lambda v: (v.rel_path, v.lineno, v.target_module))
    return violations


def scan_repo(repo_root: Path) -> list[Violation]:
    """Scan all guarded packages in ``repo_root`` for model-family imports."""
    families = discover_model_families(repo_root)
    if not families:
        return []
    violations: list[Violation] = []
    for pkg in GUARDED_PACKAGES:
        pkg_dir = repo_root / "pypto_serving" / pkg
        if not pkg_dir.is_dir():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            violations.extend(scan_file(py_file, repo_root, families))
    return violations


def check_repo(
    repo_root: Path,
    allowlist: frozenset[tuple[str, str]] = ALLOWLIST,
) -> tuple[list[Violation], list[tuple[str, str]]]:
    """Return ``(new_violations, stale_allowlist_entries)`` for ``repo_root``."""
    all_violations = scan_repo(repo_root)
    new_violations = [v for v in all_violations if (v.rel_path, v.target_module) not in allowlist]
    present = {(v.rel_path, v.target_module) for v in all_violations}
    stale_entries = sorted(allowlist - present)
    return new_violations, stale_entries


def main(argv: list[str] | None = None) -> int:
    """CLI entry point checking one-way model-family import boundaries."""
    repo_root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parents[2]
    new_violations, stale_entries = check_repo(repo_root)

    if new_violations:
        print(
            "ERROR: forbidden import(s) from shared layers into pypto_serving.model.<family>:",
            file=sys.stderr,
        )
        for violation in new_violations:
            print(
                f"  {violation.rel_path}:{violation.lineno}: {violation.target_module}",
                file=sys.stderr,
            )

    if stale_entries:
        print(
            "ERROR: stale ALLOWLIST entries in tests/lint/check_model_imports.py "
            "(remove them to keep the allowlist shrink-only):",
            file=sys.stderr,
        )
        for rel_path, target_module in stale_entries:
            print(f"  ({rel_path!r}, {target_module!r})", file=sys.stderr)

    if new_violations or stale_entries:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
