"""Check the execution module headers and all function signatures without importing solvers."""

import ast
from pathlib import Path

import pytest


def test_execution_annotation_contract() -> None:
    """List each missing module header or incomplete function, including nested helpers."""
    root = Path(__file__).resolve().parents[1]
    modules = sorted(path for path in root.rglob("*.py")
                     if not {"tests", "run_local"}.intersection(path.relative_to(root).parts))
    assert modules, "No execution modules found"
    missing = []
    for path in modules:
        name = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=name)
        if not (ast.get_docstring(tree) or "").strip():
            missing.append(f"{name}: missing module docstring")
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = node.args
            params = [*args.posonlyargs, *args.args, args.vararg, *args.kwonlyargs, args.kwarg]
            gaps = [p.arg for p in params if p is not None and p.arg not in {"self", "cls"}
                    and p.annotation is None]
            if node.returns is None:
                gaps.append("return")
            if gaps:
                missing.append(f"{name}:{node.lineno} {node.name}: {', '.join(gaps)}")
    if missing:
        pytest.fail(f"{len(missing)} incomplete definitions:\n" + "\n".join(missing),
                    pytrace=False)
