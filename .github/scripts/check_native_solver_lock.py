#!/usr/bin/env python3
"""Fail when uv.lock pins a CVXPY or MOSEK release that the native Exact adapter refuses.

The native MOSEK adapter in ``execution/exact_execution.py`` reads CVXPY's canonical MOSEK
interface and calls the MOSEK 11.2 API, so it runs only on the releases named in its
``QUALIFIED_CVXPY`` and ``QUALIFIED_MOSEK_API``. On any other release every native Exact and
Kernel solve fails, and the execution policy falls back to Ranked. CI has no MOSEK licence, so
those tests skip and CI stays green: Dependabot's CVXPY 1.9.4 update did exactly that. This
check reads the lock and the adapter as text, with the standard library only.

Exit status: 0 when the locked releases are qualified, 1 otherwise.
"""

from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "uv.lock"
ADAPTER = ROOT / "src" / "optimalportfolios" / "execution" / "exact_execution.py"
NAMES = ("QUALIFIED_CVXPY", "QUALIFIED_MOSEK_API")


def qualified(adapter: str) -> dict[str, tuple]:
    """Return the adapter's qualified CVXPY releases and MOSEK API from its source."""
    found = {}
    for node in ast.parse(adapter).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in NAMES):
            found[node.targets[0].id] = tuple(ast.literal_eval(node.value))
    missing = [name for name in NAMES if name not in found]
    if missing:
        raise ValueError(f"{ADAPTER.name} no longer defines {', '.join(missing)}")
    return found


def locked_versions(lock: str, name: str) -> list[str]:
    """Return every version of one package in a uv lock."""
    return [package["version"] for package in tomllib.loads(lock).get("package", [])
            if package.get("name") == name and "version" in package]


def check(lock: str, adapter: str) -> list[str]:
    """Return one message for each locked release the adapter would refuse."""
    allowed = qualified(adapter)
    cvxpy, api = allowed["QUALIFIED_CVXPY"], allowed["QUALIFIED_MOSEK_API"]
    problems = []
    for version in locked_versions(lock, "cvxpy") or ["none"]:
        if version not in cvxpy:
            problems.append(
                f"uv.lock pins cvxpy {version}, but the native Exact adapter is qualified for "
                f"{', '.join(cvxpy)}. Qualify the release with MOSEK and add it to "
                f"QUALIFIED_CVXPY in {ADAPTER.name}, or keep a qualified release in the lock."
            )
    for version in locked_versions(lock, "mosek") or ["none"]:
        if tuple(int(part) for part in version.split(".")[:2] if part.isdigit()) != api:
            problems.append(
                f"uv.lock pins mosek {version}, but the native Exact adapter requires the "
                f"MOSEK {'.'.join(map(str, api))} API (QUALIFIED_MOSEK_API in {ADAPTER.name})."
            )
    return problems


def main() -> int:
    """Check the repository's lock and return the process exit status."""
    problems = check(LOCK.read_text(encoding="utf-8"), ADAPTER.read_text(encoding="utf-8"))
    for problem in problems:
        print(f"ERROR: {problem}", file=sys.stderr)
    if not problems:
        print("uv.lock pins CVXPY and MOSEK releases qualified for the native Exact adapter")
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
