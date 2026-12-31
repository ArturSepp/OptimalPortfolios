"""Check imports in public repository scripts without executing the scripts."""
import ast
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path


def _public_workspaces(root: Path) -> set[str]:
    """Read the publication policy's literal allowlist without importing its script."""
    policy = root / '.github/scripts/check_paper_policy.py'
    for node in ast.parse(policy.read_bytes(), filename=str(policy)).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'PUBLIC_WORKSPACES'
            for target in node.targets
        ):
            names = ast.literal_eval(node.value)
            assert names and all(Path(name).name == name and name != '..' for name in names)
            return names
    raise AssertionError('Paper policy has no PUBLIC_WORKSPACES allowlist')


def test_repository_symbols(root: Path) -> None:
    """Resolve absolute OP imports, including aliases and imports inside functions."""
    folders = [root / 'examples', root / 'tools']
    folders.extend(root / 'papers' / name for name in _public_workspaces(root))
    paths = sorted(path for folder in folders for path in folder.rglob('*.py'))
    assert paths, 'No public repository scripts found'
    missing = []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_bytes(), filename=relative)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            if node.module.split('.')[0] != 'optimalportfolios':
                continue
            module = import_module(node.module)
            for alias in node.names:
                if alias.name == '*' or hasattr(module, alias.name):
                    continue
                submodule = f'{node.module}.{alias.name}'
                if hasattr(module, '__path__') and find_spec(submodule) is not None:
                    continue
                missing.append(f'{relative}:{node.lineno}: from {node.module} import {alias.name}')
    assert not missing, 'Unresolved repository imports:\n' + '\n'.join(missing)
