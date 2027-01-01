"""Import selected definitions from source trees whose optional frameworks conflict with the test environment."""

import ast
from pathlib import Path
from types import SimpleNamespace


def definitions(path: Path, names: str, **dependencies):
    selected = names.split()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in selected
    ]
    assert set(selected) == {node.name for node in tree.body}
    tree.body.insert(
        0,
        ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        ),
    )
    namespace = {"__name__": path.stem, **dependencies}
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in selected})
