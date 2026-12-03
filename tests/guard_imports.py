"""Static import-graph helper for label-leakage guards (checklist 0.5)."""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from pathlib import Path


def _module_name_for_file(root: Path, path: Path) -> str:
    rel = path.resolve().relative_to((root / "rc").resolve())
    if rel.name == "__init__.py":
        parts = list(rel.parts[:-1])
    else:
        parts = list(rel.with_suffix("").parts)
    if not parts:
        return "rc"
    return "rc." + ".".join(parts)


def _containing_package(module: str, is_init: bool) -> str:
    if is_init:
        return module
    if "." not in module:
        return ""
    return module.rsplit(".", 1)[0]


def _resolve_from_import(module: str, is_init: bool, node: ast.ImportFrom) -> list[str]:
    """Resolve ImportFrom targets to absolute ``rc.*`` module names."""
    if node.level and node.level > 0:
        package = _containing_package(module, is_init)
        parts = package.split(".") if package else []
        if node.level > len(parts):
            return []
        base_parts = parts[: len(parts) - node.level + 1]
        if node.module:
            abs_base = ".".join(base_parts + node.module.split("."))
        else:
            abs_base = ".".join(base_parts)
    else:
        abs_base = node.module or ""

    if not (abs_base == "rc" or abs_base.startswith("rc.")):
        return []

    targets = [abs_base]
    for alias in node.names:
        if alias.name == "*":
            continue
        targets.append(f"{abs_base}.{alias.name}")
    return targets


def _imports_from_source(module: str, is_init: bool, source: str) -> set[str]:
    tree = ast.parse(source)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "rc" or name.startswith("rc."):
                    found.add(name)
        elif isinstance(node, ast.ImportFrom):
            for target in _resolve_from_import(module, is_init, node):
                if target == "rc" or target.startswith("rc."):
                    found.add(target)
    return found


def _is_forbidden_module(name: str, forbidden_pkgs: tuple[str, ...]) -> bool:
    for pkg in forbidden_pkgs:
        prefix = f"rc.{pkg}"
        if name == prefix or name.startswith(prefix + "."):
            return True
    return False


def _is_grading_module(name: str, target: str) -> bool:
    prefix = f"rc.{target}"
    return name == prefix or name.startswith(prefix + ".")


def _find_path(
    graph: dict[str, set[str]],
    start: str,
    is_goal,
) -> list[str] | None:
    queue: deque[list[str]] = deque([[start]])
    seen = {start}
    while queue:
        path = queue.popleft()
        node = path[-1]
        if len(path) > 1 and is_goal(node):
            return path
        for nxt in sorted(graph.get(node, ())):
            if nxt in seen:
                continue
            seen.add(nxt)
            queue.append(path + [nxt])
    return None


def find_forbidden_imports(
    root: Path,
    forbidden_pkgs: tuple[str, ...] = ("infer", "model", "interp", "render"),
    target: str = "grading",
) -> list[tuple[str, list[str]]]:
    """Return ``(module, chain)`` for paths from forbidden packages into grading.

    Chains include transitive imports, for example
    ``["rc.render.prompts", "rc.data.cards", "rc.grading.labels"]``.
    """
    rc_root = root / "rc"
    if not rc_root.is_dir():
        return []

    graph: dict[str, set[str]] = defaultdict(set)
    modules: list[str] = []

    for path in sorted(rc_root.rglob("*.py")):
        module = _module_name_for_file(root, path)
        modules.append(module)
        is_init = path.name == "__init__.py"
        source = path.read_text(encoding="utf-8")
        for dep in _imports_from_source(module, is_init, source):
            graph[module].add(dep)

    for deps in list(graph.values()):
        for dep in deps:
            graph.setdefault(dep, set())

    offenders: list[tuple[str, list[str]]] = []
    for module in modules:
        if not _is_forbidden_module(module, forbidden_pkgs):
            continue
        path = _find_path(graph, module, lambda n: _is_grading_module(n, target))
        if path is not None:
            offenders.append((module, path))
    return offenders
