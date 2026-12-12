"""Host-side AST safety and anti-cheat policy checks before container launch."""

from __future__ import annotations

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class AstPolicy:
    """Declarative static AST restrictions enforced on candidate source code."""

    forbidden_imports: tuple[str, ...] = ()
    forbidden_calls: tuple[str, ...] = ("eval", "exec", "compile", "__import__")
    forbidden_methods: tuple[str, ...] = ()
    forbidden_attrs: tuple[str, ...] = (
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
    )


def check_ast_policy(source_code: str, policy: AstPolicy) -> list[str]:
    """Return human-readable AST policy violations (empty list if compliant)."""
    tree = ast.parse(source_code.lstrip("\ufeff"))
    violations: list[str] = []

    blocked_imports = set(policy.forbidden_imports)
    blocked_calls = set(policy.forbidden_calls)
    blocked_methods = set(policy.forbidden_methods)
    blocked_attrs = set(policy.forbidden_attrs)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and blocked_imports:
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in blocked_imports:
                    violations.append(f"Forbidden import '{alias.name}'.")
        elif isinstance(node, ast.ImportFrom) and node.module and blocked_imports:
            root = node.module.split(".")[0]
            if root in blocked_imports:
                violations.append(f"Forbidden import from '{node.module}'.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in blocked_calls:
                violations.append(f"Forbidden call '{node.func.id}()'.")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in blocked_methods:
                violations.append(f"Forbidden method '.{node.func.attr}()'.")
        elif isinstance(node, ast.Attribute) and node.attr in blocked_attrs:
            violations.append(f"Forbidden attribute '.{node.attr}'.")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in blocked_attrs:
                violations.append(f"Forbidden attribute literal '{node.value}'.")

    return list(dict.fromkeys(violations))