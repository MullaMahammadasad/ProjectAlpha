"""AST syntax checks and docstring/formatting-insensitive canonical hashing."""

from __future__ import annotations

import ast
import hashlib


class _DocstringStripper(ast.NodeTransformer):
    def _strip(self, node: ast.AST) -> ast.AST:
        self.generic_visit(node)
        body = getattr(node, "body", None)
        if isinstance(body, list) and body:
            first = body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                if len(body) > 1 or isinstance(node, ast.Module):
                    body.pop(0)
                else:
                    body[0] = ast.Pass()
        return node

    def visit_Module(self, node: ast.Module) -> ast.AST:
        return self._strip(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._strip(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._strip(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        return self._strip(node)


def validate_python_syntax(source_code: str) -> ast.Module:
    return ast.parse(source_code.lstrip("\ufeff"))


def canonicalize_ast(source_code: str) -> str:
    tree = validate_python_syntax(source_code)
    cleaned = _DocstringStripper().visit(tree)
    ast.fix_missing_locations(cleaned)
    return ast.dump(cleaned, annotate_fields=True, include_attributes=False)


def ast_hash(source_code: str) -> str:
    return hashlib.sha256(canonicalize_ast(source_code).encode("utf-8")).hexdigest()