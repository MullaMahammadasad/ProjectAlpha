import ast
import math


class CodeEvaluator:
    def validate(self, code: str):
        try:
            tree = ast.parse(code)
        except SyntaxError as error:
            return False, f"Syntax error: {error}"

        # Only allow a simple solve() function and basic expressions.
        allowed_nodes = (
            ast.Module,
            ast.FunctionDef,
            ast.arguments,
            ast.Return,
            ast.Expr,
            ast.Constant,
            ast.BinOp,
            ast.UnaryOp,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.FloorDiv,
            ast.Mod,
            ast.Pow,
            ast.USub,
            ast.UAdd,
            ast.Load,
        )

        for node in ast.walk(tree):
            if not isinstance(node, allowed_nodes):
                return False, f"Disallowed syntax: {type(node).__name__}"

        functions = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
        ]

        if len(functions) != 1 or functions[0].name != "solve":
            return False, "Code must contain exactly one solve() function"

        if functions[0].args.args or functions[0].args.vararg or functions[0].args.kwarg:
            return False, "solve() must not accept arguments"

        return True, "Code passed validation"

    def evaluate(self, code: str, expected):
        valid, message = self.validate(code)

        if not valid:
            return False, message

        # Restricted expression evaluator; does not execute generated Python.
        function = ast.parse(code).body[0]
        expression = function.body[0]

        if not isinstance(expression, ast.Return) or expression.value is None:
            return False, "solve() must return a single expression"

        try:
            result = self._calculate(expression.value)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as error:
            return False, f"Evaluation error: {error}"

        if isinstance(result, float) and not math.isfinite(result):
            return False, "Result is not finite"

        return result == expected, f"Result: {result}; Expected: {expected}"

    def _calculate(self, node):
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError("Only numeric constants are allowed")
            return node.value

        if isinstance(node, ast.UnaryOp):
            value = self._calculate(node.operand)
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return value

        if isinstance(node, ast.BinOp):
            left = self._calculate(node.left)
            right = self._calculate(node.right)

            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Mod):
                return left % right
            if isinstance(node.op, ast.Pow):
                if abs(right) > 100 or abs(left) > 1_000_000:
                    raise ValueError("Exponentiation limit exceeded")
                return left ** right

        raise ValueError("Unsupported expression")