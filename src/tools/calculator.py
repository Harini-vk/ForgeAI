
import ast
import operator
import math


ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod
}


ALLOWED_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg
}


def _evaluate_node(node):

    if isinstance(node, ast.Constant):

        if type(node.value) not in (int, float):
            raise ValueError("Only numbers are allowed.")

        result = node.value

    elif isinstance(node, ast.BinOp):

        operation = ALLOWED_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported arithmetic operator.")

        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)

        result = operation(left, right)

    elif isinstance(node, ast.UnaryOp):

        operation = ALLOWED_UNARY_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported unary operator.")

        result = operation(_evaluate_node(node.operand))

    else:
        raise ValueError("Invalid arithmetic expression.")

    if not math.isfinite(result) or abs(result) > 1e15:
        raise ValueError("Result exceeds allowed numeric limits.")

    return result


def calculate(expression: str) -> dict:

    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression cannot be empty.")

    if len(expression) > 200:
        raise ValueError("Expression is too long.")

    try:

        tree = ast.parse(
            expression.strip(),
            mode="eval"
        )

        result = _evaluate_node(tree.body)

    except (SyntaxError, ArithmeticError, RecursionError) as exc:

        raise ValueError(
            f"Invalid calculation: {exc}"
        ) from exc

    return {
        "expression": expression,
        "result": result
    }
