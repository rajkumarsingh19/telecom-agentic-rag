"""Agent tools: document search and a restricted arithmetic calculator."""
import ast
import operator
from src.retriever import DocumentRetriever

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

def safe_calculate(expression: str) -> float:
    """Evaluate arithmetic only; never use eval() on model-provided text."""
    tree = ast.parse(expression, mode="eval")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 8:
                raise ValueError("Exponent magnitude is limited to 8.")
            return _ALLOWED_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
            return _ALLOWED_OPERATORS[type(node.op)](visit(node.operand))
        raise ValueError("Only basic arithmetic (+, -, *, /, **, unary +/-) is allowed.")

    value = visit(tree)
    if not isinstance(value, (int, float)):
        raise ValueError("Expression did not produce a number.")
    return value

class TelecomTools:
    def __init__(self):
        self.retriever = DocumentRetriever()

    def search_docs(self, query: str) -> str:
        hits = self.retriever.search(query)
        if not hits:
            return "No relevant document chunks found."
        return "\n\n".join(
            f"Source: {hit['source']}\nEvidence: {hit['text']}"
            for hit in hits
        )

    @staticmethod
    def calculator(expression: str) -> str:
        return str(safe_calculate(expression))
