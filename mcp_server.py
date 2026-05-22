"""
mcp_server.py — FastMCP server exposing three tools over stdio transport.

Tools
-----
web_search      : DuckDuckGo full-text search (free, no API key required)
wikipedia_fetch : Fetch a full Wikipedia article (summary + content)
calculator      : Safe AST-based math expression evaluator

Run standalone:  python mcp_server.py
The agent connects to it via stdio_client as a subprocess.
"""
from __future__ import annotations

import ast
import json
import operator
import sys

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Agent6 Tools")


# ---------------------------------------------------------------------------
# Tool: web_search
# ---------------------------------------------------------------------------

@mcp.tool()
def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo.

    Returns a JSON object with a 'results' array, each item having:
    title, body (snippet), and url.
    """
    try:
        from duckduckgo_search import DDGS

        raw = list(DDGS().text(query, max_results=max_results))
        if not raw:
            return json.dumps({"query": query, "results": [], "message": "No results found"})

        results = [
            {
                "title": r.get("title", ""),
                "body":  r.get("body", ""),
                "url":   r.get("href", ""),
            }
            for r in raw
        ]
        return json.dumps({"query": query, "results": results}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"error": str(exc), "results": []})


# ---------------------------------------------------------------------------
# Tool: wikipedia_fetch
# ---------------------------------------------------------------------------

@mcp.tool()
def wikipedia_fetch(topic: str) -> str:
    """
    Fetch a Wikipedia article for *topic*.

    Returns the article title, URL, summary, and full content as plain text.
    Large articles will exceed 4 KB and will be saved to the artifact store
    by the Action module — the tool itself always returns the full text.
    """
    try:
        import wikipedia

        wikipedia.set_lang("en")

        try:
            page = wikipedia.page(topic, auto_suggest=True)
        except wikipedia.DisambiguationError as e:
            # Pick the first disambiguation option
            page = wikipedia.page(e.options[0], auto_suggest=False)
        except wikipedia.PageError:
            results = wikipedia.search(topic, results=3)
            if not results:
                return f"Error: No Wikipedia page found for '{topic}'"
            page = wikipedia.page(results[0], auto_suggest=False)

        return (
            f"# {page.title}\n\n"
            f"URL: {page.url}\n\n"
            f"## Summary\n{page.summary}\n\n"
            f"## Full Content\n{page.content}"
        )
    except Exception as exc:
        return f"Error fetching Wikipedia article for '{topic}': {exc}"


# ---------------------------------------------------------------------------
# Tool: calculator
# ---------------------------------------------------------------------------

_SAFE_OPS = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.Pow:      operator.pow,
    ast.Mod:      operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub:     operator.neg,
    ast.UAdd:     operator.pos,
}

_SAFE_NAMES = {
    "abs": abs, "round": round, "min": min, "max": max,
    "sum": sum, "pow": pow, "int": int, "float": float,
    "sqrt": __import__("math").sqrt,
    "pi":   __import__("math").pi,
    "e":    __import__("math").e,
}


def _safe_eval(node: ast.expr) -> float | int:
    if isinstance(node, ast.Constant):
        return node.value  # type: ignore[return-value]
    if isinstance(node, ast.BinOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op(_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
        return op(_safe_eval(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Complex calls not supported")
        name = node.func.id
        if name not in _SAFE_NAMES:
            raise ValueError(f"Unknown function: {name}")
        args = [_safe_eval(a) for a in node.args]
        return _SAFE_NAMES[name](*args)
    if isinstance(node, ast.Name):
        if node.id in _SAFE_NAMES:
            return _SAFE_NAMES[node.id]  # type: ignore[return-value]
        raise ValueError(f"Unknown name: {node.id}")
    raise ValueError(f"Unsupported expression type: {type(node).__name__}")


@mcp.tool()
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression safely using AST parsing (no exec/eval).

    Supports: +, -, *, /, **, %, //, abs, round, min, max, sqrt, pi, e.
    Returns the result as a string, or an error message.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run(transport="stdio")
