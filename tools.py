from __future__ import annotations

import ast
import json
import operator
from typing import Any, Callable
from urllib.parse import quote

import requests

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported expression.")


def calculate(expression: str) -> str:
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_node(tree)
        if result.is_integer():
            return str(int(result))
        return f"{result:.6g}"
    except Exception as exc:
        return f"Calculation error: {exc}"


def wiki_summary(topic: str) -> str:
    cleaned = topic.strip()
    if not cleaned:
        return "Error: topic cannot be empty."

    slug = quote(cleaned.replace(" ", "_"), safe="")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    headers = {"User-Agent": "GenAICapstoneStudio/1.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=8)
        if resp.status_code == 404:
            return f"No Wikipedia article found for '{cleaned}'."
        resp.raise_for_status()
        data = resp.json()
        title = data.get("title", cleaned)
        extract = data.get("extract", "").strip()
        if not extract:
            return f"No summary text available for '{title}'."
        return f"{title}: {extract}"
    except requests.RequestException as exc:
        return f"Wikipedia request failed: {exc}"


def format_json_note(title: str, bullets: list[str]) -> str:
    payload = {
        "title": title.strip(),
        "bullets": [str(item).strip() for item in bullets if str(item).strip()],
    }
    return json.dumps(payload, indent=2)


TOOL_REGISTRY: dict[str, Callable[..., str]] = {
    "calculate": calculate,
    "wiki_summary": wiki_summary,
    "format_json_note": format_json_note,
}

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a basic arithmetic expression safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, e.g. '(12 + 8) * 3 / 4'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wiki_summary",
            "description": "Fetch a concise Wikipedia summary for a topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Topic or article title to look up.",
                    }
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "format_json_note",
            "description": "Format a title and list of bullet points as a structured JSON note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Heading for the note.",
                    },
                    "bullets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of concise bullet points.",
                    },
                },
                "required": ["title", "bullets"],
            },
        },
    },
]
