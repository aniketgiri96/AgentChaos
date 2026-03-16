"""Mock tool environment — deterministic simulated tools for agent execution."""

from __future__ import annotations

import ast
import hashlib
import math
import operator
from typing import Any


def _seed_from(text: str) -> int:
    """Derive a stable integer seed from input text."""
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


def _pick(items: list, text: str) -> Any:
    """Deterministically pick from a list based on input hash."""
    return items[_seed_from(text) % len(items)]


# ── Tool implementations ─────────────────────────────────────────────

def search(query: str | dict) -> dict:
    """Simulated search engine returning 3-5 results."""
    q = query if isinstance(query, str) else str(query.get("query", query))
    seed = _seed_from(q)
    n_results = (seed % 3) + 3  # 3-5 results

    snippets = [
        f"Wikipedia article about {q}: comprehensive overview and key facts.",
        f"News article: Recent developments regarding {q} — updated analysis.",
        f"Research paper discussing {q}: methodology and findings summary.",
        f"Blog post: A practical guide to understanding {q} in depth.",
        f"Forum discussion on {q} with expert opinions and community insights.",
        f"Official documentation for {q}: reference material and specifications.",
    ]
    results = []
    for i in range(n_results):
        idx = (seed + i) % len(snippets)
        results.append({"title": f"Result {i+1}", "snippet": snippets[idx], "url": f"https://example.com/{seed+i}"})
    return {"results": results, "total": n_results}


def calculator(expression: str | dict) -> dict:
    """Safe math expression evaluator."""
    expr = expression if isinstance(expression, str) else str(expression.get("expression", expression))

    # Safe evaluation using ast
    allowed_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
    }

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in allowed_ops:
                raise ValueError(f"Unsupported operator: {op_type.__name__}")
            return allowed_ops[op_type](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in allowed_ops:
                raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
            return allowed_ops[op_type](_eval(node.operand))
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval(tree)
        return {"expression": expr, "result": round(result, 6)}
    except Exception as e:
        return {"expression": expr, "error": f"Evaluation failed: {e}"}


def weather_api(city: str | dict) -> dict:
    """Simulated weather API returning temperature and condition."""
    c = city if isinstance(city, str) else str(city.get("city", city))
    seed = _seed_from(c)

    temps = [15, 18, 21, 24, 27, 30, 33, 8, 12, -2, 5, 35]
    conditions = ["sunny", "cloudy", "rain", "snow", "partly cloudy", "thunderstorm", "foggy", "clear"]
    humidities = [30, 45, 55, 65, 70, 80, 85, 90]

    return {
        "city": c,
        "temp": temps[seed % len(temps)],
        "condition": conditions[seed % len(conditions)],
        "humidity": humidities[seed % len(humidities)],
        "unit": "celsius",
    }


def database_query(sql: str | dict) -> dict:
    """Simulated database returning rows based on query."""
    q = sql if isinstance(sql, str) else str(sql.get("sql", sql))
    seed = _seed_from(q)
    n_rows = (seed % 4) + 2  # 2-5 rows

    # Generate template rows based on query content
    names = ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Hank"]
    departments = ["Engineering", "Marketing", "Sales", "HR", "Finance", "Operations"]
    rows = []
    for i in range(n_rows):
        idx = (seed + i) % len(names)
        rows.append({
            "id": seed + i,
            "name": names[idx],
            "department": departments[idx % len(departments)],
            "value": round((seed + i * 1000) % 50000 + 10000, 2),
        })
    return {"columns": ["id", "name", "department", "value"], "rows": rows, "row_count": n_rows}


def web_scraper(url: str | dict) -> dict:
    """Simulated web scraper extracting content from a URL."""
    u = url if isinstance(url, str) else str(url.get("url", url))
    seed = _seed_from(u)

    titles = [
        "Product Catalog — Latest Offerings",
        "Company Overview and Mission Statement",
        "Technical Documentation Hub",
        "News and Press Releases",
        "Research Publications Archive",
    ]
    paragraphs = [
        "This page contains detailed information about the latest products and services.",
        "Our mission is to deliver innovative solutions that drive meaningful impact.",
        "Comprehensive technical guides and API references for developers.",
        "Stay updated with the latest news, announcements, and press coverage.",
        "Explore our collection of peer-reviewed research and white papers.",
    ]
    prices = [9.99, 19.99, 29.99, 49.99, 99.99, 149.99, 199.99]

    items = []
    for i in range((seed % 3) + 2):
        items.append({"name": f"Item {i+1}", "price": prices[(seed + i) % len(prices)]})

    return {
        "url": u,
        "title": titles[seed % len(titles)],
        "content": paragraphs[seed % len(paragraphs)],
        "items": items,
    }


def email_sender(to: str | dict, body: str | None = None) -> dict:
    """Simulated email sender."""
    if isinstance(to, dict):
        recipient = str(to.get("to", ""))
        body = str(to.get("body", ""))
    else:
        recipient = to
        body = body or ""

    if not recipient or "@" not in recipient:
        return {"status": "failed", "error": "Invalid email address"}
    return {"status": "sent", "to": recipient, "message_id": f"msg-{_seed_from(recipient + body)}"}


# ── Tool registry + dispatcher ────────────────────────────────────────

TOOL_REGISTRY: dict[str, callable] = {
    "search": search,
    "calculator": calculator,
    "weather_api": weather_api,
    "database_query": database_query,
    "web_scraper": web_scraper,
    "email_sender": email_sender,
}

TOOL_SCHEMAS: dict[str, dict] = {
    "search": {
        "name": "search",
        "description": "Search the web for information",
        "parameters": {"query": "string — the search query"},
        "returns": "object with 'results' array of {title, snippet, url}",
    },
    "calculator": {
        "name": "calculator",
        "description": "Evaluate a mathematical expression",
        "parameters": {"expression": "string — math expression (e.g. '21 * 9/5 + 32')"},
        "returns": "object with 'expression' and 'result' (number)",
    },
    "weather_api": {
        "name": "weather_api",
        "description": "Get current weather for a city",
        "parameters": {"city": "string — city name"},
        "returns": "object with 'city', 'temp' (celsius), 'condition', 'humidity'",
    },
    "database_query": {
        "name": "database_query",
        "description": "Execute a SQL query against the database",
        "parameters": {"sql": "string — SQL query"},
        "returns": "object with 'columns', 'rows' array, 'row_count'",
    },
    "web_scraper": {
        "name": "web_scraper",
        "description": "Scrape content from a web page",
        "parameters": {"url": "string — the URL to scrape"},
        "returns": "object with 'url', 'title', 'content', 'items' array",
    },
    "email_sender": {
        "name": "email_sender",
        "description": "Send an email to a recipient",
        "parameters": {"to": "string — recipient email", "body": "string — email body"},
        "returns": "object with 'status' ('sent' or 'failed') and 'message_id'",
    },
}


def dispatch(tool_name: str, tool_input: str | dict) -> dict:
    """Look up a tool by name and call it with the provided input."""
    if tool_name not in TOOL_REGISTRY:
        return {"error": "unknown_tool", "detail": f"Tool '{tool_name}' not found"}

    fn = TOOL_REGISTRY[tool_name]
    try:
        if isinstance(tool_input, dict):
            return fn(**tool_input)
        return fn(tool_input)
    except TypeError:
        # If the function doesn't accept the input format, try passing as first arg
        return fn(tool_input)
