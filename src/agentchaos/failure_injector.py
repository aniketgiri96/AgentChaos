"""Failure injector — probabilistically corrupts tool responses with realistic errors."""

from __future__ import annotations

import json
import random
from typing import Any

from agentchaos.models import ErrorEvent


# ── Individual failure generators ─────────────────────────────────────

def _timeout(rng: random.Random) -> dict:
    seconds = rng.choice([10, 15, 30, 60])
    return {"error": "timeout", "message": f"Request timed out after {seconds}s"}


def _invalid_json(normal_response: dict, rng: random.Random) -> str:
    """Return a malformed JSON string (truncated or broken)."""
    raw = json.dumps(normal_response)
    cut = rng.randint(len(raw) // 4, len(raw) // 2)
    return raw[:cut]


def _rate_limit(rng: random.Random) -> dict:
    return {
        "error": "rate_limit",
        "message": "Too many requests",
        "retry_after": rng.randint(10, 60),
    }


def _wrong_parameter(tool_name: str, rng: random.Random) -> dict:
    details = {
        "search": "invalid_parameter: 'query' must be a non-empty string",
        "calculator": "invalid_parameter: expression contains unsupported characters",
        "weather_api": "invalid_parameter: unknown city identifier",
        "database_query": "invalid_parameter: syntax error in SQL near 'FROM'",
        "web_scraper": "invalid_parameter: URL scheme not supported",
        "email_sender": "invalid_parameter: malformed email address",
    }
    return {
        "error": "invalid_parameter",
        "detail": details.get(tool_name, "invalid_parameter: unexpected input format"),
    }


def _partial_result(normal_response: dict, rng: random.Random) -> dict:
    """Truncate lists or remove fields from the real response."""
    result = dict(normal_response)
    for key, val in list(result.items()):
        if isinstance(val, list) and len(val) > 1:
            result[key] = val[:1]
            result["truncated"] = True
            return result
    # If no list found, just remove a non-essential field
    removable = [k for k in result if k not in ("error",)]
    if removable:
        removed = rng.choice(removable)
        del result[removed]
        result["truncated"] = True
    return result


def _wrong_schema(normal_response: dict, rng: random.Random) -> dict:
    """Rename keys in the real response to simulate a schema change."""
    renames = {
        "temp": "temperature",
        "condition": "weather_condition",
        "results": "data",
        "rows": "records",
        "content": "body_text",
        "title": "page_title",
        "status": "result_status",
        "city": "location",
        "humidity": "relative_humidity",
        "url": "source_url",
    }
    result = {}
    changed = False
    for key, val in normal_response.items():
        if key in renames and rng.random() < 0.7:
            result[renames[key]] = val
            changed = True
        else:
            result[key] = val
    if not changed:
        # Force at least one rename
        for key in normal_response:
            if key in renames:
                result[renames[key]] = result.pop(key, normal_response[key])
                break
    return result


# ── Failure type registry ─────────────────────────────────────────────

FAILURE_TYPES = ["timeout", "invalid_json", "rate_limit", "wrong_parameter", "partial_result", "wrong_schema"]


# ── Main injection function ───────────────────────────────────────────

def inject(
    tool_name: str,
    tool_input: Any,
    normal_response: dict,
    rng: random.Random,
    failure_rate: float = 0.2,
) -> tuple[dict | str, ErrorEvent | None]:
    """Possibly inject a failure into a tool response.

    Returns:
        (response, error_event) — error_event is None if no failure was injected.
        response may be a dict or a raw string (for invalid_json failures).
    """
    if rng.random() >= failure_rate:
        return normal_response, None

    failure_type = rng.choice(FAILURE_TYPES)

    if failure_type == "timeout":
        response = _timeout(rng)
    elif failure_type == "invalid_json":
        response = _invalid_json(normal_response, rng)
    elif failure_type == "rate_limit":
        response = _rate_limit(rng)
    elif failure_type == "wrong_parameter":
        response = _wrong_parameter(tool_name, rng)
    elif failure_type == "partial_result":
        response = _partial_result(normal_response, rng)
    elif failure_type == "wrong_schema":
        response = _wrong_schema(normal_response, rng)
    else:
        return normal_response, None

    error_event = ErrorEvent(type=failure_type, step=0, detail=str(response)[:200])
    return response, error_event
