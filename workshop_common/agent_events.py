"""Pure helpers that read the messages a Strands agent produces: tool uses and tool results.

The lab apps and the command-line entry points use them to list each tool call with its input
and a one-line outcome. They need no Streamlit, so they test without it.
"""

import json
from typing import Any


def tool_uses(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the ``toolUse`` blocks (``toolUseId``, ``name``, ``input``) of a message."""
    return [block["toolUse"] for block in message.get("content", []) if "toolUse" in block]


def tool_results(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the ``toolResult`` blocks (``toolUseId``, ``content``) of a message."""
    return [block["toolResult"] for block in message.get("content", []) if "toolResult" in block]


def parse_result(tool_result: dict[str, Any]) -> dict[str, Any]:
    """Return the dict a tool returned, parsed from the text of its ``toolResult`` block."""
    text = "".join(part.get("text", "") for part in tool_result.get("content", []))
    try:
        parsed = json.loads(text)
    except ValueError:
        return {"error": text}
    return parsed if isinstance(parsed, dict) else {"error": text}


def describe_result(payload: dict[str, Any]) -> str:
    """Return ``"error: ..."``, ``"summary"`` or ``"N results"`` for a tool result."""
    if "error" in payload:
        return f"error: {payload['error']}"
    if "summary" in payload:
        return "summary"
    return f"{len(payload.get('results', []))} results"
