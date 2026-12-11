"""Helpers that read what a Strands agent produces: its tool uses, tool results and text.

The lab apps and the command-line entry points use them to list each tool call with its input
and a one-line outcome, and the command lines to print the answer as it streams. They need no
Streamlit, so they test without it.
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
    """Return ``"error: ..."``, ``"summary"``, ``"1 result"`` or ``"N results"`` for a result."""
    if "error" in payload:
        return f"error: {payload['error']}"
    if "summary" in payload:
        return "summary"
    count = len(payload.get("results", []))
    return "1 result" if count == 1 else f"{count} results"


def parse_rows(tool_result: dict[str, Any]) -> dict[str, Any]:
    """Return ``{"rows": [...]}`` for a tool that returns a list of rows, else ``{"error": ...}``.

    An MCP tool that returns a list gives one JSON object per text block. A failed call, text
    that is not JSON and the server's single ``{"error": ...}`` row all become an error.
    """
    texts = [part.get("text", "") for part in tool_result.get("content", [])]
    if tool_result.get("status") == "error":
        return {"error": "".join(texts)}
    rows: list[Any] = []
    for text in texts:
        try:
            parsed = json.loads(text)
        except ValueError:
            return {"error": "".join(texts)}
        rows.extend(parsed if isinstance(parsed, list) else [parsed])
    if len(rows) == 1 and isinstance(rows[0], dict) and set(rows[0]) == {"error"}:
        return {"error": rows[0]["error"]}
    return {"rows": rows}


def describe_rows(payload: dict[str, Any]) -> str:
    """Return ``"error: ..."`` or ``"N rows"`` for a result parsed by ``parse_rows``."""
    if "error" in payload:
        return f"error: {payload['error']}"
    count = len(payload["rows"])
    return f"{count} row" if count == 1 else f"{count} rows"


class AnswerPrinter:
    """A Strands callback handler that prints the answer text to standard output as it streams.

    Each model message's text ends its own line, so the words written before a tool call and
    the answer after it do not run together.
    """

    def __init__(self) -> None:
        self.line_open = False

    def __call__(self, **event: Any) -> None:
        """Print a text chunk at once, or end the line when a message is complete."""
        if "data" in event:
            print(event["data"], end="", flush=True)
            self.line_open = True
        elif "message" in event:
            self.end_line()

    def end_line(self) -> None:
        """End the line the answer is on, if any text is waiting for its end."""
        if self.line_open:
            print(flush=True)
            self.line_open = False


def print_answer(agent, question: str) -> Any:
    """Ask ``agent`` the question, printing its answer token by token, and return its result.

    The line is ended even when the call fails, so an error reported on standard error starts
    on a line of its own.
    """
    printer = AnswerPrinter()
    agent.callback_handler = printer
    try:
        return agent(question)
    finally:
        printer.end_line()
