"""The three specialists: Claude Haiku 5.5 agents that the orchestrator calls as tools.

``ask_catalog`` (Lab 1), ``ask_knowledge`` (Lab 2) and ``ask_analytics`` (Lab 4) each build a
fresh ``Agent`` for one question, let it call its own tools, and return a dict:

    {"answer": str, "tool_calls": [{"name", "input", "outcome"}], "sources": [str]}

When the specialist's tools could not run because a prerequisite is missing, the dict is the
tool's own ``{"error", "fix"}`` instead, so the fix is the one for the failure that happened.
When the analytics MCP server does not start, the cause is not known here, so that fix also
names the one cause Lab 4 fixes: the ``mcp_reader`` role does not exist yet. The orchestrator
relays it to the participant.
"""

import atexit
import threading
from typing import Any

from strands import Agent, tool
from strands.tools.mcp import MCPClient

from workshop_common.agent_events import (
    describe_result,
    describe_rows,
    parse_result,
    parse_rows,
    tool_results,
    tool_uses,
)
from workshop_common.bedrock import agent_model
from workshop_common.lake import sql_sources
from workshop_common.pins import CLAUDE_HAIKU
from workshop_common.tools.analytics import (
    SEED_FIX,
    McpServerNotStarted,
    connection_details,
    mcp_client,
    reporting_a_failed_start,
    server_start_problem,
)
from workshop_common.tools.analytics_prompt import CONNECTION_PROMPT, SYSTEM_PROMPT
from workshop_common.tools.kb import kb_problem, retrieve_from_knowledge_base
from workshop_common.tools.products import search_products
from workshop_common.tools.rag import search_documents

# The one cause of a failed MCP server start that Lab 4 fixes, which server_start_problem's list
# of causes does not name: the server signs in as mcp_reader, which Lab 4, task 1 creates.
ANALYTICS_PREREQUISITE = (
    "Another cause: the mcp_reader role that the server signs in as does not exist until Lab 4 "
    "(Query Your Data with MCP), task 1 creates it. " + SEED_FIX
)

CATALOG_PROMPT = """You answer questions about the products in an online store's catalog.

- Use search_products to find products. Answer only from the products it returns: name,
  category, price and description. Do not use outside knowledge about products.
- Search again with different words when the results do not fit. Make at most two reformulated
  searches; after that, answer from what you have.
- Name each product you mention with its id, for example "Bamboo Desk Organizer (id 42)".
- When nothing relevant is found, say so plainly. Do not guess."""

KNOWLEDGE_PROMPT = """You answer questions from documents by searching them with your tools.

- Answer only from the passages your tools return. Do not use outside knowledge.
- Cite the source of every claim. For search_documents results write [source, chunk N] using the
  result's `source` and `chunk_no`. For retrieve_from_knowledge_base results write [source_uri].
- Search again with different words when the results are weak. Make at most two reformulated
  searches; after that, answer from what you have.
- When nothing relevant is found, say so plainly. Do not guess."""

KNOWLEDGE_TWO_TOOLS_PROMPT = """

You have two retrievers. search_documents searches PDF chunks stored in Aurora PostgreSQL.
retrieve_from_knowledge_base searches an Amazon Bedrock Knowledge Base, which holds different
documents. Use the one whose results answer the question, or use both."""

MAX_SOURCES_PER_CALL = 5
KEEPALIVE = "capstone-analytics-keepalive"
_analytics_lock = threading.RLock()
_analytics_state: dict[str, Any] = {}

TOOL_PARSERS = {
    "run_query": (parse_rows, describe_rows),
    "get_table_schema": (parse_rows, describe_rows),
}


def tool_calls_from(messages: list[dict]) -> list[dict]:
    """Return every tool call in ``messages`` as ``name``, ``input``, ``result`` and ``outcome``.

    ``result`` is the parsed payload (a dict with ``error`` when the tool failed) and ``outcome``
    is its one-line description.
    """
    answers = {found["toolUseId"]: found for message in messages for found in tool_results(message)}
    calls = []
    for message in messages:
        for use in tool_uses(message):
            parse, describe = TOOL_PARSERS.get(use["name"], (parse_result, describe_result))
            found = answers.get(use["toolUseId"])
            payload = parse(found) if found else {"error": "the tool returned no result"}
            calls.append(
                {
                    "name": use["name"],
                    "input": use["input"],
                    "result": payload,
                    "outcome": describe(payload),
                }
            )
    return calls


def _hits(call: dict) -> list[dict]:
    """Return the best ``MAX_SOURCES_PER_CALL`` results of a search call, which come ranked."""
    return call["result"].get("results", [])[:MAX_SOURCES_PER_CALL]


def _product_sources(call: dict) -> list[str]:
    return [f"product {r['id']}: {r['product_name']}" for r in _hits(call)]


def _document_sources(call: dict) -> list[str]:
    return [f"{r['source']}, chunk {r['chunk_no']}" for r in _hits(call)]


def _knowledge_base_sources(call: dict) -> list[str]:
    return [r["source_uri"] for r in _hits(call) if r.get("source_uri")]


def _analytics_sources(call: dict) -> list[str]:
    if "error" in call["result"]:
        return []
    label = sql_sources(call["input"].get("sql", ""))
    return [f"analytics: {label}"] if label else []


SOURCES = {
    "search_products": _product_sources,
    "search_documents": _document_sources,
    "retrieve_from_knowledge_base": _knowledge_base_sources,
    "run_query": _analytics_sources,
}


def sources_from(calls: list[dict]) -> list[str]:
    """Return what the tool calls found, without repeats, in the order found.

    A search call contributes its best ``MAX_SOURCES_PER_CALL`` results; a search returns a
    full page even when only the first few answer the question.

    A product is ``product <id>: <name>``, a passage is ``<file>, chunk <n>``, a Knowledge Base
    passage is its document URI, and analytics is ``analytics: live``, ``lake`` or ``live + lake``.
    """
    found: list[str] = []
    for call in calls:
        for label in SOURCES.get(call["name"], lambda _call: [])(call):
            if label not in found:
                found.append(label)
    return found


def with_prerequisite(problem: dict[str, str], prerequisite: str) -> dict[str, str]:
    """Return ``problem`` with ``prerequisite``, which names the lab, added to its fix."""
    fix = f"{problem.get('fix', '')} {prerequisite}".strip()
    return {"error": problem["error"], "fix": fix}


def prerequisite_problem(calls: list[dict]) -> dict[str, str] | None:
    """Return the first ``{"error", "fix"}`` a tool gave when no tool call got an answer, else None.

    A tool that returns ``fix`` is saying that something it needs is missing. When every call
    ended that way, the specialist has nothing to answer from, so its result is that problem.
    A SQL error from the MCP server has no ``fix``, so it stays in the answer for the model.
    """
    if not calls or any("fix" not in call["result"] for call in calls):
        return None
    return {"error": calls[0]["result"]["error"], "fix": calls[0]["result"]["fix"]}


def answer_with(agent: Agent, question: str) -> dict[str, Any]:
    """Ask ``agent`` the question, clean it up and return the specialist's result dict.

    Args:
        agent: The specialist's agent, built for this one question.
        question: What the orchestrator asks.

    Returns:
        ``{"answer", "tool_calls", "sources"}``, or the first tool's ``{"error", "fix"}`` when
        every tool call reported a missing prerequisite.
    """
    try:
        result = agent(question)
        calls = tool_calls_from(agent.messages)
    finally:
        agent.cleanup()
    problem = prerequisite_problem(calls)
    if problem:
        return problem
    return {
        "answer": str(result).strip(),
        "tool_calls": [{key: call[key] for key in ("name", "input", "outcome")} for call in calls],
        "sources": sources_from(calls),
    }


def run_specialist(question: str, *, tools: list, system_prompt: str) -> dict[str, Any]:
    """Answer ``question`` with a fresh Haiku agent that has ``tools`` (see ``answer_with``).

    Args:
        question: What the orchestrator asks.
        tools: The specialist's tools.
        system_prompt: The specialist's system prompt.

    Returns:
        ``answer_with``'s result dict.
    """
    agent = Agent(
        model=agent_model(CLAUDE_HAIKU),
        tools=tools,
        system_prompt=system_prompt,
        callback_handler=None,
    )
    return answer_with(agent, question)


@tool
def ask_catalog(question: str) -> dict:
    """Ask the catalog specialist about the store's products.

    Use this for what the store sells: finding a product from a description or a name, its
    category, price and description, and comparing products. It searches the product catalog by
    meaning and by exact words.

    Args:
        question: A complete question in plain words. The specialist does not see the
            conversation, so include every detail it needs.

    Returns:
        ``answer``, ``tool_calls`` (each with ``name``, ``input`` and ``outcome``) and
        ``sources`` (the products it found); or ``error`` and ``fix`` when the search cannot
        run, such as without the database settings or the products table.
    """
    return run_specialist(question, tools=[search_products], system_prompt=CATALOG_PROMPT)


@tool
def ask_knowledge(question: str) -> dict:
    """Ask the knowledge specialist about the documents: Amazon Aurora, Amazon Bedrock, PostgreSQL.

    Use this for how a service works, what a feature does and what the documentation says. It
    searches the PDF chunks in Aurora and, when a Knowledge Base is set up, the Knowledge Base.

    Args:
        question: A complete question in plain words. The specialist does not see the
            conversation, so include every detail it needs.

    Returns:
        ``answer``, ``tool_calls`` (each with ``name``, ``input`` and ``outcome``) and
        ``sources`` (the documents and passages it used); or ``error`` and ``fix`` when the
        search cannot run, such as without the database settings or the documents.
    """
    tools = [search_documents]
    prompt = KNOWLEDGE_PROMPT
    if kb_problem() is None:
        tools.append(retrieve_from_knowledge_base)
        prompt += KNOWLEDGE_TWO_TOOLS_PROMPT
    return run_specialist(question, tools=tools, system_prompt=prompt)


def stop_analytics() -> None:
    """Stop the shared MCP server, if one is running. Safe to call more than once."""
    with _analytics_lock:
        client = _analytics_state.pop("client", None)
        _analytics_state.pop("connection", None)
    if client is not None:
        client.stop(None, None, None)


atexit.register(stop_analytics)


def analytics_tools() -> tuple[MCPClient, dict[str, str]] | dict[str, str]:
    """Return the shared MCP client with the connection values, or ``{"error", "fix"}``.

    One MCP server serves every question: starting it takes seconds, so the client is kept
    between questions and stopped by ``stop_analytics``.
    """
    with _analytics_lock:
        if "client" in _analytics_state:
            return _analytics_state["client"], _analytics_state["connection"]
        client = mcp_client()
        if isinstance(client, dict):
            return client
        connection = connection_details()
        if "error" in connection:
            return connection
        _analytics_state.update(client=client, connection=connection)
        return client, connection


def analytics_agent() -> Agent | dict[str, str]:
    """Build an analytics agent on the shared MCP client, or return ``{"error", "fix"}``.

    A missing or wrong setting returns its own fix. A server that does not start can have one of
    several causes, so its fix also names ``ANALYTICS_PREREQUISITE``. The first successful build
    starts the server. A ``KEEPALIVE`` consumer keeps it running when an agent is cleaned up, so
    the next question reuses it. Questions that arrive together wait here, so the server starts
    once.

    Returns:
        The agent, or the ``{"error", "fix"}`` of the setting or the start that failed.
    """
    with _analytics_lock:
        prepared = analytics_tools()
        if isinstance(prepared, dict):
            return prepared
        client, connection = prepared
        prompt = SYSTEM_PROMPT + CONNECTION_PROMPT.format(**connection)
        try:
            with reporting_a_failed_start():
                agent = Agent(
                    model=agent_model(CLAUDE_HAIKU),
                    tools=[client],
                    system_prompt=prompt,
                    callback_handler=None,
                )
        except McpServerNotStarted:
            stop_analytics()
            return with_prerequisite(server_start_problem(), ANALYTICS_PREREQUISITE)
        client.add_consumer(KEEPALIVE)
        return agent


@tool
def ask_analytics(question: str) -> dict:
    """Ask the analytics specialist about orders, customers, revenue and sales trends.

    Use this for numbers: revenue, order counts, top products or categories, customer segments
    and comparisons over time, including the 2025 order history in the data lake. It writes
    read-only SQL against the analytics views and shows it.

    Args:
        question: A complete question in plain words. The specialist does not see the
            conversation, so include every detail it needs, such as the period.

    Returns:
        ``answer``, ``tool_calls`` (each with ``name``, ``input`` and ``outcome``) and
        ``sources`` (``analytics: live``, ``lake`` or ``live + lake``); or ``error`` and ``fix``
        when the MCP server cannot start.
    """
    agent = analytics_agent()
    if isinstance(agent, dict):
        return agent
    return answer_with(agent, question)
