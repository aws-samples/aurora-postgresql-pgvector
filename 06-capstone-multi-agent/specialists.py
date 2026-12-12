"""The three specialists: Claude Haiku 5.5 agents that the orchestrator calls as tools.

``ask_catalog`` (Lab 1), ``ask_knowledge`` (Lab 2) and ``ask_analytics`` (Lab 4) each build a
fresh ``Agent`` for one question, let it call its own tools, and return a dict:

    {"answer": str, "tool_calls": [{"name", "input", "outcome"}], "cited": [str],
     "candidates": [str]}

``candidates`` are what the tools found: the top ``MAX_CANDIDATES_PER_SEARCH`` results of each
search, and each SQL statement that returned rows. ``cited`` are the results the specialist's answer
names (a product ID, a file and chunk, a document URI, or the exact SQL it shows in a fenced block),
from any rank. A citation says where to look; it does not prove the claim. Tool inputs leave out the
connection values the MCP server needs, and the database host, endpoint, cluster ARN and secret ARN
show as their names wherever they appear (``workshop_common.redaction``, shared with Lab 4).

When the specialist's tools could not run because a prerequisite is missing, the dict is the
tool's own ``{"error", "fix"}`` instead, so the fix is the one for the failure that happened.
When the analytics MCP server does not start, the cause is not known here, so that fix also
names the one cause Lab 4 fixes: the ``mcp_reader`` role does not exist yet. The orchestrator
relays it to the participant.
"""

import atexit
import re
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
from workshop_common.redaction import (
    hide,
    redacted,
    without_connection_arguments,
    without_login_details,
)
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

MAX_CANDIDATES_PER_SEARCH = 5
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


def _results(call: dict) -> list[dict]:
    """Return the ranked results of a search that worked, leaving out any that are not objects."""
    results = call["result"].get("results")
    if "error" in call["result"] or not isinstance(results, list):
        return []
    return [hit for hit in results if isinstance(hit, dict)]


# A cited name starts and ends at a word boundary: not inside "MyAurora.pdf" or "x.pdf2".
LEFT_EDGE = r"(?<![\w.$-])"
RIGHT_EDGE = r"(?![\w-]|\.\d)"
# A fenced block, ```sql or bare; the end of a statement inside one; a blank line; and a SQL
# comment, ``--`` to the end of the line or ``/* */``, found after any quoted string or name
# before it, so that dashes inside quotes are not a comment.
FENCED = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
STATEMENT_END = re.compile(r";[ \t]*(?:\n|$)")
BLANK_LINE = re.compile(r"\n[ \t]*\n")
QUOTED_OR_COMMENT = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")|--[^\n]*|/\*.*?\*/""", re.DOTALL)


def _names_token(text: str, token: str) -> bool:
    """Return True when ``text`` has ``token`` as a whole word, not inside a number or a name."""
    return re.search(rf"{LEFT_EDGE}{re.escape(token)}{RIGHT_EDGE}", text) is not None


def _product_label(hit: dict) -> str | None:
    if hit.get("id") in (None, ""):
        return None
    name = hit.get("product_name")
    return f"product {hit['id']}: {name}" if name else f"product {hit['id']}"


def _product_cited(hit: dict, answer: str) -> bool:
    return _names_token(answer, str(hit["id"]))


def _passage_label(hit: dict) -> str | None:
    if not hit.get("source"):
        return None
    chunk = hit.get("chunk_no")
    return f"{hit['source']}, chunk {chunk}" if chunk is not None else str(hit["source"])


def _passage_cited(hit: dict, answer: str) -> bool:
    pattern = LEFT_EDGE + re.escape(str(hit["source"]))
    if hit.get("chunk_no") is not None:
        pattern += rf"\W{{1,3}}chunk\s*{re.escape(str(hit['chunk_no']))}(?!\d)"
    else:
        pattern += RIGHT_EDGE
    return re.search(pattern, answer, re.IGNORECASE) is not None


def _document_label(hit: dict) -> str | None:
    return str(hit["source_uri"]) if hit.get("source_uri") else None


def _document_cited(hit: dict, answer: str) -> bool:
    return _names_token(answer, str(hit["source_uri"]))


SEARCHES = {
    "search_products": (_product_label, _product_cited),
    "search_documents": (_passage_label, _passage_cited),
    "retrieve_from_knowledge_base": (_document_label, _document_cited),
}


def _search_evidence(call: dict, answer: str) -> tuple[list[str], list[str]]:
    """Return a search's candidates (its top results) and what the answer cites, from any rank."""
    label, cites = SEARCHES[call["name"]]
    labelled = [(hit, label(hit)) for hit in _results(call)]
    top = [text for _, text in labelled[:MAX_CANDIDATES_PER_SEARCH] if text]
    cited = [text for hit, text in labelled if text and cites(hit, answer)]
    return top, cited


def _without_comments(sql: str) -> str:
    """Return ``sql`` with each comment replaced by a space; quoted strings and names stay.

    The executed SQL and the SQL an answer shows both go through this before they are compared,
    so a comment on either side, or a different one on each, changes nothing. A comment that
    fills a line leaves a blank line.
    """
    return QUOTED_OR_COMMENT.sub(lambda found: found[1] or " ", sql)


def _one_line(text: str) -> str:
    """Return a statement without comments, on one line, in lower case and without a final ``;``."""
    return " ".join(_without_comments(text).split()).casefold().rstrip(";").strip()


def _shown_statements(answer: str, ran: set[str]) -> set[str]:
    """Return each SQL statement the answer shows in a fenced block, in ``_one_line`` form.

    A block holds one statement, or several that each end with ``;`` at the end of a line, or
    several split by blank lines. Comments go first (``_without_comments``), so a line that
    holds only a comment counts as a blank line and a comment after a ``;`` still ends the
    statement. A blank line splits a statement only when every part is a statement that ran
    (``ran``), so a query with a blank line before its ``ORDER BY`` stays whole, and the same
    query without the ``ORDER BY`` is not cited.
    """
    shown = set()
    for block in FENCED.findall(answer):
        block = _without_comments(block)
        for statement in [block, *STATEMENT_END.split(block)]:
            shown.add(_one_line(statement))
            parts = {_one_line(part) for part in BLANK_LINE.split(statement)} - {""}
            if parts <= ran:
                shown.update(parts)
    shown.discard("")
    return shown


def _query_evidence(call: dict, number: int, shown: set[str]) -> tuple[list[str], list[str]]:
    """Return a SQL statement as a candidate when it returned rows, and as cited when shown.

    The label names the views the SQL text names (``sql_sources``): a hint about the data the
    statement read, not proof of which rows gave a figure. A statement counts as cited when the
    answer shows that exact statement in a fenced block, as the prompt asks, whatever the
    spacing, the case, the comments and a final ``;`` (``shown``, from ``_shown_statements``),
    since ``_one_line`` drops the comments of the executed SQL as well. A statement that is
    only the start of the one shown, such as the same query without its ``ORDER BY``, is not
    cited.
    """
    if "error" in call["result"] or not call["result"].get("rows"):
        return [], []
    sql = str(call["input"].get("sql", ""))
    views = sql_sources(sql)
    named = f"names {views} views" if views else "names no analytics view"
    label = f"query {number}: {call['outcome']}, {named}"
    return [label], [label] if _one_line(sql) in shown else []


def _add_new(found: list[str], labels: list[str]) -> None:
    for label in labels:
        if label not in found:
            found.append(label)


def evidence(calls: list[dict], answer: str) -> tuple[list[str], list[str]]:
    """Return the candidates the tool calls found and the ones ``answer`` cites, without repeats.

    A search contributes its best ``MAX_CANDIDATES_PER_SEARCH`` results as candidates; a search
    returns a full page even when only the first few answer the question, and a result the
    answer cites counts from any rank. A product is ``product <id>: <name>``, a passage is
    ``<file>, chunk <n>``, a Knowledge Base passage is its document URI, and a SQL statement is
    ``query <n>: <rows>, names <live | lake | live + lake> views``.

    Args:
        calls: The specialist's tool calls, from ``tool_calls_from``.
        answer: The specialist's answer.

    Returns:
        ``(candidates, cited)``, each in the order found.
    """
    candidates: list[str] = []
    cited: list[str] = []
    queries = 0
    sqls = [call["input"].get("sql", "") for call in calls if call["name"] == "run_query"]
    shown = _shown_statements(answer, {_one_line(str(sql)) for sql in sqls})
    for call in calls:
        if call["name"] == "run_query":
            queries += 1
            found = _query_evidence(call, queries, shown)
        elif call["name"] in SEARCHES:
            found = _search_evidence(call, answer)
        else:
            continue
        _add_new(candidates, found[0])
        _add_new(cited, found[1])
    return candidates, cited


def _shown_call(call: dict) -> dict[str, Any]:
    """Return a tool call for the trace: no connection arguments, and a cut search said so."""
    shown = without_connection_arguments(call["input"])
    outcome = call["outcome"]
    if call["name"] in SEARCHES and len(_results(call)) > MAX_CANDIDATES_PER_SEARCH:
        outcome += f", top {MAX_CANDIDATES_PER_SEARCH} kept as candidates"
    return {"name": call["name"], "input": shown, "outcome": outcome}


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
        ``{"answer", "tool_calls", "cited", "candidates"}``, ``redacted``; or the first tool's
        ``{"error", "fix"}`` when every tool call reported a missing prerequisite, with the
        login details hidden and the ARNs kept (``without_login_details``), since the
        participant may have to fix one.
    """
    try:
        result = agent(question)
        calls = tool_calls_from(agent.messages)
    finally:
        agent.cleanup()
    problem = prerequisite_problem(calls)
    if problem:
        return without_login_details(problem)
    answer = str(result).strip()
    candidates, cited = evidence(calls, answer)
    return redacted(
        {
            "answer": answer,
            "tool_calls": [_shown_call(call) for call in calls],
            "cited": cited,
            "candidates": candidates,
        }
    )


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
        ``answer``, ``tool_calls`` (each with ``name``, ``input`` and ``outcome``), ``cited``
        (the products its answer names by id) and ``candidates`` (the top five products of
        each search, which support nothing unless cited); or ``error`` and ``fix`` when the
        search cannot run, such as without the database settings or the products table.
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
        ``answer``, ``tool_calls`` (each with ``name``, ``input`` and ``outcome``), ``cited``
        (the passages its answer cites) and ``candidates`` (the top five passages of each
        search, which support nothing unless cited); or ``error`` and ``fix`` when the search
        cannot run, such as without the database settings or the documents.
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
        hide("db_endpoint", connection["db_endpoint"])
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
        ``answer``, ``tool_calls`` (each with ``name``, ``input`` and ``outcome``), ``cited``
        (the queries whose SQL its answer shows) and ``candidates`` (each query that returned
        rows, with the views its SQL names: a hint about the data, not proof); or ``error`` and
        ``fix`` when the MCP server cannot start, which show an ARN the participant may have to
        fix but no login details.
    """
    agent = analytics_agent()
    if isinstance(agent, dict):
        return without_login_details(agent)
    return answer_with(agent, question)
