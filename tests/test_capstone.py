"""Tests for lab 6: the orchestrator, its three specialists, its memory and its app.

Bedrock is replaced by scripted models, the products and documents by stub tools, and the MCP
server by a stub tool provider, so the tests run offline.
"""

import asyncio
import importlib
import json
import os
import sys
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import MagicMock

import boto3
import psycopg
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber
from conftest import DB_HOST, LIBPQ_FAILURE, LIBPQ_FAILURE_SHOWN, ScriptedModel
from strands import tool
from strands.tools.tool_provider import ToolProvider
from strands.types.exceptions import SessionException, ToolProviderException
from streamlit.runtime.scriptrunner import StopException
from valkey.exceptions import TimeoutError as ValkeyTimeoutError

from workshop_common import redaction, streamlit_chat
from workshop_common.agent_events import tool_results, tool_uses
from workshop_common.db import CONNECT_FIX, NO_SETTINGS_ERROR, SETTINGS_FIX
from workshop_common.pins import CLAUDE_HAIKU, CLAUDE_SONNET
from workshop_common.tools import kb, products, rag
from workshop_common.tools.analytics import SETUP_FIX, server_start_problem
from workshop_common.tools.products import PRODUCTS_FIX
from workshop_common.tools.rag import DOCUMENTS_FIX, NO_DOCUMENTS, NO_DOCUMENTS_TABLE

LAB = "06-capstone-multi-agent"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
MODULES = ("orchestrator", "specialists", "app")
UNREADABLE_PORT = "1"
SECRET_ARN = "arn:aws:secretsmanager:us-east-2:123456789012:secret:mcp-reader-AbC123"


class Providers(ToolProvider):
    """A stand-in for the MCP client, with its consumer counting.

    Like Strands' ``MCPClient``, it starts when the first agent loads its tools and stops when
    the last consumer is removed, and the next agent then starts it again.
    """

    def __init__(self, fail=False):
        self.fail, self.starts, self.stops, self.consumers = fail, 0, 0, set()
        self.tools = None

    async def load_tools(self, **kwargs):
        if self.fail:
            raise ToolProviderException("Failed to start MCP client: boom")
        if self.tools is None:
            self.starts += 1
            self.tools = [run_query, get_table_schema]
        return self.tools

    def add_consumer(self, consumer_id, **kwargs):
        self.consumers.add(consumer_id)

    def remove_consumer(self, consumer_id, **kwargs):
        self.consumers.discard(consumer_id)
        if not self.consumers and self.tools is not None:
            self.stop(None, None, None)

    def stop(self, exc_type, exc_val, exc_tb):
        self.stops += 1
        self.tools = None


@tool
def run_query(
    sql: str,
    connection_method: str = "",
    cluster_identifier: str = "",
    db_endpoint: str = "",
    database: str = "",
) -> list:
    """Run SQL (a stand-in for the MCP tool of the same name, which takes the connection too)."""
    return [{"revenue": 7}]


@tool
def get_table_schema(table_name: str) -> list:
    """Describe a table (a stand-in for the MCP tool of the same name)."""
    return [{"column": "id"}]


@tool
def search_products(query: str) -> dict:
    """Find products (a stand-in for lab 1's tool of the same name)."""
    return {"count": 1, "results": [{"id": 42, "product_name": "Sphero SPRK+"}]}


@tool
def search_documents(query: str) -> dict:
    """Find passages (a stand-in for lab 2's tool of the same name)."""
    return {"results": [{"source": "Aurora.pdf", "chunk_no": 3, "content": "text"}]}


@pytest.fixture
def lab(monkeypatch):
    """Import lab 6 the way ``streamlit run`` does, from its own directory, with a clean slate."""
    for name in ("PGHOST", "KB_ID", "DB_CLUSTER_ARN", "MCP_READER_SECRET_ARN", "VALKEY_HOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("VALKEY_PORT", raising=False)
    monkeypatch.syspath_prepend(str(LAB_DIR))
    for name in MODULES:
        sys.modules.pop(name, None)
    try:
        modules = SimpleNamespace(
            orchestrator=importlib.import_module("orchestrator"),
            specialists=importlib.import_module("specialists"),
            app=importlib.import_module("app"),
        )
        fake = MagicMock()
        fake.session_state = {}
        monkeypatch.setattr(modules.app, "st", fake)
        yield modules
    finally:
        modules.specialists.stop_analytics()
        for name in MODULES:
            sys.modules.pop(name, None)


def use_models(lab, monkeypatch, *, orchestrator=None, specialist=None):
    """Make the orchestrator and the specialists use scripted models; return the ids asked for."""
    asked = []

    def pick(model, model_id):
        asked.append(model_id)
        return model

    monkeypatch.setattr(
        lab.orchestrator, "agent_model", lambda model_id=CLAUDE_SONNET: pick(orchestrator, model_id)
    )
    monkeypatch.setattr(
        lab.specialists, "agent_model", lambda model_id=CLAUDE_SONNET: pick(specialist, model_id)
    )
    return asked


def use_analytics(lab, monkeypatch, provider):
    monkeypatch.setattr(lab.specialists, "mcp_client", lambda: provider)
    monkeypatch.setattr(lab.specialists, "connection_details", lambda: CONNECTION)


CONNECTION = {
    "connection_method": "rdsapi",
    "cluster_identifier": "apgpg-cluster",
    "db_endpoint": "apgpg-cluster.cluster-x.us-east-2.rds.amazonaws.com",
    "database": "postgres",
}


# --- the orchestrator -------------------------------------------------------------------------


def test_the_orchestrator_has_exactly_the_three_specialists_as_tools(lab):
    agent = lab.orchestrator.build_orchestrator("s1")

    assert agent.tool_names == ["ask_catalog", "ask_knowledge", "ask_analytics"]
    assert agent.conversation_manager.window_size == 20


def test_the_orchestrator_uses_sonnet_and_the_specialists_use_haiku(lab, monkeypatch):
    ask = ("tool", "ask_catalog", {"question": "robot kits?"})
    orchestrator = ScriptedModel(ask, ("text", "ok"))
    specialist = ScriptedModel(("text", "none"))
    asked = use_models(lab, monkeypatch, orchestrator=orchestrator, specialist=specialist)

    lab.orchestrator.build_orchestrator("s1")("robot kits?")

    assert asked == [CLAUDE_SONNET, CLAUDE_HAIKU]


def test_the_prompt_tells_the_orchestrator_to_cite_and_to_relay_errors(lab):
    prompt = lab.orchestrator.build_orchestrator("s1").system_prompt

    for name in ("ask_catalog", "ask_knowledge", "ask_analytics"):
        assert name in prompt
    assert "`error` and `fix`" in prompt
    assert "Cite the sources of every claim from each specialist's `cited` list" in prompt
    assert "a candidate that is not cited does not support a claim" in prompt
    assert "The views a query names in its SQL are a hint about the data it read, not proof" in (
        " ".join(prompt.split())
    )
    assert "`sources`" not in prompt


def test_a_question_calls_the_specialists_it_needs_and_the_trace_lists_them(lab, monkeypatch):
    question = {"question": "Which robot kits suit a beginner?"}
    orchestrator = ScriptedModel(("tool", "ask_catalog", question), ("text", "The Sphero SPRK+."))
    specialist = ScriptedModel(("tool", "search_products", {"query": "coding"}), ("text", "id 42"))
    use_models(lab, monkeypatch, orchestrator=orchestrator, specialist=specialist)
    monkeypatch.setattr(lab.specialists, "search_products", search_products)
    agent = lab.orchestrator.build_orchestrator("s1")

    agent("Which robot kits suit a beginner?")

    [call] = lab.orchestrator.specialist_calls(agent.messages)
    assert call["name"] == "ask_catalog" and call["input"] == question
    assert call["result"]["answer"] == "id 42"
    assert call["result"]["tool_calls"] == [
        {"name": "search_products", "input": {"query": "coding"}, "outcome": "1 result"}
    ]
    assert call["result"]["cited"] == ["product 42: Sphero SPRK+"]
    assert call["result"]["candidates"] == ["product 42: Sphero SPRK+"]
    assert call["outcome"] == "1 tool call, 1 cited, 1 candidate"


def test_a_specialist_error_reaches_the_orchestrator_model_whole(lab, monkeypatch):
    orchestrator = ScriptedModel(
        ("tool", "ask_catalog", {"question": "robot kits?"}), ("text", "Set up Lab 1.")
    )
    specialist = ScriptedModel(("tool", "search_products", {"query": "robot kits"}), ("text", "-"))
    use_models(lab, monkeypatch, orchestrator=orchestrator, specialist=specialist)

    agent = lab.orchestrator.build_orchestrator("s1")
    agent("robot kits?")

    second_request = orchestrator.requests[1].messages
    assert "PGHOST is not set" in second_request and "pg-env.sh" in second_request
    [call] = lab.orchestrator.specialist_calls(agent.messages)
    assert call["outcome"].startswith("error: PGHOST is not set")


# --- the specialists --------------------------------------------------------------------------


def run_tool(tool_function, question="a question"):
    return tool_function(question)


START_NOTE = (
    "Another cause: the mcp_reader role that the server signs in as does not exist until Lab 4 "
    "(Query Your Data with MCP), task 1 creates it. Finish Lab 4, task 1: run "
    "`uv run python 04-mcp-data-agent/seed_orders.py`, then "
    "`uv run python 04-mcp-data-agent/setup_reader.py`."
)
SCRATCH_DATABASE = "capstone_specialists_test"
ZERO_EMBEDDING = [0.0] * 1024
NO_SETTINGS = {"error": NO_SETTINGS_ERROR, "fix": SETTINGS_FIX}


@pytest.fixture
def database(conn, monkeypatch):
    """Create an empty scratch database with pgvector, point PGDATABASE at it, return PGHOST.

    Request it before ``lab``, which unsets PGHOST, and set PGHOST again in the test.
    """
    conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH_DATABASE} WITH (FORCE)")
    conn.execute(f"CREATE DATABASE {SCRATCH_DATABASE}")
    monkeypatch.setenv("PGDATABASE", SCRATCH_DATABASE)
    ssl = {"sslmode": os.environ["PGSSLMODE"]} if "PGSSLMODE" in os.environ else {}
    with psycopg.connect(autocommit=True, **ssl) as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
    try:
        yield os.environ["PGHOST"]
    finally:
        conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH_DATABASE} WITH (FORCE)")


def ask_knowledge_with(lab, monkeypatch, tool_name="search_documents"):
    """Ask the knowledge specialist, whose scripted model calls ``tool_name`` once."""
    specialist = ScriptedModel(("tool", tool_name, {"query": "vacuum"}), ("text", "-"))
    use_models(lab, monkeypatch, specialist=specialist)
    monkeypatch.setattr(rag, "embed", lambda _query: ZERO_EMBEDDING)
    return lab.specialists.ask_knowledge("What is autovacuum?")


def test_without_the_database_settings_the_catalog_fix_is_the_settings_fix(lab, monkeypatch):
    specialist = ScriptedModel(("tool", "search_products", {"query": "robot kits"}), ("text", "-"))
    use_models(lab, monkeypatch, specialist=specialist)

    assert lab.specialists.ask_catalog("robot kits?") == NO_SETTINGS


def test_without_a_products_table_the_catalog_fix_is_the_lab_1_load(database, lab, monkeypatch):
    monkeypatch.setenv("PGHOST", database)
    specialist = ScriptedModel(("tool", "search_products", {"query": "robot kits"}), ("text", "-"))
    use_models(lab, monkeypatch, specialist=specialist)
    monkeypatch.setattr(products, "embed", lambda _query: ZERO_EMBEDDING)

    result = lab.specialists.ask_catalog("robot kits?")

    assert result["fix"] == PRODUCTS_FIX


def test_without_the_database_settings_the_knowledge_fix_is_the_settings_fix(lab, monkeypatch):
    """The walk's case: the documents were loaded, but this terminal had no PGHOST."""
    assert ask_knowledge_with(lab, monkeypatch) == NO_SETTINGS


def test_a_database_that_does_not_answer_gives_the_connection_fix(lab, monkeypatch):
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", UNREADABLE_PORT)

    result = ask_knowledge_with(lab, monkeypatch)

    assert result["error"].startswith("could not connect to the database: ")
    assert '"<PGHOST>"' in result["error"] and "127.0.0.1" not in result["error"]
    assert result["fix"] == CONNECT_FIX


@pytest.mark.parametrize(
    ("table", "error"),
    [
        ("", NO_DOCUMENTS_TABLE),
        ("CREATE SCHEMA rag; CREATE TABLE rag.documents (id int)", NO_DOCUMENTS),
    ],
    ids=["missing", "empty"],
)
def test_only_a_database_without_documents_gives_the_ingest_fix(
    database, lab, monkeypatch, table, error
):
    monkeypatch.setenv("PGHOST", database)
    if table:
        with psycopg.connect(autocommit=True) as db:
            db.execute(table)

    assert ask_knowledge_with(lab, monkeypatch) == {"error": error, "fix": DOCUMENTS_FIX}


def test_only_the_knowledge_base_source_gives_the_kb_id_fix(lab, monkeypatch):
    monkeypatch.setenv("KB_ID", "KBTEST1234")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    client = boto3.client("bedrock-agent-runtime", region_name="us-west-2")
    stubber = Stubber(client)
    stubber.add_client_error("retrieve", "ResourceNotFoundException", http_status_code=404)
    monkeypatch.setattr(kb, "agent_runtime_client", lambda: client)

    with stubber:
        result = ask_knowledge_with(lab, monkeypatch, "retrieve_from_knowledge_base")

    stubber.assert_no_pending_responses()
    assert result == {
        "error": "the Knowledge Base KBTEST1234 was not found in this Region",
        "fix": kb.lookup_fix(),
    }


def test_without_the_cluster_settings_the_analytics_fix_is_the_settings_fix(lab, monkeypatch):
    use_models(lab, monkeypatch)

    result = lab.specialists.ask_analytics("Revenue in 2026?")

    assert "DB_CLUSTER_ARN" in result["error"]
    assert result["fix"] == SETUP_FIX


def test_the_analytics_specialist_names_lab_4_when_the_server_does_not_start(lab, monkeypatch):
    provider = Providers(fail=True)
    use_analytics(lab, monkeypatch, provider)
    use_models(lab, monkeypatch)

    result = lab.specialists.ask_analytics("Revenue in 2026?")

    assert set(result) == {"error", "fix"}
    assert "did not start" in result["error"]
    assert result["fix"] == f"{server_start_problem()['fix']} {START_NOTE}"
    assert provider.stops == 1


@pytest.mark.parametrize("missing", [None, "None"])
def test_a_missing_knowledge_base_id_leaves_the_knowledge_base_tool_out(
    lab, monkeypatch, missing
):
    specialist = ScriptedModel(("text", "-"), ("text", "-"))
    use_models(lab, monkeypatch, specialist=specialist)
    if missing is not None:
        monkeypatch.setenv("KB_ID", missing)

    lab.specialists.ask_knowledge("What is Aurora?")
    monkeypatch.setenv("KB_ID", "KB12345678")
    lab.specialists.ask_knowledge("What is Aurora?")

    assert specialist.requests[0].tools == ["search_documents"]
    assert specialist.requests[1].tools == ["search_documents", "retrieve_from_knowledge_base"]


def test_a_specialist_returns_its_answer_tool_calls_and_sources(lab, monkeypatch):
    specialist = ScriptedModel(
        ("tool", "search_documents", {"query": "failover"}),
        ("text", "Aurora fails over [Aurora.pdf, chunk 3]"),
    )
    use_models(lab, monkeypatch, specialist=specialist)
    monkeypatch.setattr(lab.specialists, "search_documents", search_documents)

    result = lab.specialists.ask_knowledge("How does failover work?")

    assert result == {
        "answer": "Aurora fails over [Aurora.pdf, chunk 3]",
        "tool_calls": [
            {"name": "search_documents", "input": {"query": "failover"}, "outcome": "1 result"}
        ],
        "cited": ["Aurora.pdf, chunk 3"],
        "candidates": ["Aurora.pdf, chunk 3"],
    }


def found(name, result=None, outcome="", **arguments):
    """Return a finished tool call as ``tool_calls_from`` gives it."""
    return {"name": name, "input": arguments, "result": result or {}, "outcome": outcome}


def test_candidates_come_from_each_tool_without_repeats(lab):
    one = {"results": [{"id": 1, "product_name": "A"}]}
    calls = [
        found("search_products", one),
        found("search_products", one),
        found("retrieve_from_knowledge_base", {"results": [{"source_uri": "s3://b/x.pdf"}]}),
        found("run_query", {"rows": [{"n": 3}]}, "1 row", sql="SELECT 1 FROM analytics.orders"),
    ]

    candidates, cited = lab.specialists.evidence(calls, "Nothing named.")

    assert candidates == ["product 1: A", "s3://b/x.pdf", "query 1: 1 row, names live views"]
    assert cited == []


def test_a_failed_sql_statement_is_not_a_missing_prerequisite(lab):
    calls = [{"name": "run_query", "input": {}, "result": {"error": "syntax error"}, "outcome": ""}]

    assert lab.specialists.prerequisite_problem(calls) is None


def test_one_working_tool_call_keeps_the_answer_when_another_reports_a_problem(lab):
    failed = {"name": "a", "input": {}, "result": {"error": "e", "fix": "f"}, "outcome": ""}
    worked = {"name": "b", "input": {}, "result": {"results": []}, "outcome": ""}

    assert lab.specialists.prerequisite_problem([failed, worked]) is None
    assert lab.specialists.prerequisite_problem([failed]) == {"error": "e", "fix": "f"}


# --- the analytics specialist's MCP server ----------------------------------------------------


def test_the_analytics_server_starts_once_for_two_questions_and_stops_when_asked(lab, monkeypatch):
    provider = Providers()
    use_analytics(lab, monkeypatch, provider)
    specialist = ScriptedModel(
        ("tool", "run_query", {"sql": "SELECT 1 FROM analytics.orders"}),
        ("text", "7"),
        ("tool", "run_query", {"sql": "SELECT 1 FROM analytics.orders"}),
        ("text", "8"),
    )
    use_models(lab, monkeypatch, specialist=specialist)

    first = lab.specialists.ask_analytics("Revenue in 2026?")
    second = lab.specialists.ask_analytics("And in 2025?")

    assert first["answer"] == "7" and second["answer"] == "8"
    assert first["candidates"] == ["query 1: 1 row, names live views"]
    assert first["cited"] == []
    assert specialist.requests[0].tools == ["run_query", "get_table_schema"]
    assert provider.starts == 1 and provider.stops == 0
    lab.specialists.stop_analytics()
    lab.specialists.stop_analytics()
    assert provider.stops == 1


def test_a_failed_start_is_retried_with_a_new_client_on_the_next_question(lab, monkeypatch):
    clients = [Providers(fail=True), Providers()]
    monkeypatch.setattr(lab.specialists, "mcp_client", lambda: clients.pop(0))
    monkeypatch.setattr(lab.specialists, "connection_details", lambda: CONNECTION)
    use_models(lab, monkeypatch, specialist=ScriptedModel(("text", "7")))

    failed = lab.specialists.ask_analytics("Revenue?")
    answered = lab.specialists.ask_analytics("Revenue?")

    assert "error" in failed and answered["answer"] == "7"


# --- the memory -------------------------------------------------------------------------------


def test_without_a_valkey_host_the_conversation_stays_in_the_process(lab):
    memory = lab.orchestrator.open_memory("s1")

    assert memory.kind == lab.orchestrator.PROCESS_MEMORY and memory.session_manager is None
    assert memory.description == (
        "Memory: this process only, so no later run can continue the conversation. "
        "Valkey is not used. VALKEY_HOST is not set. Set it to the cache endpoint from Lab 5, "
        "task 1: in the terminal that started this command or app, stop it, run "
        "`export VALKEY_HOST=<endpoint>`, then start it again."
    )
    assert "restart" not in memory.description


def test_an_unreachable_valkey_falls_back_and_says_where_it_looked(lab, monkeypatch):
    monkeypatch.setenv("VALKEY_HOST", "127.0.0.1")
    monkeypatch.setenv("VALKEY_PORT", UNREADABLE_PORT)

    memory = lab.orchestrator.open_memory("s1")

    assert memory.kind == lab.orchestrator.PROCESS_MEMORY
    assert "Could not reach Valkey at 127.0.0.1:1" in memory.description


def test_a_wrong_valkey_port_falls_back_and_says_what_to_set(lab, monkeypatch):
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.setenv("VALKEY_PORT", "http")

    memory = lab.orchestrator.open_memory("s1")

    assert memory.kind == lab.orchestrator.PROCESS_MEMORY
    assert "VALKEY_PORT is 'http'" in memory.description


def test_a_valkey_that_stops_answering_falls_back(lab, flaky_cluster_client, monkeypatch):
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    flaky_cluster_client.down = True

    memory = lab.orchestrator.open_memory("s1", client=flaky_cluster_client)

    assert memory.kind == lab.orchestrator.PROCESS_MEMORY
    assert "Could not reach Valkey at cache.example:6379" in memory.description


def test_a_conversation_in_the_process_keeps_its_turns(lab, monkeypatch):
    model = ScriptedModel(("text", "one"), ("text", "two"))
    use_models(lab, monkeypatch, orchestrator=model)
    agent = lab.orchestrator.build_orchestrator("s1")

    agent("first")
    agent("second")

    assert len(agent.messages) == 4
    assert "first" in model.requests[1].messages


def test_a_reachable_valkey_keeps_the_conversation_for_the_next_agent(
    lab, monkeypatch, cluster_like_client
):
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    use_models(lab, monkeypatch, orchestrator=ScriptedModel(("text", "one")))
    memory = lab.orchestrator.open_memory("s1", client=cluster_like_client)
    lab.orchestrator.build_orchestrator("s1", memory=memory)("first")

    again = lab.orchestrator.open_memory("s1", client=cluster_like_client)
    restored = lab.orchestrator.build_orchestrator("s1", memory=again)

    assert memory.kind == again.kind == lab.orchestrator.VALKEY_MEMORY
    assert "Valkey at cache.example:6379" in memory.description
    assert [m["content"][0]["text"] for m in restored.messages] == ["first", "one"]


def test_the_valkey_memory_line_says_how_to_continue_the_conversation(
    lab, monkeypatch, cluster_like_client
):
    """The app makes a new session ID on each page load, so only the command line continues one."""
    monkeypatch.setenv("VALKEY_HOST", "cache.example")

    memory = lab.orchestrator.open_memory("s1", client=cluster_like_client)

    assert memory.description == (
        "Memory: Valkey at cache.example:6379, kept for 24 hours after the last message. "
        "Running orchestrator.py with this session's ID as --session continues the conversation."
    )


def test_a_saved_conversation_that_cannot_load_is_an_error_not_a_fallback(
    lab, monkeypatch, cluster_like_client
):
    use_models(lab, monkeypatch, orchestrator=ScriptedModel(("text", "one")))
    memory = lab.orchestrator.open_memory("s1", client=cluster_like_client)
    lab.orchestrator.build_orchestrator("s1", memory=memory)("first")
    cluster_like_client.delete("session:s1:agent:capstone-orchestrator:message:1")
    again = lab.orchestrator.open_memory("s1", client=cluster_like_client)

    assert again.kind == lab.orchestrator.VALKEY_MEMORY
    with pytest.raises(SessionException, match="Message 1"):
        lab.orchestrator.build_orchestrator("s1", memory=again)


# --- the turn's metrics -----------------------------------------------------------------------


def test_the_metrics_are_for_the_last_turn_not_the_conversation(lab, monkeypatch):
    model = ScriptedModel(
        ("tool", "ask_catalog", {"question": "q"}), ("text", "one"), ("text", "two")
    )
    use_models(lab, monkeypatch, orchestrator=model, specialist=ScriptedModel(("text", "-")))
    agent = lab.orchestrator.build_orchestrator("s1")

    result = agent("first")
    first = lab.orchestrator.turn_metrics(result.metrics)
    durations_after_first = list(result.metrics.cycle_durations)
    result = agent("second")
    second = lab.orchestrator.turn_metrics(result.metrics)

    assert result.metrics is agent.event_loop_metrics
    assert (first.cycles, first.input_tokens, first.total_tokens) == (2, 200, 240)
    assert (second.cycles, second.input_tokens, second.total_tokens) == (1, 100, 120)
    assert result.metrics.accumulated_usage["totalTokens"] == 360
    assert first.seconds == pytest.approx(sum(durations_after_first[-2:]))
    assert second.seconds == pytest.approx(result.metrics.cycle_durations[-1])
    assert second.seconds < sum(result.metrics.cycle_durations)
    assert second.describe().endswith(
        "1 orchestrator model call, orchestrator tokens: 100 input, 20 output"
    )


# --- the command line -------------------------------------------------------------------------


def test_the_command_line_prints_the_memory_streams_the_answer_then_the_trace(
    lab, monkeypatch, capsys
):
    orchestrator = ScriptedModel(
        ("tool", "ask_catalog", {"question": "robot kits?"}), ("text", "The Sphero SPRK+.")
    )
    specialist = ScriptedModel(("tool", "search_products", {"query": "coding"}), ("text", "id 42"))
    use_models(lab, monkeypatch, orchestrator=orchestrator, specialist=specialist)
    monkeypatch.setattr(lab.specialists, "search_products", search_products)
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--session", "demo", "robot kits?"])

    lab.orchestrator.main()

    printed = capsys.readouterr().out
    lines = printed.splitlines()
    assert lines[0] == "Checking Valkey…"
    assert lines[1].startswith("Memory: this process only")
    assert lines[2] == "session demo: 0 earlier messages restored"
    assert lines[3:5] == ["The Sphero SPRK+.", ""]
    assert "id 42" not in printed
    asked = 'specialist: ask_catalog({"question": "robot kits?"})'
    assert f"{asked} -> 1 tool call, 1 cited, 1 candidate" in lines
    assert '  tool: search_products({"query": "coding"}) -> 1 result' in lines
    assert "  cited: product 42: Sphero SPRK+" in lines
    assert not any(line.startswith("  retrieved, not cited:") for line in lines)
    assert lines[-1].startswith("turn: ")
    assert lines[-1].endswith("orchestrator tokens: 200 input, 40 output")


def test_valkey_failing_during_a_question_exits_with_3(
    lab, monkeypatch, flaky_cluster_client, capsys
):
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.setattr(lab.orchestrator, "valkey_client", lambda: flaky_cluster_client)

    def lose_valkey():
        flaky_cluster_client.down = True

    use_models(lab, monkeypatch, orchestrator=ScriptedModel(("text", "-"), on_request=lose_valkey))
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "a question"])

    with pytest.raises(SystemExit) as stopped:
        lab.orchestrator.main()

    assert stopped.value.code == 3
    assert "Could not reach Valkey at cache.example:6379" in capsys.readouterr().err


# --- the app ----------------------------------------------------------------------------------


class Box:
    """A Streamlit container that records what it shows."""

    def __init__(self):
        self.markdowns = []

    def markdown(self, text):
        self.markdowns.append(text)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def lose_valkey_in_a_turn(lab, monkeypatch, client) -> str:
    """Ask through the app while Valkey stops answering, and return the error the page shows."""
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.setattr(lab.orchestrator, "valkey_client", lambda: client)

    def lose_valkey():
        client.down = True

    use_models(lab, monkeypatch, orchestrator=ScriptedModel(("text", "-"), on_request=lose_valkey))
    transcript = []

    lab.app.ask(lab.app.current_agent(), "a question", transcript)

    assert transcript == []
    [shown] = [error.args[0] for error in lab.app.st.error.call_args_list]
    return shown


def test_valkey_lost_during_a_turn_in_the_app_is_one_line_on_the_page_and_in_the_log(
    lab, monkeypatch, flaky_cluster_client, caplog
):
    shown = lose_valkey_in_a_turn(lab, monkeypatch, flaky_cluster_client)

    assert shown.startswith("The answer failed: Could not reach Valkey at cache.example:6379")
    assert shown.endswith(" The turn was not saved. Ask the question again in a moment.")
    [logged] = [record for record in caplog.records if record.name == "app"]
    assert logged.levelname == "WARNING" and logged.exc_info is None
    assert shown == f"{logged.getMessage()} Ask the question again in a moment."


def test_a_new_conversation_forgets_the_turn_that_failed(lab, monkeypatch, flaky_cluster_client):
    lose_valkey_in_a_turn(lab, monkeypatch, flaky_cluster_client)
    assert streamlit_chat.FAILED_KEY in lab.app.st.session_state

    lab.app.new_conversation()

    assert streamlit_chat.FAILED_KEY not in lab.app.st.session_state


def test_the_app_says_which_memory_it_uses(lab):
    lab.app.st.button.return_value = False
    agent = lab.app.current_agent()
    lab.app.sidebar()

    assert agent is lab.app.st.session_state["agent"]
    written = [call.args[0] for call in lab.app.st.markdown.call_args_list]
    assert any(text.startswith("Memory: this process only") for text in written)


def test_the_live_label_names_the_specialists_that_run_at_once(lab, monkeypatch, live_labels):
    catalog = ("ask_catalog", {"question": "Which keyboard is quiet?"})
    orchestrator = ScriptedModel(
        ("tools", [catalog, ("ask_knowledge", {"question": "What is Aurora?"})]),
        ("tool", *catalog),
        ("text", "done"),
    )
    specialist = ScriptedModel(("text", "id 42"), ("text", "chunk 3"), ("text", "id 42"))
    use_models(lab, monkeypatch, orchestrator=orchestrator, specialist=specialist)
    agent = lab.orchestrator.build_orchestrator("s1")
    answer = MagicMock()
    writers = set()
    answer.working.side_effect = answer.stream.side_effect = lambda _: writers.add(get_ident())

    asyncio.run(lab.app.stream_answer(agent, "q", MagicMock(), answer))

    labels = live_labels(answer)
    asking_catalog = "Asking ask\\_catalog\\: Which keyboard is quiet?"
    assert labels[:2] == [asking_catalog, "Asking ask\\_catalog and ask\\_knowledge"]
    assert labels[2] in (asking_catalog, "Asking ask\\_knowledge\\: What is Aurora?")
    assert labels[3:] == ["Thinking", asking_catalog, "Thinking"]
    assert writers == {get_ident()}, "Streamlit drops writes from any thread but the script's"


def test_a_stop_while_specialists_run_reaches_the_script_and_keeps_both_results(lab, monkeypatch):
    orchestrator = ScriptedModel(
        (
            "tools",
            [
                ("ask_catalog", {"question": "Which keyboard is quiet?"}),
                ("ask_knowledge", {"question": "What is Aurora?"}),
            ],
        ),
        ("text", "done"),
    )
    specialist = ScriptedModel(("text", "id 42"), ("text", "chunk 3"))
    use_models(lab, monkeypatch, orchestrator=orchestrator, specialist=specialist)
    agent = lab.orchestrator.build_orchestrator("s1")
    answer = MagicMock()
    writes = []

    def label(text):
        writes.append(text)
        if len(writes) == 2:
            raise StopException

    answer.working.side_effect = label

    with pytest.raises(StopException):
        asyncio.run(lab.app.stream_answer(agent, "q", MagicMock(), answer))

    uses = [use["toolUseId"] for message in agent.messages for use in tool_uses(message)]
    results = [found["toolUseId"] for message in agent.messages for found in tool_results(message)]
    assert len(uses) == 2 and sorted(results) == sorted(uses)
    assert orchestrator.steps == [("text", "done")], "a stopped turn must not ask the model again"


def test_a_turn_in_the_app_ends_with_the_specialist_calls_and_the_cost(
    lab, monkeypatch, shown_captions, expander_labels
):
    orchestrator = ScriptedModel(("tool", "ask_catalog", {"question": "q"}), ("text", "done"))
    specialist = ScriptedModel(("tool", "search_products", {"query": "q"}), ("text", "id 42"))
    use_models(lab, monkeypatch, orchestrator=orchestrator, specialist=specialist)
    monkeypatch.setattr(lab.specialists, "search_products", search_products)
    agent = lab.orchestrator.build_orchestrator("s1")

    text, calls = asyncio.run(lab.app.stream_answer(agent, "q", Box(), MagicMock()))

    assert text == "done"
    assert [call["name"] for call in calls] == ["ask_catalog", "turn"]
    assert calls[0]["outcome"] == "1 tool call, 1 cited, 1 candidate"
    assert calls[1]["result"]["input_tokens"] == 200
    assert calls[1]["outcome"].endswith("orchestrator tokens: 200 input, 40 output")
    assert type(calls[0]["ms"]) is int and "ms" not in calls[1]
    [(label, expanded)] = expander_labels(lab.app.st)
    assert label.startswith(
        ":gray[1] `ask_catalog` :gray[q] :orange-badge[1 tool call, 1 cited, 1 candidate] "
    )
    assert expanded is True
    assert shown_captions(lab.app.st)[-1] == f"Orchestrator turn: {calls[1]['outcome']}"


def test_the_trace_shows_a_specialist_error_with_its_fix(lab):
    call = {
        "name": "ask_analytics",
        "input": {"question": "Revenue?"},
        "result": {"error": "DB_CLUSTER_ARN is not set.", "fix": "Finish Lab 4."},
        "outcome": "error: DB_CLUSTER_ARN is not set.",
    }

    lab.app.show_tool_calls([call])

    lab.app.st.expander.assert_called_once_with(
        ":gray[1] `ask_analytics` :gray[Revenue?] "
        ":red-badge[error\\: DB\\_CLUSTER\\_ARN is not set.]",
        expanded=False,
    )
    lab.app.st.error.assert_called_once_with("DB_CLUSTER_ARN is not set.\n\nFinish Lab 4.")


ZERO = ":yellow-badge[0 rows]"


def test_a_specialist_step_shows_its_tool_calls_then_cited_then_the_rest_then_its_answer(
    lab, expander_labels
):
    result = {
        "answer": "Revenue grew **12%**.",
        "tool_calls": [
            {
                "name": "get_table_schema",
                "input": {"table_name": "analytics.orders"},
                "outcome": "9 rows",
            },
            {
                "name": "run_query",
                "input": {"sql": "SELECT sum(revenue)\nFROM analytics.orders"},
                "outcome": "0 rows",
            },
        ],
        "cited": ["query 1: 3 rows, names live views"],
        "candidates": [
            "query 1: 3 rows, names live views",
            "query 2: 2 rows, names live + lake views",
        ],
    }
    calls = [
        {"name": "ask_analytics", "input": {"question": "Revenue?"}, "result": result, "ms": 2400},
        {"name": "turn", "input": {}, "result": {}, "outcome": "9.1 s including the specialists"},
    ]
    calls[0]["outcome"] = "2 tool calls, 1 cited, 2 candidates"

    lab.app.show_tool_calls(calls, first=1, live=True)

    assert expander_labels(lab.app.st) == [
        (
            ":gray[1] `ask_analytics` :gray[Revenue?] "
            ":orange-badge[2 tool calls, 1 cited, 2 candidates] :gray[2.4 s]",
            True,
        )
    ]
    drawn = [
        (c[0], c.args) for c in lab.app.st.mock_calls if c[0] in ("markdown", "caption", "json")
    ]
    assert drawn == [
        ("markdown", ("`get_table_schema` :gray[analytics.orders] :orange-badge[9 rows]",)),
        ("markdown", ("`run_query` :gray[SELECT sum(revenue) FROM analytics.orders] " + ZERO,)),
        ("markdown", (":gray[:small[Cited in the answer]]",)),
        ("markdown", ("- query 1\\: 3 rows, names live views",)),
        ("markdown", (":gray[:small[Retrieved, not cited]]",)),
        ("markdown", ("- query 2\\: 2 rows, names live + lake views",)),
        ("markdown", ("Revenue grew **12%**.",)),
        ("json", ({"input": calls[0]["input"], "result": result},)),
        ("markdown", (":gray[:small[Orchestrator turn: 9.1 s including the specialists]]",)),
    ]


def test_a_replayed_turn_is_collapsed_and_has_no_duration(lab, shown_captions, expander_labels):
    call = {
        "name": "ask_catalog",
        "input": {"question": "Desks?"},
        "result": {"answer": "Two desks.", "tool_calls": [], "cited": [], "candidates": []},
        "outcome": "0 tool calls, 0 cited, 0 candidates",
    }

    lab.app.show_tool_calls([call])

    assert expander_labels(lab.app.st) == [
        (
            ":gray[1] `ask_catalog` :gray[Desks?] "
            ":yellow-badge[0 tool calls, 0 cited, 0 candidates]",
            False,
        )
    ]
    assert shown_captions(lab.app.st) == []


def test_cached_tokens_are_counted_apart_from_input_tokens(lab):
    metrics = lab.orchestrator.TurnMetrics(2.0, 2, 6, 1500, 600, 606)

    assert metrics.describe() == (
        "2.0 s including the specialists, 2 orchestrator model calls, "
        "orchestrator tokens: 6 input, 1,500 cached, 600 output"
    )


def test_a_search_contributes_only_its_best_five_results_as_candidates(lab):
    results = [{"id": n, "product_name": f"P{n}"} for n in range(12)]
    search = found("search_products", {"results": results})

    candidates, cited = lab.specialists.evidence([search], "")

    assert candidates == [f"product {n}: P{n}" for n in range(5)]
    assert cited == []


def test_the_sidebar_names_the_lab_behind_each_specialist(lab):
    assert [label for _, label in lab.app.SPECIALISTS] == [
        "products (Lab 1)",
        "documents and the Knowledge Base (Lab 2)",
        "orders through the MCP server (Lab 4)",
    ]


def test_a_session_error_that_wraps_a_valkey_timeout_says_valkey_stopped_answering(lab):
    """A Valkey error behind a ``SessionException`` is reported as a Valkey problem.

    Strands 1.48.0 and ``ValkeySessionRepository`` do not wrap Valkey errors in
    ``SessionException`` today: the repository raises it only for missing data, and Strands'
    ``RepositorySessionManager`` passes repository errors through. Strands' S3 and file session
    managers do chain their errors (``raise SessionException(...) from error``), so this test
    guards the cause-chain walk in ``startup_error`` for when a release does the same here.
    """
    timeout = ValkeyTimeoutError("Timeout reading from socket")
    error = SessionException("could not read the session")
    error.__cause__ = timeout

    shown = lab.app.startup_error(error)

    assert shown.startswith("Could not reach Valkey at <unset>")
    assert "Timeout reading from socket" in shown
    assert "saved conversation" not in shown


def test_a_session_error_without_a_valkey_cause_says_the_conversation_cannot_load(lab):
    shown = lab.app.startup_error(SessionException("Message 1 is missing"))

    assert shown.startswith("The saved conversation cannot be loaded: Message 1 is missing")


def test_the_app_says_it_is_checking_valkey_before_it_connects(lab):
    lab.app.st.button.return_value = False

    lab.app.current_agent()

    lab.app.st.spinner.assert_called_once_with("Checking Valkey…")


def test_a_submitted_question_is_answered_with_the_input_disabled(lab, monkeypatch):
    asked = []
    monkeypatch.setattr(lab.app, "ask", lambda agent, question, transcript: asked.append(question))
    monkeypatch.setattr(lab.app, "current_agent", object)
    st = lab.app.st
    st.button.return_value = False
    st.session_state[streamlit_chat.PENDING_KEY] = "How many copies?"

    lab.app.main()

    assert asked == ["How many copies?"]
    st.chat_input.assert_called_with(
        streamlit_chat.WAIT, key=streamlit_chat.WAIT_KEY, disabled=True
    )
    st.rerun.assert_called_once_with()


def test_the_page_names_lab_6_once_above_the_title(lab, shown_captions):
    lab.app.st.chat_input.return_value = None
    lab.app.st.button.return_value = False
    lab.app.main()

    st = lab.app.st
    st.set_page_config.assert_called_once_with(
        page_title="Capstone: Multi-Agent Assistant", layout="centered"
    )
    st.markdown.assert_any_call(":primary[Lab 6]")
    st.title.assert_called_once_with("Capstone: Multi-Agent Assistant")
    captions = shown_captions(st)
    assert captions[0] == lab.app.CAPTION and len(lab.app.CAPTION) < 120
    for name, _ in lab.app.SPECIALISTS:
        st.markdown.assert_any_call(f"`{name}`")
    st.markdown.assert_any_call(f"Session ID: `{st.session_state['session_id']}`")
    assert st.button.call_args.args[0] == "New conversation"
    assert captions[-1] == f"Orchestrator: {CLAUDE_SONNET}. Specialists: {CLAUDE_HAIKU}."


def test_the_analytics_note_names_only_a_cause_of_a_failed_start_and_its_lab(lab):
    """Missing orders data does not stop the server from starting; a missing role does."""
    note = lab.specialists.ANALYTICS_PREREQUISITE

    assert note == START_NOTE
    assert "Lab 4 (Query Your Data with MCP)" in note
    assert "orders data" not in note


def model_access_refused():
    return ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "No access to the model."}},
        "ConverseStream",
    )


def test_a_refused_model_stops_the_command_line_with_the_bedrock_fix_and_code_1(
    lab, monkeypatch, bedrock_playing, capsys
):
    use_models(lab, monkeypatch, orchestrator=bedrock_playing(model_access_refused()))
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "a question"])

    with pytest.raises(SystemExit) as stopped:
        lab.orchestrator.main()

    assert stopped.value.code == 1
    assert capsys.readouterr().err == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET}: the AWS identity in use "
        "is not allowed to call it, or its credentials have expired (AccessDeniedException: No "
        f"access to the model). Fix: Allow the IAM role or user in use to invoke {CLAUDE_SONNET} "
        "in us-west-2, then try again. If it uses temporary credentials, they may have expired. "
        "On the workshop box, the instance role supplies the credentials: in the terminal that "
        "started this command or app, stop it, run `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY "
        "AWS_SESSION_TOKEN AWS_PROFILE`, then start it again. On your own computer, refresh your "
        "AWS credentials, then start it again the same way.\n"
    )


# --- what the trace claims: candidates, citations and the views SQL names ----------------------


def products_tool(*pages: dict):
    """Return a stand-in ``search_products`` that answers with ``pages`` in turn."""
    answers = list(pages)

    @tool(name="search_products")
    def search(query: str, max_results: int = 5) -> dict:
        """Find products (a stand-in for lab 1's tool of the same name)."""
        return answers.pop(0)

    return search


def twelve_products() -> dict:
    hits = [{"id": f"B{n:02d}", "product_name": f"Robot kit {n}"} for n in range(12)]
    return {"count": 12, "results": hits}


def test_cited_products_come_from_any_rank_and_candidates_are_the_top_five(lab, monkeypatch):
    answer = "Robot kit 1 (id B01) for beginners, or Robot kit 8 (id B08). Not B1, not B080."
    specialist = ScriptedModel(
        ("tool", "search_products", {"query": "robot kit", "max_results": 12}), ("text", answer)
    )
    use_models(lab, monkeypatch, specialist=specialist)
    monkeypatch.setattr(lab.specialists, "search_products", products_tool(twelve_products()))

    result = lab.specialists.ask_catalog("Which robot kits suit a beginner?")

    assert result["candidates"] == [f"product B{n:02d}: Robot kit {n}" for n in range(5)]
    assert result["cited"] == ["product B01: Robot kit 1", "product B08: Robot kit 8"]
    assert result["tool_calls"] == [
        {
            "name": "search_products",
            "input": {"query": "robot kit", "max_results": 12},
            "outcome": "12 results, top 5 kept as candidates",
        }
    ]


def test_a_product_id_is_cited_only_as_a_whole_token(lab):
    hits = {"results": [{"id": 4, "product_name": "Kit"}, {"id": 42, "product_name": "Box"}]}

    _, cited = lab.specialists.evidence(
        [found("search_products", hits)], "The Box costs $42.50 and 42.0% buy it. The Kit (id 4)."
    )

    assert cited == ["product 4: Kit"]


def test_a_passage_is_cited_only_by_its_file_and_its_chunk(lab):
    hits = {
        "results": [
            {"source": "Aurora.pdf", "chunk_no": 3},
            {"source": "Aurora.pdf", "chunk_no": 30},
            {"source": "Other.pdf", "chunk_no": 3},
        ]
    }

    candidates, cited = lab.specialists.evidence(
        [found("search_documents", hits)], "Six copies [Aurora.pdf, chunk 3]."
    )

    assert candidates == ["Aurora.pdf, chunk 3", "Aurora.pdf, chunk 30", "Other.pdf, chunk 3"]
    assert cited == ["Aurora.pdf, chunk 3"]


def test_a_passage_or_document_is_cited_only_by_its_whole_name(lab):
    calls = [
        found("search_documents", {"results": [{"source": "Aurora.pdf", "chunk_no": 3}]}),
        found("search_documents", {"results": [{"source": "A.pdf"}]}),
        found("retrieve_from_knowledge_base", {"results": [{"source_uri": "s3://b/x.pdf"}]}),
    ]

    _, wrong = lab.specialists.evidence(
        calls, "See [MyAurora.pdf, chunk 3], [my-Aurora.pdf, chunk 3], BA.pdf and s3://b/x.pdf2."
    )
    _, right = lab.specialists.evidence(
        calls, "See (Aurora.pdf, chunk 3), A.pdf and <s3://b/x.pdf>."
    )

    assert wrong == []
    assert right == ["Aurora.pdf, chunk 3", "A.pdf", "s3://b/x.pdf"]


def test_missing_or_incomplete_hits_give_what_they_can_and_never_break_the_trace(lab):
    calls = [
        found("search_products", {"results": None}),
        found("search_products", {"count": 0}),
        found("search_products", {"results": ["not a hit", {"product_name": "No id"}, {"id": 7}]}),
        found("search_documents", {"results": [{"source": "A.pdf"}, {"chunk_no": 2}]}),
        found("retrieve_from_knowledge_base", {"results": [{"source_uri": None}, {"score": 1}]}),
        found("search_documents", {"error": "the query is blank", "fix": "Pass a phrase."}),
        found("run_query", {"error": "the tool returned no result"}, sql="SELECT 1"),
    ]

    candidates, cited = lab.specialists.evidence(calls, "Use product 7 (id 7) and A.pdf.")

    assert candidates == ["product 7", "A.pdf"]
    assert cited == ["product 7", "A.pdf"]


def test_a_specialist_whose_search_returns_broken_hits_still_answers(lab, monkeypatch):
    broken = {"results": [{"product_name": "No id"}, {"id": None}, "text"]}
    specialist = ScriptedModel(("tool", "search_products", {"query": "kits"}), ("text", "None."))
    use_models(lab, monkeypatch, specialist=specialist)
    monkeypatch.setattr(lab.specialists, "search_products", products_tool(broken))

    result = lab.specialists.ask_catalog("kits?")

    assert result["answer"] == "None." and result["cited"] == result["candidates"] == []


MISLEADING = "SELECT count(*) FROM analytics.orders -- compare with analytics.order_lines_history"
LAKE_ONLY = (
    "SELECT 'analytics.orders' AS label, sum(line_revenue)\nFROM analytics.order_lines_history"
)


def test_queries_are_candidates_only_when_they_return_rows_and_name_views_only_in_code(lab):
    calls = [
        found("get_table_schema", {"rows": [{"column": "id"}]}, "1 row", table_name="analytics.x"),
        found("run_query", {"rows": [{"count": 3}]}, "1 row", sql=MISLEADING),
        found("run_query", {"error": "syntax error"}, "error: syntax error", sql="SELEC"),
        found("run_query", {"rows": []}, "0 rows", sql="SELECT 1 FROM analytics.customers"),
        found("run_query", {"rows": [{"label": "x"}] * 2}, "2 rows", sql=LAKE_ONLY),
        found("run_query", {"rows": [{"one": 1}]}, "1 row", sql="SELECT 1"),
    ]
    answer = (
        "2025 revenue came from the data lake.\n```sql\nselect 'analytics.orders' as label,\n"
        "  sum(line_revenue) from analytics.order_lines_history;\n```"
    )

    candidates, cited = lab.specialists.evidence(calls, answer)

    assert candidates == [
        "query 1: 1 row, names live views",
        "query 4: 2 rows, names lake views",
        "query 5: 1 row, names no analytics view",
    ]
    assert cited == ["query 4: 2 rows, names lake views"]


BY_CATEGORY = (
    "SELECT category, sum(revenue) AS revenue FROM analytics.orders GROUP BY category"
)
TOP_THREE = f"{BY_CATEGORY} ORDER BY revenue DESC LIMIT 3"


def refined(lab, answer):
    """Return the citations of two queries, the second the first with clauses appended."""
    calls = [
        found("run_query", {"rows": [{"n": 1}] * 12}, "12 rows", sql=BY_CATEGORY),
        found("run_query", {"rows": [{"n": 1}] * 3}, "3 rows", sql=TOP_THREE),
    ]
    return lab.specialists.evidence(calls, answer)[1]


def test_a_query_is_cited_only_when_the_answer_shows_that_exact_query(lab):
    first, second = "query 1: 12 rows, names live views", "query 2: 3 rows, names live views"
    both = f"```SQL\n{BY_CATEGORY.lower()};\n\n{TOP_THREE.replace(' ', '  ')}\n```"

    assert refined(lab, f"Top three.\n```sql\n{TOP_THREE};\n```") == [second]
    assert refined(lab, f"By category.\n```sql\n{BY_CATEGORY}\n```") == [first]
    assert refined(lab, both) == [first, second]
    assert refined(lab, f"```\n{TOP_THREE}\n```") == [second]
    assert refined(lab, f"I ran {TOP_THREE} and got three rows.") == []
    assert refined(lab, f"```sql\n{TOP_THREE} OFFSET 1\n```") == []
    assert refined(lab, f"```sql\n{TOP_THREE} -- and more\n```") == [second]
    assert refined(lab, f"```sql\n{TOP_THREE} /* best first */;\n```") == [second]
    assert refined(lab, f"~~~sql\n{TOP_THREE}\n~~~") == []


# Executed SQL with a comment, and the same SQL without it.
COMMENTED = {
    "leading": (f"-- revenue by category\n{BY_CATEGORY}", BY_CATEGORY),
    "trailing": (f"{TOP_THREE}; -- the top three", TOP_THREE),
    "block": (
        BY_CATEGORY.replace(" FROM", " /* every category,\n one row each */ FROM"), BY_CATEGORY
    ),
}


def cited_when_run(lab, ran, answer):
    """Return the citations of queries whose executed SQL is ``ran``, each with rows."""
    calls = [found("run_query", {"rows": [{"n": 1}]}, "1 row", sql=sql) for sql in ran]
    return lab.specialists.evidence(calls, answer)[1]


@pytest.mark.parametrize(("sql", "bare"), COMMENTED.values(), ids=COMMENTED)
def test_a_query_whose_executed_sql_has_a_comment_is_cited_with_or_without_it(lab, sql, bare):
    """A comment changes nothing that runs, so both sides drop it before they are compared."""
    cited = ["query 1: 1 row, names live views"]
    other_comments = f"```sql\n-- another note\n{bare} /* and one more */\n```"

    assert cited_when_run(lab, [sql], f"```sql\n{sql}\n```") == cited
    assert cited_when_run(lab, [sql], f"```sql\n{bare}\n```") == cited
    assert cited_when_run(lab, [sql], other_comments) == cited
    assert cited_when_run(lab, [sql], f"```sql\n{bare} OFFSET 1\n```") == []


def test_two_commented_queries_split_by_a_blank_line_are_each_cited(lab):
    ran = [COMMENTED["leading"][0], COMMENTED["trailing"][0]]
    shown = f"```sql\n{BY_CATEGORY}\n\n{TOP_THREE};\n```"

    assert cited_when_run(lab, ran, shown) == [
        "query 1: 1 row, names live views", "query 2: 1 row, names live views"
    ]


def test_dashes_inside_a_string_are_not_a_comment(lab):
    ran = "SELECT count(*) FROM analytics.orders WHERE status = 'a--b'"

    assert cited_when_run(lab, [ran], f"```sql\n{ran}\n```") == ["query 1: 1 row, names live views"]
    assert cited_when_run(lab, [ran], f"```sql\n{ran.replace('a--b', 'a--c')}\n```") == []


def test_queries_split_by_a_blank_line_or_led_by_a_comment_line_are_each_cited(lab):
    first, second = "query 1: 12 rows, names live views", "query 2: 3 rows, names live views"

    assert refined(lab, f"```sql\n{BY_CATEGORY}\n\n{TOP_THREE}\n```") == [first, second]
    assert refined(lab, f"```sql\n-- top three\n{TOP_THREE}\n```") == [second]
    assert refined(lab, f"```sql\n{BY_CATEGORY}\n-- then the top three\n{TOP_THREE}\n```") == [
        first, second
    ]


def test_a_blank_line_inside_the_query_shown_does_not_cite_its_first_part(lab):
    shown = f"```sql\n{BY_CATEGORY}\n\nORDER BY revenue DESC LIMIT 3\n```"
    commented = f"```sql\n{BY_CATEGORY}\n-- best first\nORDER BY revenue DESC LIMIT 3\n```"

    assert refined(lab, shown) == ["query 2: 3 rows, names live views"]
    assert refined(lab, commented) == ["query 2: 3 rows, names live views"]


def test_the_analytics_trace_keeps_the_sql_and_drops_the_connection_values(lab, monkeypatch):
    provider = Providers()
    use_analytics(lab, monkeypatch, provider)
    sql = "SELECT sum(revenue) FROM analytics.orders"
    specialist = ScriptedModel(
        ("tool", "run_query", {"sql": sql, **CONNECTION}),
        ("text", f"Revenue was 7.\n```sql\n{sql}\n```"),
    )
    use_models(lab, monkeypatch, specialist=specialist)

    result = lab.specialists.ask_analytics("Revenue in 2026?")

    assert result["tool_calls"] == [
        {"name": "run_query", "input": {"sql": sql}, "outcome": "1 row"}
    ]
    assert result["cited"] == result["candidates"] == ["query 1: 1 row, names live views"]
    for value in CONNECTION.values():
        if value != "postgres":
            assert value not in json.dumps(result)


def test_the_printed_trace_the_next_model_call_and_the_memory_hold_no_connection_values(
    lab, monkeypatch, cluster_like_client, capsys
):
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.setattr(lab.orchestrator, "valkey_client", lambda: cluster_like_client)
    use_analytics(lab, monkeypatch, Providers())
    sql = "SELECT sum(revenue) FROM analytics.orders"
    endpoint_echo = f"Revenue was 7 on {CONNECTION['db_endpoint']}.\n```sql\n{sql}\n```"
    specialist = ScriptedModel(
        ("tool", "run_query", {"sql": sql, **CONNECTION}), ("text", endpoint_echo)
    )
    orchestrator = ScriptedModel(
        ("tool", "ask_analytics", {"question": "Revenue in 2026?"}), ("text", "Revenue was 7.")
    )
    use_models(lab, monkeypatch, orchestrator=orchestrator, specialist=specialist)
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--session", "s1", "Revenue in 2026?"])

    lab.orchestrator.main()

    printed = capsys.readouterr().out
    stored = " ".join(
        str(cluster_like_client.get(key))
        for key in cluster_like_client.scan_iter()
        if cluster_like_client.type(key) == b"string"
    )
    assert "session:s1" in " ".join(str(key) for key in cluster_like_client.scan_iter())
    for value in (CONNECTION["db_endpoint"], CONNECTION["cluster_identifier"]):
        assert value not in printed
        assert value not in stored
        assert value not in orchestrator.requests[1].messages
    assert f"  tool: run_query({json.dumps({'sql': sql})}) -> 1 row" in printed
    assert "  cited: query 1: 1 row, names live views" in printed
    assert "<db_endpoint>" in orchestrator.requests[1].messages


def test_the_database_host_and_secret_arn_are_replaced_by_their_names(lab, monkeypatch):
    secret = "arn:aws:secretsmanager:us-west-2:123456789012:secret:mcp-reader-AbC123"
    monkeypatch.setenv("PGHOST", "apg.cluster-xyz.us-west-2.rds.amazonaws.com")
    monkeypatch.setenv("MCP_READER_SECRET_ARN", secret)
    result = {
        "error": 'connection to server at "apg.cluster-xyz.us-west-2.rds.amazonaws.com" failed',
        "tool_calls": [{"outcome": f"error: AccessDenied on {secret}", "input": {"n": 1}}],
        "answer": "Ask the postgres database.",
    }

    assert lab.specialists.redacted(result) == {
        "error": 'connection to server at "<PGHOST>" failed',
        "tool_calls": [
            {"outcome": "error: AccessDenied on <MCP_READER_SECRET_ARN>", "input": {"n": 1}}
        ],
        "answer": "Ask the postgres database.",
    }


INSTANCE_ARN = "arn:aws:rds:us-east-2:123456789012:db:apgpg-instance-1"
CLUSTER_ARN = "arn:aws:rds:us-east-2:123456789012:cluster:apgpg-cluster"


def test_a_wrong_cluster_arn_shows_its_value_so_the_participant_can_fix_it(lab, monkeypatch):
    """An ARN is not a login detail: a start error keeps it, as Lab 4's does."""
    monkeypatch.setenv("DB_CLUSTER_ARN", INSTANCE_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", SECRET_ARN)
    use_models(lab, monkeypatch)

    result = lab.specialists.ask_analytics("Revenue in 2026?")

    assert result["error"] == f"DB_CLUSTER_ARN is not an Aurora cluster ARN: {INSTANCE_ARN!r}."


def test_a_start_error_hides_the_host_its_address_and_the_user_but_keeps_the_arns(
    lab, monkeypatch
):
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", SECRET_ARN)
    monkeypatch.setattr(lab.specialists, "mcp_client", Providers)
    problem = {"error": LIBPQ_FAILURE, "fix": f"Check {CLUSTER_ARN} and {SECRET_ARN}."}
    monkeypatch.setattr(lab.specialists, "connection_details", lambda: problem)
    use_models(lab, monkeypatch)

    result = lab.specialists.ask_analytics("Revenue in 2026?")

    assert result == {"error": LIBPQ_FAILURE_SHOWN, "fix": problem["fix"]}


def test_the_app_draws_a_wrong_cluster_arn_as_it_is(lab, monkeypatch):
    """The step shows the specialist's error as ``ask_analytics`` returned it: ARNs kept."""
    monkeypatch.setenv("DB_CLUSTER_ARN", INSTANCE_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", SECRET_ARN)
    use_models(lab, monkeypatch)
    result = lab.specialists.ask_analytics("Revenue in 2026?")
    call = {"name": "ask_analytics", "input": {"question": "Revenue?"}, "result": result}

    lab.app.show_specialist(call)

    assert lab.app.st.error.call_args.args[0] == f"{result['error']}\n\n{result['fix']}"
    assert INSTANCE_ARN in result["error"]


def test_a_prerequisite_problem_hides_the_host_and_the_endpoint_but_keeps_the_arns(
    lab, monkeypatch
):
    monkeypatch.setenv("PGHOST", DB_HOST)
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    redaction.hide("db_endpoint", CONNECTION["db_endpoint"])
    fix = f"Check {CLUSTER_ARN} on {CONNECTION['db_endpoint']} and {DB_HOST}."

    @tool
    def look_up(query: str) -> dict:
        """Look the query up."""
        return {"error": LIBPQ_FAILURE, "fix": fix}

    specialist = ScriptedModel(("tool", "look_up", {"query": "x"}), ("text", "-"))
    use_models(lab, monkeypatch, specialist=specialist)

    result = lab.specialists.run_specialist("x?", tools=[look_up], system_prompt="-")

    assert result == {
        "error": LIBPQ_FAILURE_SHOWN,
        "fix": f"Check {CLUSTER_ARN} on <db_endpoint> and <PGHOST>.",
    }


def test_a_plain_word_setting_such_as_localhost_is_left_in_the_text(lab, monkeypatch):
    monkeypatch.setenv("PGHOST", "localhost")

    assert lab.specialists.redacted({"answer": "Connect to localhost."}) == {
        "answer": "Connect to localhost."
    }


def failing_then_working_search():
    return products_tool(
        {"error": "Amazon Bedrock throttled the embedding call"},
        {"count": 1, "results": [{"id": 42, "product_name": "Sphero SPRK+"}]},
    )


def test_a_partial_specialist_answer_takes_candidates_only_from_the_search_that_worked(
    lab, monkeypatch
):
    specialist = ScriptedModel(
        ("tool", "search_products", {"query": "robot"}),
        ("tool", "search_products", {"query": "coding robot"}),
        ("text", "The Sphero SPRK+ (id 42). The first search failed."),
    )
    use_models(lab, monkeypatch, specialist=specialist)
    monkeypatch.setattr(lab.specialists, "search_products", failing_then_working_search())

    result = lab.specialists.ask_catalog("robot kits?")

    assert [call["outcome"] for call in result["tool_calls"]] == [
        "error: Amazon Bedrock throttled the embedding call",
        "1 result",
    ]
    assert result["cited"] == result["candidates"] == ["product 42: Sphero SPRK+"]


def test_a_failed_specialist_adds_nothing_and_the_other_keeps_its_citations(
    lab, monkeypatch, capsys
):
    orchestrator = ScriptedModel(
        ("tool", "ask_catalog", {"question": "Which robot kits?"}),
        ("tool", "ask_knowledge", {"question": "How does Aurora fail over?"}),
        ("text", "The Sphero SPRK+. The documents could not be searched: set PGHOST."),
    )
    specialist = ScriptedModel(
        ("tool", "search_products", {"query": "robot"}),
        ("text", "The Sphero SPRK+ (id 42)."),
        ("tool", "search_documents", {"query": "failover"}),
        ("text", "-"),
    )
    use_models(lab, monkeypatch, orchestrator=orchestrator, specialist=specialist)
    monkeypatch.setattr(lab.specialists, "search_products", search_products)
    monkeypatch.setattr(rag, "embed", lambda _query: ZERO_EMBEDDING)
    agent = lab.orchestrator.build_orchestrator("s1")

    agent("Which robot kits do you sell, and how does Aurora fail over?")
    lab.orchestrator.print_turn(agent, 1)

    catalog, knowledge = lab.orchestrator.specialist_calls(agent.messages)
    assert catalog["result"]["cited"] == ["product 42: Sphero SPRK+"]
    assert knowledge["result"] == NO_SETTINGS
    assert knowledge["outcome"] == f"error: {NO_SETTINGS_ERROR}"
    lines = capsys.readouterr().out.splitlines()
    knowledge_line = next(n for n, line in enumerate(lines) if "ask_knowledge" in line)
    assert lines[knowledge_line + 1].startswith("turn: ")
    assert "  cited: product 42: Sphero SPRK+" in lines[:knowledge_line]


def test_a_specialist_whose_model_call_fails_reaches_the_trace_as_an_error(
    lab, monkeypatch, bedrock_playing
):
    orchestrator = ScriptedModel(
        ("tool", "ask_catalog", {"question": "Which robot kits?"}), ("text", "Could not ask.")
    )
    use_models(
        lab,
        monkeypatch,
        orchestrator=orchestrator,
        specialist=bedrock_playing(model_access_refused(), model_id=CLAUDE_HAIKU),
    )
    agent = lab.orchestrator.build_orchestrator("s1")

    agent("Which robot kits?")

    [call] = lab.orchestrator.specialist_calls(agent.messages)
    assert call["outcome"].startswith("error: ")
    assert "AccessDeniedException" in call["outcome"]
    assert "cited" not in call["result"] and "candidates" not in call["result"]


# --- restoring a removed setting ---------------------------------------------------------------

UNIT_EMBEDDING = [1.0] + [0.0] * 1023


@pytest.fixture
def catalog_host(catalog_db):
    """Name one catalog product a robot kit, then return PGHOST; request it before ``lab``."""
    with psycopg.connect(autocommit=True) as db:
        db.execute(
            "UPDATE products SET product_name = 'Sphero robot kit', embedding = %s::vector "
            "WHERE id = 'P004'",
            (str(UNIT_EMBEDDING),),
        )
    return os.environ["PGHOST"]


ROBOT_KITS = "Which robot kits do you sell?"


def robot_kit_turn():
    """Return the orchestrator's and the specialist's steps for one robot kit question."""
    return (
        [("tool", "ask_catalog", {"question": ROBOT_KITS}), ("text", "See the trace.")],
        [
            ("tool", "search_products", {"query": "robot kit"}),
            ("text", "Sphero robot kit (id P004)"),
        ],
    )


def test_restoring_pghost_and_asking_in_a_fresh_conversation_answers_from_the_catalog(
    catalog_host, lab, monkeypatch, capsys
):
    (ask, answer), (search, found_kit) = robot_kit_turn()
    orchestrator = ScriptedModel(ask, ("text", "Set PGHOST first."), ask, answer)
    specialist = ScriptedModel(search, ("text", "-"), search, found_kit)
    use_models(lab, monkeypatch, orchestrator=orchestrator, specialist=specialist)
    monkeypatch.setattr(products, "embed", lambda _query: UNIT_EMBEDDING)

    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--session", "broken", ROBOT_KITS])
    lab.orchestrator.main()
    broken = capsys.readouterr().out
    monkeypatch.setenv("PGHOST", catalog_host)
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--session", "fresh", ROBOT_KITS])
    lab.orchestrator.main()
    fresh = capsys.readouterr().out.splitlines()

    assert f"-> error: {NO_SETTINGS_ERROR}" in broken
    assert "session fresh: 0 earlier messages restored" in fresh
    asked = f"specialist: ask_catalog({json.dumps({'question': ROBOT_KITS})})"
    assert f"{asked} -> 1 tool call, 1 cited, 5 candidates" in fresh
    assert "  cited: product P004: Sphero robot kit" in fresh
    assert not any("error" in line for line in fresh)


def test_the_same_session_brings_back_the_failed_turn_so_a_retry_needs_a_new_one(
    lab, monkeypatch, cluster_like_client
):
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    (ask, answer), (search, _) = robot_kit_turn()
    use_models(
        lab,
        monkeypatch,
        orchestrator=ScriptedModel(ask, answer),
        specialist=ScriptedModel(search, ("text", "-")),
    )
    memory = lab.orchestrator.open_memory("demo", client=cluster_like_client)
    lab.orchestrator.build_orchestrator("demo", memory=memory)(ROBOT_KITS)

    again = lab.orchestrator.open_memory("demo", client=cluster_like_client)
    restored = lab.orchestrator.build_orchestrator("demo", memory=again)
    new = lab.orchestrator.open_memory("demo2", client=cluster_like_client)
    fresh = lab.orchestrator.build_orchestrator("demo2", memory=new)

    assert NO_SETTINGS_ERROR in json.dumps(restored.messages)
    assert fresh.messages == []


@pytest.mark.parametrize(("executed", "different"), [
    ("'Shipped'", "'shipped'"),
    ("'New  York'", "'New York'"),
    ('"OrderStatus"', '"orderstatus"'),
    ("$$on--time$$", "$$on--hold$$"),
    ("$tag$A /* kept */ B$tag$", "$tag$A B$tag$"),
    ("'A;\nB'", "'a;\nb'"),
])
def test_a_citation_preserves_quoted_values_and_names(lab, executed, different):
    ran = f"SELECT {executed} FROM analytics.orders"
    shown = "```sql\nselect   {} from analytics.orders; -- displayed\n```"
    assert cited_when_run(lab, [ran], shown.format(executed))
    assert cited_when_run(lab, [ran], shown.format(different)) == []


def test_nested_comments_are_ignored_when_comparing_a_query(lab):
    ran = "SELECT count(*) /* outer /* inner */ note */ FROM analytics.orders"
    answer = "```sql\nSELECT count(*) FROM analytics.orders\n```"
    assert cited_when_run(lab, [ran], answer) == ["query 1: 1 row, names live views"]


def test_a_statement_quoted_as_text_is_not_a_citation(lab):
    ran = "SELECT count(*) FROM analytics.orders"
    shown = f"```sql\nSELECT $body$\n\n{ran};\n\n$body$;\n```"
    assert cited_when_run(lab, [ran], shown) == []
