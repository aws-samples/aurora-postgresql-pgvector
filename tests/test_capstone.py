"""Tests for lab 6: the orchestrator, its three specialists, its memory and its app.

Bedrock is replaced by scripted models, the products and documents by stub tools, and the MCP
server by a stub tool provider, so the tests run offline.
"""

import asyncio
import importlib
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
from conftest import ScriptedModel
from strands import tool
from strands.tools.tool_provider import ToolProvider
from strands.types.exceptions import SessionException, ToolProviderException
from streamlit.runtime.scriptrunner import StopException
from valkey.exceptions import TimeoutError as ValkeyTimeoutError

from workshop_common import streamlit_chat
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
def run_query(sql: str) -> list:
    """Run SQL (a stand-in for the MCP tool of the same name)."""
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
    assert "sources" in prompt and "`error` and `fix`" in prompt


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
    assert call["result"]["sources"] == ["product 42: Sphero SPRK+"]
    assert call["outcome"] == "1 tool call, 1 source"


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
        ("text", "Aurora fails over [Aurora.pdf]"),
    )
    use_models(lab, monkeypatch, specialist=specialist)
    monkeypatch.setattr(lab.specialists, "search_documents", search_documents)

    result = lab.specialists.ask_knowledge("How does failover work?")

    assert result == {
        "answer": "Aurora fails over [Aurora.pdf]",
        "tool_calls": [
            {"name": "search_documents", "input": {"query": "failover"}, "outcome": "1 result"}
        ],
        "sources": ["Aurora.pdf, chunk 3"],
    }


def test_sources_come_from_each_tool_without_repeats(lab):
    specialists = lab.specialists

    def call(name, **result_and_input):
        return {"name": name, "input": {}, "result": {}, "outcome": "", **result_and_input}

    calls = [
        call("search_products", result={"results": [{"id": 1, "product_name": "A"}]}),
        call("search_products", result={"results": [{"id": 1, "product_name": "A"}]}),
        call("retrieve_from_knowledge_base", result={"results": [{"source_uri": "s3://b/x.pdf"}]}),
        call("run_query", input={"sql": "SELECT 1 FROM analytics.orders"}, result={"rows": []}),
        call("run_query", input={"sql": "SELECT 1 FROM analytics.order_lines_history"}),
        call("run_query", input={"sql": "SELECT 1 FROM analytics.orders"}, result={"error": "x"}),
    ]

    assert specialists.sources_from(calls) == [
        "product 1: A",
        "s3://b/x.pdf",
        "analytics: live",
        "analytics: lake",
    ]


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
    assert first["sources"] == ["analytics: live"]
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
    assert f"{asked} -> 1 tool call, 1 source" in lines
    assert '  tool: search_products({"query": "coding"}) -> 1 result' in lines
    assert "  source: product 42: Sphero SPRK+" in lines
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
    assert calls[0]["outcome"] == "1 tool call, 1 source"
    assert calls[1]["result"]["input_tokens"] == 200
    assert calls[1]["outcome"].endswith("orchestrator tokens: 200 input, 40 output")
    assert type(calls[0]["ms"]) is int and "ms" not in calls[1]
    [(label, expanded)] = expander_labels(lab.app.st)
    assert label.startswith(":gray[1] `ask_catalog` :gray[q] :blue-badge[1 tool call, 1 source] ")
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


ZERO = ":orange-badge[0 rows]"


def test_a_specialist_step_shows_its_tool_calls_then_its_sources_then_its_answer(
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
        "sources": ["analytics: live", "analytics: live + lake"],
    }
    calls = [
        {"name": "ask_analytics", "input": {"question": "Revenue?"}, "result": result, "ms": 2400},
        {"name": "turn", "input": {}, "result": {}, "outcome": "9.1 s including the specialists"},
    ]
    calls[0]["outcome"] = "2 tool calls, 2 sources"

    lab.app.show_tool_calls(calls, first=1, live=True)

    assert expander_labels(lab.app.st) == [
        (
            ":gray[1] `ask_analytics` :gray[Revenue?] :blue-badge[2 tool calls, 2 sources] "
            ":gray[2.4 s]",
            True,
        )
    ]
    drawn = [
        (c[0], c.args) for c in lab.app.st.mock_calls if c[0] in ("markdown", "caption", "json")
    ]
    assert drawn == [
        ("markdown", ("`get_table_schema` :gray[analytics.orders] :blue-badge[9 rows]",)),
        ("markdown", ("`run_query` :gray[SELECT sum(revenue) FROM analytics.orders] " + ZERO,)),
        ("markdown", (":gray[:small[Sources]]",)),
        ("markdown", ("- analytics\\: live\n- analytics\\: live + lake",)),
        ("markdown", ("Revenue grew **12%**.",)),
        ("json", ({"input": calls[0]["input"], "result": result},)),
        ("markdown", (":gray[:small[Orchestrator turn: 9.1 s including the specialists]]",)),
    ]


def test_a_replayed_turn_is_collapsed_and_has_no_duration(lab, shown_captions, expander_labels):
    call = {
        "name": "ask_catalog",
        "input": {"question": "Desks?"},
        "result": {"answer": "Two desks.", "tool_calls": [], "sources": []},
        "outcome": "0 tool calls, 0 sources",
    }

    lab.app.show_tool_calls([call])

    assert expander_labels(lab.app.st) == [
        (":gray[1] `ask_catalog` :gray[Desks?] :orange-badge[0 tool calls, 0 sources]", False)
    ]
    assert shown_captions(lab.app.st) == []


def test_cached_tokens_are_counted_apart_from_input_tokens(lab):
    metrics = lab.orchestrator.TurnMetrics(2.0, 2, 6, 1500, 600, 606)

    assert metrics.describe() == (
        "2.0 s including the specialists, 2 orchestrator model calls, "
        "orchestrator tokens: 6 input, 1,500 cached, 600 output"
    )


def test_a_search_contributes_only_its_best_results_as_sources(lab):
    results = [{"id": n, "product_name": f"P{n}"} for n in range(12)]
    call = {"name": "search_products", "input": {}, "result": {"results": results}, "outcome": ""}

    assert lab.specialists.sources_from([call]) == [f"product {n}: P{n}" for n in range(5)]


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
