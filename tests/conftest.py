"""Shared fixtures: a pgvector-enabled connection that skips when no database is configured."""

import asyncio
import collections
import importlib.util
import json
import os
import random
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import psycopg
import pytest
from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookRegistry, MessageAddedEvent
from strands.models import Model
from valkey.exceptions import ResponseError, ValkeyClusterException
from valkey.exceptions import TimeoutError as ValkeyTimeoutError

from workshop_common import pacing, redaction
from workshop_common.db import connect
from workshop_common.valkey_connection import valkey_client

NEEDS_POSTGRES = "needs PostgreSQL: set PGHOST"
NEEDS_VALKEY = "needs Valkey with search: set VALKEY_HOST"
CROSSSLOT = "CROSSSLOT Keys in request don't hash to the same slot"
DB_HOST = "apg.cluster-xyz.us-west-2.rds.amazonaws.com"
# A failed login as psycopg reports it after trying both addresses of the host: libpq's line for
# each attempt names the host, its address and the user.
LIBPQ_FAILURE = (
    f'connection failed: connection to server at "{DB_HOST}" (10.0.2.45), port 5432 failed: '
    "timeout expired\n"
    "Multiple connection attempts failed. All failures were:\n"
    f"- host: '{DB_HOST}', port: '5432', hostaddr: '10.0.1.23': connection failed: connection "
    f'to server at "{DB_HOST}" (10.0.1.23), port 5432 failed: FATAL:  password authentication '
    'failed for user "alice"\n'
    f"- host: '{DB_HOST}', port: '5432', hostaddr: '10.0.2.45': connection failed: connection "
    f'to server at "{DB_HOST}" (10.0.2.45), port 5432 failed: timeout expired'
)
LIBPQ_FAILURE_SHOWN = (
    'connection failed: connection to server at "<PGHOST>", port 5432 failed: timeout expired\n'
    "Multiple connection attempts failed. All failures were:\n"
    "- host: '<PGHOST>', port: '5432', hostaddr: '<address>': connection failed: connection to "
    'server at "<PGHOST>", port 5432 failed: FATAL:  password authentication failed for user '
    '"<user>"\n'
    "- host: '<PGHOST>', port: '5432', hostaddr: '<address>': connection failed: connection to "
    'server at "<PGHOST>", port 5432 failed: timeout expired'
)
LOGIN_DETAILS = (DB_HOST, "10.0.1.23", "10.0.2.45", "alice")


def assert_no_login_details(text: str) -> None:
    """Fail when ``text`` names the database host, one of its addresses or the user."""
    for detail in LOGIN_DETAILS:
        assert detail not in text


class ClusterLikeClient(fakeredis.FakeValkey):
    """A fakeredis client that refuses what ElastiCache Serverless refuses.

    The lab's keys hash to different slots, so a command or transaction that names more than
    one of them fails with CROSSSLOT on a cluster-mode endpoint.
    """

    def mget(self, keys, *args):
        raise ResponseError(CROSSSLOT)

    def delete(self, *names):
        if len(names) > 1:
            raise ResponseError(CROSSSLOT)
        return super().delete(*names)

    def pipeline(self, transaction=True, shard_hint=None):
        if transaction:
            raise ResponseError(CROSSSLOT)
        return super().pipeline(transaction=False, shard_hint=shard_hint)


class FlakyClusterClient(ClusterLikeClient):
    """A cluster-like fake that, while ``down`` is True, fails every command as valkey-py does.

    Against a one-node cluster (valkey-bundle 9.1.6), a lost connection makes ``ValkeyCluster``
    drop its only startup node and raise ``ValkeyClusterException`` with ``LOST_NODE`` for each
    command until the server answers again, raised ``from None`` while it handles the socket
    error, which stays its context (here ``REASON``, a read timeout). The same client then works
    again, because its slot map still names the node.
    """

    LOST_NODE = (
        "Valkey Cluster cannot be connected. Please provide at least one reachable node: None"
    )
    REASON = "Timeout reading from socket"

    def __init__(self):
        super().__init__()
        self.down = False

    def execute_command(self, *args, **options):
        if self.down:
            try:
                raise ValkeyTimeoutError(self.REASON)
            except ValkeyTimeoutError:
                raise ValkeyClusterException(self.LOST_NODE) from None
        return super().execute_command(*args, **options)


@pytest.fixture(autouse=True)
def workshop_region(monkeypatch):
    """Set ``AWS_REGION`` as the workshop's ``pg-env.sh`` does, unless the shell sets one.

    The labs never guess a Region, and CI has no AWS configuration. Tests of the Region
    lookup itself remove the variable again.
    """
    if not os.environ.get("AWS_REGION"):
        monkeypatch.setenv("AWS_REGION", "us-west-2")


@pytest.fixture(autouse=True)
def nothing_hidden_yet(monkeypatch):
    """Start each test with no cluster endpoint hidden, as a new process starts."""
    monkeypatch.setattr(redaction, "_hidden", {})


@pytest.fixture
def cluster_like_client():
    """Return a fake Valkey that refuses multi-key commands and transactions."""
    return ClusterLikeClient()


@pytest.fixture
def flaky_cluster_client():
    """Return a cluster-like fake that fails like a lost one-node cluster while ``down`` is set."""
    return FlakyClusterClient()


@pytest.fixture
def bedrock_playing():
    """Return a factory for the labs' Bedrock model whose client plays the given outcomes in turn.

    Each outcome is the events of one ConverseStream response, or an exception the client
    raises. Strands' own handling of Bedrock errors runs, and nothing reaches AWS.
    """
    from workshop_common.bedrock import agent_model
    from workshop_common.pins import CLAUDE_SONNET

    def build(*outcomes, model_id=CLAUDE_SONNET):
        model = agent_model(model_id)
        planned = iter(outcomes)

        def converse_stream(**request):
            outcome = next(planned)
            if isinstance(outcome, Exception):
                raise outcome
            return {"stream": iter(outcome)}

        model.client.converse_stream = converse_stream
        return model

    return build


@pytest.fixture
def conn():
    """Yield an autocommit connection to the PG* database, or skip when PGHOST is unset."""
    if not os.environ.get("PGHOST"):
        pytest.skip(NEEDS_POSTGRES)
    ssl = {"sslmode": os.environ["PGSSLMODE"]} if "PGSSLMODE" in os.environ else {}
    with psycopg.connect(autocommit=True, **ssl) as bootstrap:
        bootstrap.execute("CREATE EXTENSION IF NOT EXISTS vector")
    with connect() as connection:
        yield connection


@pytest.fixture
def load_lab_module():
    """Return a loader for a module in a lab directory (lab names have hyphens: not importable)."""
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent

    def load(lab: str, name: str):
        spec = importlib.util.spec_from_file_location(f"{lab}.{name}", root / lab / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


USAGE = {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120}


class ScriptedModel(Model):
    """A model that plays a script: each request takes the next step.

    A step is ``("tool", name, input)``, ``("tools", [(name, input), ...])``, ``("text", words)``
    or ``("text then tool", words, name, input)``, one message with a few words before a tool
    call, as Claude often writes. The model records the tool names and the messages of every
    request.
    """

    def __init__(self, *steps, on_request=None):
        self.steps = list(steps)
        self.requests = []
        self.on_request = on_request

    def update_config(self, **model_config):
        return None

    def get_config(self):
        return {}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise AssertionError("structured output is not used")
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.requests.append(
            SimpleNamespace(
                tools=[spec["name"] for spec in tool_specs or []],
                messages=json.dumps(messages, default=str),
            )
        )
        if self.on_request:
            self.on_request()
        kind, *rest = self.steps.pop(0)
        yield {"messageStart": {"role": "assistant"}}
        if kind == "text then tool":
            words, *rest = rest
            kind = "tool"
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": words}}}
            yield {"contentBlockStop": {}}
        if kind == "text":
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": rest[0]}}}
            yield {"contentBlockStop": {}}
            stop = "end_turn"
        else:
            calls = rest[0] if kind == "tools" else [tuple(rest)]
            for number, (name, arguments) in enumerate(calls):
                start = {"toolUseId": f"use-{len(self.requests)}-{number}", "name": name}
                yield {"contentBlockStart": {"start": {"toolUse": start}}}
                delta = {"toolUse": {"input": json.dumps(arguments)}}
                yield {"contentBlockDelta": {"delta": delta}}
                yield {"contentBlockStop": {}}
            stop = "tool_use"
        yield {"messageStop": {"stopReason": stop}}
        yield {"metadata": {"usage": USAGE, "metrics": {"latencyMs": 10}}}


async def tool_hook(agent, event_type, use: dict) -> None:
    """Fire a Strands tool hook for ``use`` on ``agent``, the way Strands 1.48's executor does.

    The executor runs each tool call in its own task. An ``Exception`` from a hook reaches the
    agent's caller; any other ``BaseException``, such as Streamlit's stop or rerun, only ends
    that task, because the executor gathers its tasks with ``return_exceptions=True``.
    """
    extra = {"result": {"toolUseId": use["toolUseId"]}} if event_type is AfterToolCallEvent else {}
    event = event_type(agent=agent, selected_tool=None, tool_use=use, invocation_state={}, **extra)
    task = asyncio.create_task(agent.hooks.invoke_callbacks_async(event))
    [outcome] = await asyncio.gather(task, return_exceptions=True)
    if isinstance(outcome, Exception):
        raise outcome


class ChatAgent:
    """The parts of a Strands agent the chat loop relies on: its history and its hooks."""

    def __init__(self, *messages: dict) -> None:
        self.messages = list(messages)
        self.hooks = HookRegistry()


def said(text: str, role: str = "user") -> dict:
    """Return a message holding ``text``, as Strands keeps one in an agent's history."""
    return {"role": role, "content": [{"text": text}]}


async def add_message(agent, message: dict) -> None:
    """Add ``message`` to the agent's history and announce it, as Strands' agent does."""
    agent.messages.append(message)
    await agent.hooks.invoke_callbacks_async(MessageAddedEvent(agent=agent, message=message))


class ToolAgent:
    """A fake Strands agent that calls each tool in turn, firing Strands' tool hooks, then answers.

    Each tool's result is ``result_text``. The hooks fire between the message with the tool use
    and the message with its result, as Strands' tool executor fires them.
    """

    def __init__(self, uses: list[tuple[str, dict]], result_text: str) -> None:
        self.messages: list[dict] = []
        self.hooks = HookRegistry()
        self.uses = [
            {"toolUseId": str(number), "name": name, "input": arguments}
            for number, (name, arguments) in enumerate(uses)
        ]
        self.result_text = result_text

    async def stream_async(self, question: str):
        for use in self.uses:
            yield {"message": {"content": [{"toolUse": use}]}}
            await tool_hook(self, BeforeToolCallEvent, use)
            await tool_hook(self, AfterToolCallEvent, use)
            done = {"toolUseId": use["toolUseId"], "content": [{"text": self.result_text}]}
            yield {"message": {"content": [{"toolResult": done}]}}
        yield {"data": "Done."}


@pytest.fixture
def tool_agent():
    """Return a maker of fake agents that call the given ``(name, input)`` tools in turn."""

    def make(*uses: tuple[str, dict], result_text: str = '{"results": []}') -> ToolAgent:
        return ToolAgent(list(uses), result_text)

    return make


class CommandLineAgent:
    """A fake agent for a command line: it adds ``added`` to its history and streams ``answer``.

    The answer reaches the callback handler in two chunks, then as a finished message, as
    Strands sends it. ``cleanups`` counts the calls to ``cleanup``, which stops Lab 4's MCP
    server.
    """

    def __init__(self, added: list[dict], answer: str) -> None:
        self.messages: list[dict] = []
        self.added = added
        self.answer = answer
        self.callback_handler = None
        self.cleanups = 0

    def __call__(self, question: str) -> str:
        self.messages.extend(self.added)
        middle = len(self.answer) // 2
        for chunk in (self.answer[:middle], self.answer[middle:]):
            self.callback_handler(data=chunk)
        self.callback_handler(message={"role": "assistant", "content": [{"text": self.answer}]})
        return self.answer

    def cleanup(self) -> None:
        self.cleanups += 1


@pytest.fixture
def command_line_agent():
    """Return the maker of fake agents for the command lines (``CommandLineAgent``)."""
    return CommandLineAgent


def tool_turn(name: str, arguments: dict, result_text: str) -> list[dict]:
    """Return the two messages of one tool call: the use and its result."""
    use = {"toolUse": {"toolUseId": "t1", "name": name, "input": arguments}}
    found = {"toolResult": {"toolUseId": "t1", "content": [{"text": result_text}]}}
    return [{"role": "assistant", "content": [use]}, {"role": "user", "content": [found]}]


@pytest.fixture
def one_tool_call():
    """Return the maker of a tool call's two messages, ``tool_turn(name, arguments, result)``."""
    return tool_turn


@pytest.fixture
def live_labels():
    """Return a reader of the live labels a lab's stream wrote to a recording answer area."""

    def labels(answer) -> list[str]:
        return [c.args[0] for c in answer.mock_calls if c[0] == "working"]

    return labels


@pytest.fixture
def expander_labels():
    """Return a reader of the step expanders a recording Streamlit double drew, in order.

    Each step is its label and whether it opened expanded.
    """

    def labels(st) -> list[tuple[str, bool]]:
        return [(c.args[0], c.kwargs["expanded"]) for c in st.expander.call_args_list]

    return labels


@pytest.fixture
def shown_captions():
    """Return a reader of the captions a recording Streamlit double drew, in order.

    The apps draw a caption as ``st.markdown(":gray[:small[...]]")`` through
    ``streamlit_ui.caption``.
    """

    def captions(st) -> list[str]:
        start, end = ":gray[:small[", "]]"
        drawn = [c.args[0] for c in st.markdown.call_args_list]
        shown = [text for text in drawn if text.startswith(start)]
        return [text.removeprefix(start).removesuffix(end) for text in shown]

    return captions


@pytest.fixture
def wipe_valkey(load_lab_module):
    """Return a function that drops lab 5's search index and deletes its cache and session keys.

    A missing index is ignored using the lab's own ``MISSING_INDEX_MESSAGES``; any other error,
    such as an unknown ``FT.DROPINDEX`` command, is raised.
    """
    missing = load_lab_module("05-valkey-cache-memory", "cache").MISSING_INDEX_MESSAGES

    def wipe(client):
        try:
            client.execute_command("FT.DROPINDEX", "semantic_cache")
        except ResponseError as error:
            if not any(text in str(error).lower() for text in missing):
                raise
        for pattern in ("cache:*", "session:*"):
            for key in client.scan_iter(match=pattern):
                client.delete(key)

    return wipe


@pytest.fixture
def valkey_server(wipe_valkey):
    """Yield lab 5's cluster client for the Valkey in ``VALKEY_HOST`` with nothing stored.

    The server must run in cluster mode with the search module (CI starts one). TLS is off
    because that container has none; the lab's own constructor turns it on everywhere else.
    Skips when ``VALKEY_HOST`` is unset.
    """
    if not os.environ.get("VALKEY_HOST"):
        pytest.skip(NEEDS_VALKEY)
    client = valkey_client(tls=False)
    wipe_valkey(client)
    yield client
    wipe_valkey(client)
    client.close()


CATALOG_DATABASE = "mcp_lab_test"
CATALOG_CATEGORIES = ("Electronics", "Home & Kitchen", "Toys & Games", "Books")


@pytest.fixture
def catalog_db(conn, monkeypatch):
    """Create a scratch database holding lab 1's ``products`` table and point ``PGDATABASE`` at it.

    The table has lab 1's columns, including the ``embedding`` vector and the generated
    ``search_vector``, with 24 products over four categories (one with a missing price).
    """
    conn.execute(f"DROP DATABASE IF EXISTS {CATALOG_DATABASE} WITH (FORCE)")
    conn.execute(f"CREATE DATABASE {CATALOG_DATABASE}")
    monkeypatch.setenv("PGDATABASE", CATALOG_DATABASE)
    ssl = {"sslmode": os.environ["PGSSLMODE"]} if "PGSSLMODE" in os.environ else {}
    with psycopg.connect(autocommit=True, **ssl) as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute(
            """
            CREATE TABLE products (
                id text PRIMARY KEY, product_name text NOT NULL, category text NOT NULL,
                category_path text, price numeric(10, 2), description text,
                specification text, image_url text, product_url text,
                embedding vector(1024) NOT NULL,
                search_vector tsvector GENERATED ALWAYS AS (
                    to_tsvector('english', coalesce(product_name, ''))
                ) STORED
            )
            """
        )
        zeros = "[" + ",".join(["0"] * 1024) + "]"
        for number in range(24):
            category = CATALOG_CATEGORIES[number % len(CATALOG_CATEGORIES)]
            price = None if number == 5 else 10 + number * 7.5
            db.execute(
                "INSERT INTO products (id, product_name, category, price, embedding) "
                "VALUES (%s, %s, %s, %s, %s::vector)",
                (f"P{number:03d}", f"Product {number}", category, price, zeros),
            )
    try:
        yield
    finally:
        conn.execute(f"DROP DATABASE IF EXISTS {CATALOG_DATABASE} WITH (FORCE)")


READER_ROLE_SQL = "SELECT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mcp_reader')"
READER_IN_THE_WAY = (
    "mcp_reader already exists on this cluster. This test checks the line for a missing role, "
    "so it needs the role absent. It does not create or drop the role."
)
NOT_OUR_READER = (
    "mcp_reader already exists on this cluster. This test creates, changes and drops that role, "
    "so it does not run against one it did not create."
)


def reader_role_exists() -> bool:
    """Return True when the cluster-wide ``mcp_reader`` role exists."""
    with connect() as admin:
        return admin.execute(READER_ROLE_SQL).fetchone()[0]


def drop_reader_role() -> None:
    """Drop ``mcp_reader``, with its grants and objects in the current database."""
    with connect() as admin:
        admin.execute("DROP OWNED BY mcp_reader")
        admin.execute("DROP ROLE mcp_reader")


@pytest.fixture
def owned_reader_role(catalog_db):
    """Skip unless ``mcp_reader`` is absent, then drop the role the test created.

    The role is cluster-wide, so one that existed before the test belongs to someone else. A test
    that creates, changes or drops the role does not run against it.
    """
    if reader_role_exists():
        pytest.skip(NOT_OUR_READER)
    yield
    if reader_role_exists():
        drop_reader_role()


@pytest.fixture
def absent_reader_role(catalog_db):
    """Skip when ``mcp_reader`` exists, for a test that needs the role absent.

    The test neither creates nor drops the role, so there is nothing to clean up.
    """
    if reader_role_exists():
        pytest.skip(READER_IN_THE_WAY)


@pytest.fixture
def reader_role(catalog_db):
    """Make sure ``mcp_reader`` exists, and drop it afterwards only if this fixture created it."""
    created = not reader_role_exists()
    if created:
        with connect() as admin:
            admin.execute("CREATE ROLE mcp_reader")
    yield
    if created:
        drop_reader_role()


# Aurora's master user is not a superuser: it has LOGIN, CREATEROLE and CREATEDB, owns what the
# labs create (Lab 1's products, Lab 4's schemas) and may create schemas in the lab database and
# tables in its public schema, which it does not own (rdsadmin owns `postgres` on Aurora).
AURORA_ADMIN = f"apgpg_test_admin_{os.getpid()}"
AURORA_ADMIN_PASSWORD = "aurora-admin-test-password"


@pytest.fixture
def aurora_admin(owned_reader_role, conn):
    """Point the PG* settings at a non-superuser admin shaped like Aurora's master user.

    ``mcp_reader`` must not exist (``owned_reader_role``), so the admin's own setup run creates it
    and the admin gets the creator's ADMIN OPTION on it, as on Aurora. Everything the admin owns
    is given back to the test superuser and the admin is dropped afterwards.
    """
    conn.execute(
        f"CREATE ROLE {AURORA_ADMIN} LOGIN NOSUPERUSER CREATEROLE CREATEDB "
        f"PASSWORD '{AURORA_ADMIN_PASSWORD}'"
    )
    with connect() as superuser:
        database = superuser.execute("SELECT current_database()").fetchone()[0]
        superuser.execute(f"GRANT CREATE ON DATABASE {database} TO {AURORA_ADMIN}")
        superuser.execute(f"GRANT CREATE ON SCHEMA public TO {AURORA_ADMIN}")
        superuser.execute(f"ALTER TABLE products OWNER TO {AURORA_ADMIN}")
    try:
        with pytest.MonkeyPatch.context() as acting:
            acting.setenv("PGUSER", AURORA_ADMIN)
            acting.setenv("PGPASSWORD", AURORA_ADMIN_PASSWORD)
            yield AURORA_ADMIN
    finally:
        with connect() as superuser:
            made = superuser.execute(
                "SELECT string_agg(quote_ident(rolname), ', ') FROM pg_roles "
                "WHERE starts_with(rolname, %s)",
                (f"{AURORA_ADMIN}_",),
            ).fetchone()[0]
            if made:
                superuser.execute(f"DROP OWNED BY {made}")
                superuser.execute(f"DROP ROLE {made}")
            superuser.execute(f"REASSIGN OWNED BY {AURORA_ADMIN} TO CURRENT_USER")
            superuser.execute(f"DROP OWNED BY {AURORA_ADMIN}")
        conn.execute(f"DROP ROLE {AURORA_ADMIN}")


STANDIN_LAKE_SQL = """
    DROP SCHEMA IF EXISTS lake CASCADE;
    CREATE SCHEMA lake;
    CREATE TABLE lake.order_lines (
        order_id    integer,
        customer_id integer,
        ordered_at  timestamptz,
        status      text,
        product_id  text,
        quantity    integer,
        unit_price  numeric(10, 2)
    );
"""


@pytest.fixture
def seed_lab4():
    """Return a function that seeds lab 4 locally, with a plain ``lake.order_lines`` table.

    Local PostgreSQL has no ``aurora_analytics`` (a foreign table cannot read Parquet), so a
    plain table with the foreign table's columns stands in for it, filled with the order lines
    before the cutoff. The history view is the one the real attach step creates.
    """

    def run(seed_module):
        with connect() as db:
            counts, lake_lines = seed_module.seed(db)
            db.execute(STANDIN_LAKE_SQL)
            with db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO lake.order_lines VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    lake_lines,
                )
            seed_module.create_history_view(db)
        return counts, lake_lines

    return run


LAB4_DIR = Path(__file__).resolve().parent.parent / "04-mcp-data-agent"
REVENUE_STATUSES = ("delivered", "shipped")


class Story:
    """One run of lab 4's order generator over a catalog, with the lookups the story tests need.

    Growth compares January to November 2026 with January to November 2025, and revenue is
    ``quantity * unit_price`` over delivered and shipped orders, summed exactly as ``Decimal``.
    Pass ``statuses`` to count other orders: every placed order, for example, leaves out the
    chance of which orders are cancelled or returned.
    """

    def __init__(self, module, products, seed: int):
        self.seed = module
        self.products = products
        self.category = {product_id: category for product_id, _, category in products}
        rng = random.Random(seed)
        self.customers = module.generate_customers(rng)
        self.orders, self.items = module.generate_orders(rng, self.customers, products)
        self.segment = {row[0]: row[1] for row in self.customers}
        self.when = {row[0]: row[2] for row in self.orders}
        self.status = {row[0]: row[3] for row in self.orders}
        self.buyer = {row[0]: row[1] for row in self.orders}

    def in_period(self, order_id: int, year: int) -> bool:
        placed = self.when[order_id]
        return placed.year == year and placed.month <= 11

    def segment_of(self, item) -> str:
        return self.segment[self.buyer[item[0]]]

    def category_of(self, item) -> str:
        return self.category[item[1]]

    def revenue(self, key, year: int, statuses=REVENUE_STATUSES) -> dict[str, Decimal]:
        """Return revenue per ``key(item)`` over January to November of ``year``."""
        totals: dict[str, Decimal] = collections.defaultdict(Decimal)
        for item in self.items:
            order_id = item[0]
            if self.status[order_id] in statuses and self.in_period(order_id, year):
                totals[key(item)] += item[2] * item[3]
        return totals

    def total(self, year: int, statuses=REVENUE_STATUSES) -> Decimal:
        return self.revenue(lambda item: "all", year, statuses)["all"]

    def growth(self, key, statuses=REVENUE_STATUSES) -> dict[str, float]:
        before, after = self.revenue(key, 2025, statuses), self.revenue(key, 2026, statuses)
        return {name: float(after[name] / before[name] - 1) for name in before}

    def store_growth(self, statuses=REVENUE_STATUSES) -> float:
        return float(self.total(2026, statuses) / self.total(2025, statuses) - 1)

    def daily_orders(self) -> collections.Counter:
        return collections.Counter(self.when[order_id].date() for order_id in self.when)

    def monthly_orders(self) -> collections.Counter:
        return collections.Counter((p.year, p.month) for p in self.when.values())


@pytest.fixture(scope="session")
def lab4_seed():
    """Return lab 4's ``seed_orders`` module, loaded once; it imports ``setup_reader`` beside it."""
    sys.path.insert(0, str(LAB4_DIR))
    try:
        path = LAB4_DIR / "seed_orders.py"
        spec = importlib.util.spec_from_file_location("seed_orders_story", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(LAB4_DIR))
    return module


@pytest.fixture(scope="session")
def story_of(lab4_seed):
    """Return ``story_of(products, seed=SEED)``: one generator run as a ``Story``."""

    def run(products, seed: int | None = None) -> Story:
        return Story(lab4_seed, products, lab4_seed.SEED if seed is None else seed)

    return run


class PacingClock:
    """A fake clock for the answer pacer: it is the pacer's clock, and its sleep moves it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        """Move the clock on by ``seconds`` and let the other tasks run, without waiting."""
        self.now += seconds
        await asyncio.sleep(0)


@pytest.fixture(autouse=True)
def pacing_clock(monkeypatch) -> PacingClock:
    """Give every test an instant pacer, so no test waits for an answer to be revealed."""
    clock = PacingClock()
    monkeypatch.setattr(pacing, "now", clock)
    monkeypatch.setattr(pacing, "sleep", clock.sleep)
    return clock
