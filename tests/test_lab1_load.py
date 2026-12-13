"""Lab 1's load: the notebook's cells and ``load_products.py`` build the same ``products`` table.

The load must stay re-runnable after Lab 4 seeds views and a foreign key on ``products``.
"""

import ast
import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import pytest
from botocore.exceptions import ClientError

from workshop_common import catalog as shared
from workshop_common.db import connect
from workshop_common.lake import ANALYTICS_VIEWS
from workshop_common.pins import EMBEDDING_MODEL
from workshop_common.tools.products import apply_search_settings, run_hybrid

LAB = "04-mcp-data-agent"
LAB1 = "01-pgvector-fundamentals"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
NOTEBOOK = (
    Path(__file__).resolve().parent.parent
    / "01-pgvector-fundamentals"
    / "pgvector-fundamentals.ipynb"
)
MARKER = "# load-products:"
# One marker per notebook cell the load runs: parse, embed, load, full-text column.
NOTEBOOK_LOAD = ("= read_catalog()", "embeddings = embed_all(", MARKER, "add_search_column(conn)")
SUMMARY = re.compile(
    r"^Loaded (?P<rows>[\d,]+) rows into products in \d+ s: (?P<new>[\d,]+) new, "
    r"(?P<updated>[\d,]+) updated\. products now holds (?P<total>[\d,]+) rows\.$",
    re.MULTILINE,
)
LATER_SECTIONS_DDL = (
    "CREATE INDEX products_embedding_hnsw ON products USING hnsw (embedding vector_cosine_ops)",
    "CREATE INDEX products_embedding_halfvec ON products "
    "USING hnsw ((embedding::halfvec(1024)) halfvec_cosine_ops)",
    "ALTER TABLE products ADD COLUMN search_vector tsvector GENERATED ALWAYS AS "
    "(to_tsvector('english', coalesce(product_name, ''))) STORED",
    "CREATE INDEX products_search_vector_gin ON products USING gin (search_vector)",
)
ALREADY_LOADED = (
    "products already holds all 30 catalog rows with their embeddings. Nothing was embedded, "
    "loaded or dropped."
)
INDEXES_NOT_BUILT = (
    "The Lab 1 vector indexes are not built: Lab 1, task 2 builds products_embedding_hnsw "
    "(notebook section 3), and Lab 1, task 3 builds products_embedding_halfvec (notebook section "
    "5). Until then, a vector search reads every row."
)
VIEWS = sorted(ANALYTICS_VIEWS)


def load_cell_source() -> str:
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    found = ["".join(c["source"]) for c in cells if MARKER in "".join(c["source"])]
    assert len(found) == 1, f"expected one cell with {MARKER!r}, found {len(found)}"
    return found[0]


def synthetic_catalog(count: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return ``count`` products (ids P000...) and normalized random 1024-dimension vectors."""
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(count, 1024)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    frame = pd.DataFrame(
        {
            "id": [f"P{number:03d}" for number in range(count)],
            "product_name": [f"Renamed product {number}" for number in range(count)],
            "category": ["Books"] * count,
            "category_path": ["Books | Fiction"] * count,
            "price": [
                None if number == 3 else Decimal(number) + Decimal("12.50")
                for number in range(count)
            ],
            "description": ["d"] * count,
            "specification": ["s"] * count,
            "image_url": [""] * count,
            "product_url": [""] * count,
        }
    )
    return frame, vectors


def run_cell(catalog: pd.DataFrame, embeddings: np.ndarray, capsys) -> str:
    namespace = {"pd": pd, "np": np, "catalog": catalog, "embeddings": embeddings}
    try:
        exec(compile(load_cell_source(), "load-cell", "exec"), namespace)
    finally:
        if "conn" in namespace:
            namespace["conn"].close()
    return capsys.readouterr().out


@pytest.fixture
def seeded_reader(owned_reader_role, load_lab_module, monkeypatch, seed_lab4):
    """Seed lab 4 over the 24 catalog products, with an existing ``mcp_reader`` role."""
    monkeypatch.syspath_prepend(str(LAB_DIR))
    with connect() as admin:
        admin.execute("CREATE ROLE mcp_reader LOGIN")
    seed_lab4(load_lab_module(LAB, "seed_orders"))


def lab4_state() -> dict:
    with connect() as db:
        return {
            "orders": db.execute("SELECT count(*) FROM shop.orders").fetchone()[0],
            "views": [
                row[0]
                for row in db.execute(
                    "SELECT table_name FROM information_schema.views "
                    "WHERE table_schema = 'analytics' ORDER BY 1"
                )
            ],
            "foreign_keys": db.execute(
                "SELECT count(*) FROM pg_constraint "
                "WHERE contype = 'f' AND confrelid = 'public.products'::regclass"
            ).fetchone()[0],
            "can_read": db.execute(
                "SELECT has_table_privilege('mcp_reader', 'analytics.orders', 'SELECT'), "
                "has_table_privilege('mcp_reader', 'shop.orders', 'SELECT')"
            ).fetchone(),
        }


def test_the_load_cell_runs_twice_after_lab_4_is_seeded_and_leaves_lab_4_intact(
    seeded_reader, capsys
):
    before = lab4_state()
    assert before["views"] == VIEWS and before["foreign_keys"] == 1
    catalog, embeddings = synthetic_catalog(30)

    first = run_cell(catalog, embeddings, capsys)
    with connect() as db:
        for statement in LATER_SECTIONS_DDL:
            db.execute(statement)
    second = run_cell(catalog, embeddings, capsys)

    assert "Loaded 30 rows: 6 new, 24 updated" in first
    assert "Loaded 30 rows: 0 new, 30 updated" in second
    assert lab4_state() == before
    with connect() as db:
        assert db.execute("SELECT count(*) FROM products").fetchone()[0] == 30
        row = db.execute(
            "SELECT product_name, price, vector_norm(embedding) FROM products WHERE id = 'P003'"
        ).fetchone()
        assert row[0] == "Renamed product 3" and row[1] is None
        assert abs(row[2] - 1.0) < 1e-4
        for statement in LATER_SECTIONS_DDL:
            db.execute(statement)


def test_the_load_cell_creates_the_table_when_it_is_missing(catalog_db, capsys):
    with connect() as db:
        db.execute("DROP TABLE products")
    catalog, embeddings = synthetic_catalog(5)

    out = run_cell(catalog, embeddings, capsys)

    assert "Loaded 5 rows: 5 new, 0 updated" in out
    with connect() as db:
        assert db.execute("SELECT count(*) FROM products").fetchone()[0] == 5


def test_a_failed_load_leaves_the_existing_rows(catalog_db, capsys):
    catalog, embeddings = synthetic_catalog(5)
    catalog.loc[2, "price"] = Decimal("1e12")

    with pytest.raises(psycopg.errors.Error):
        run_cell(catalog, embeddings, capsys)

    with connect() as db:
        assert db.execute("SELECT count(*) FROM products").fetchone()[0] == 24
        name = db.execute("SELECT product_name FROM products WHERE id = 'P000'").fetchone()[0]
    assert name == "Product 0"


CREATED_INDEX = re.compile(r"CREATE INDEX (?:IF NOT EXISTS )?(\w+)", re.IGNORECASE)
INDEX_DDL = re.compile(r"(?:CREATE|DROP) INDEX", re.IGNORECASE)
TIMER = "started = time.perf_counter()"


def index_ddl_calls(tree: ast.Module) -> list[tuple[int, str]]:
    """Return the line and SQL of each call in a cell that creates or drops an index, in order."""
    found = []
    for node in ast.walk(tree):
        argument = node.args[0] if isinstance(node, ast.Call) and node.args else None
        text = argument.value if isinstance(argument, ast.Constant) else None
        if isinstance(text, str) and INDEX_DDL.search(text):
            found.append((node.lineno, text))
    return sorted(found)


def index_cells() -> list[ast.Module]:
    """Return the parsed code cells of the notebook that create an index, in notebook order."""
    cells = [c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    trees = [ast.parse("".join(cell["source"])) for cell in cells]
    return [
        tree for tree in trees
        if any(CREATED_INDEX.search(text) for _, text in index_ddl_calls(tree))
    ]


def notebook_index_ddl() -> list[str]:
    """Return the SQL the notebook's index cells run, drops included, in notebook order."""
    return [text for tree in index_cells() for _, text in index_ddl_calls(tree)]


def build_later_sections() -> None:
    """Run what notebook sections 3, 5 and 6 run: both HNSW index cells, then the full-text column.

    The index statements are the cells' own, so a cell that cannot run twice fails here too.
    """
    ddl = notebook_index_ddl()
    assert [match[1] for match in map(CREATED_INDEX.search, ddl) if match] == [
        "products_embedding_hnsw",
        "products_embedding_halfvec",
    ]
    assert len(cells_with(("add_search_column(conn)",))) == 1
    with connect() as db:
        for statement in ddl:
            db.execute(statement)
        shared.add_search_column(db)


PLAN_INDEXES = (
    "products_embedding_hnsw",
    "products_embedding_halfvec",
    "products_search_vector_gin",
)
LATER_INDEXES = {
    "products_embedding_halfvec": True,
    "products_embedding_hnsw": True,
    "products_pkey": True,
    "products_search_vector_gin": True,
}


def plan_of(db, statement: str, parameters: tuple = ()) -> str:
    return "\n".join(row[0] for row in db.execute(f"EXPLAIN {statement}", parameters))


def assert_catalog_usable(catalog: pd.DataFrame, vectors: np.ndarray) -> None:
    """Check that ``products`` holds ``catalog`` and that every later-section index answers."""
    target = 7
    with connect() as db:
        indexes = dict(
            db.execute(
                "SELECT c.relname, i.indisvalid FROM pg_index i "
                "JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE i.indrelid = 'products'::regclass"
            ).fetchall()
        )
        names = dict(db.execute("SELECT id, product_name FROM products").fetchall())
        db.execute("SET enable_seqscan = off")
        nearest = "SELECT id FROM products ORDER BY embedding <=> %s LIMIT 3"
        half = (
            "SELECT id FROM products "
            "ORDER BY embedding::halfvec(1024) <=> %s::halfvec(1024) LIMIT 3"
        )
        words = "SELECT id FROM products WHERE search_vector @@ plainto_tsquery('english', %s)"
        vector, word = (vectors[target],), (catalog["product_name"][0].split()[0],)
        plans = [plan_of(db, nearest, vector), plan_of(db, half, vector), plan_of(db, words, word)]
        found = [db.execute(sql, vector).fetchone()[0] for sql in (nearest, half)]
        matching = len(db.execute(words, word).fetchall())
        hybrid = run_hybrid(db, vectors[target], catalog["product_name"][target], 5)[0][0]
    assert indexes == LATER_INDEXES
    assert names == dict(zip(catalog["id"], catalog["product_name"]))
    for plan, index in zip(plans, PLAN_INDEXES):
        assert index in plan, plan
    assert found == [catalog["id"][target]] * 2
    assert matching == len(catalog)
    assert hybrid == catalog["id"][target]


def with_repeated_id(catalog: pd.DataFrame, vectors: np.ndarray):
    """Return the catalog with product 3 twice: COPY takes it, the upsert refuses it."""
    repeated = pd.concat([catalog, catalog.iloc[[3]]], ignore_index=True)
    return repeated, np.vstack([vectors, vectors[3]])


def refusing_trigger() -> None:
    """Make every update of product 20 fail, so the load fails in the upsert, after the drops."""
    with connect() as db:
        db.execute(
            """
            CREATE FUNCTION refuse_product_20() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN RAISE EXCEPTION 'injected failure while updating %', NEW.id; END $$
            """
        )
        db.execute(
            "CREATE TRIGGER refuse_product_20 BEFORE UPDATE ON products FOR EACH ROW "
            "WHEN (NEW.id = 'P020') EXECUTE FUNCTION refuse_product_20()"
        )


def remove_refusing_trigger() -> None:
    with connect() as db:
        db.execute("DROP TRIGGER IF EXISTS refuse_product_20 ON products")
        db.execute("DROP FUNCTION IF EXISTS refuse_product_20()")


def overflowing_price(catalog, vectors):
    catalog.loc[2, "price"] = Decimal("1e12")
    return catalog, vectors


def unsendable_price(catalog, vectors):
    catalog.loc[4, "price"] = "twelve"
    return catalog, vectors


def short_vector(catalog, vectors):
    rows = list(vectors)
    rows[5] = rows[5][:1023]
    return catalog, rows


def missing_embedding(catalog, vectors):
    return catalog, vectors[:-1]


def triggered_failure(catalog, vectors):
    refusing_trigger()
    return catalog, vectors


FAILED_LOADS = {
    "a price numeric(10, 2) cannot hold, refused by COPY": (
        overflowing_price,
        psycopg.errors.NumericValueOutOfRange,
    ),
    "a value the client cannot send, mid-COPY": (unsendable_price, TypeError),
    "a vector with 1023 dimensions, refused by COPY": (short_vector, psycopg.errors.DataException),
    "one embedding fewer than products": (missing_embedding, ValueError),
    "a repeated id, refused by the upsert after the drops": (
        with_repeated_id,
        psycopg.errors.CardinalityViolation,
    ),
    "a trigger that fails the upsert after the drops": (
        triggered_failure,
        psycopg.errors.RaiseException,
    ),
}


@pytest.mark.parametrize("failure", list(FAILED_LOADS))
def test_a_failed_reload_keeps_the_rows_the_hnsw_and_gin_indexes_and_the_full_text_column(
    catalog_db, capsys, failure
):
    loaded, vectors = synthetic_catalog(30)
    run_cell(loaded, vectors, capsys)
    build_later_sections()
    assert_catalog_usable(loaded, vectors)
    inject, error = FAILED_LOADS[failure]
    renamed = loaded.assign(product_name=[f"Broken load {n}" for n in range(30)])

    try:
        with pytest.raises(error):
            run_cell(*inject(renamed, vectors[::-1].copy()), capsys)
    finally:
        remove_refusing_trigger()

    assert_catalog_usable(loaded, vectors)


def test_a_failed_first_load_leaves_no_empty_products_table(catalog_db, capsys):
    with connect() as db:
        db.execute("DROP TABLE products")
    catalog, vectors = with_repeated_id(*synthetic_catalog(5))

    with pytest.raises(psycopg.errors.CardinalityViolation):
        run_cell(catalog, vectors, capsys)

    with connect() as db:
        assert db.execute("SELECT to_regclass('products')").fetchone()[0] is None


def test_the_notebook_sequence_after_a_failed_reload_loads_again_and_rebuilds_with_lab_4_intact(
    seeded_reader, capsys
):
    first, vectors = synthetic_catalog(30)
    run_cell(first, vectors, capsys)
    build_later_sections()
    before = lab4_state()
    refusing_trigger()
    broken = first.assign(product_name=[f"Broken load {n}" for n in range(30)])
    try:
        with pytest.raises(psycopg.errors.RaiseException):
            run_cell(broken, vectors, capsys)
    finally:
        remove_refusing_trigger()
    assert_catalog_usable(first, vectors)
    assert lab4_state() == before
    second = first.assign(product_name=[f"Second load {n}" for n in range(30)])

    out = run_cell(second, vectors, capsys)

    assert "Loaded 30 rows: 0 new, 30 updated" in out
    table = products_table_without_search()
    assert table["indexes"] == ["products_pkey"] and "search_vector" not in table["columns"]
    build_later_sections()
    assert_catalog_usable(second, vectors)
    assert lab4_state() == before


def timer_line(tree: ast.Module) -> int:
    """Return the line where a cell starts its build timer."""
    lines = [
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and ast.unparse(node) == TIMER
    ]
    assert len(lines) == 1, lines
    return lines[0]


def test_each_index_cell_drops_its_index_before_the_timer_so_it_reruns_and_times_a_full_build():
    trees = index_cells()

    assert len(trees) == 2
    for tree in trees:
        calls = index_ddl_calls(tree)
        name = CREATED_INDEX.search(calls[-1][1])[1]
        assert [text for _, text in calls[:-1]] == [f"DROP INDEX IF EXISTS {name}"]
        assert calls[0][0] < timer_line(tree) < calls[-1][0]


def test_after_a_failed_reload_the_index_cells_run_again_and_a_good_reload_builds_once_more(
    catalog_db, capsys
):
    first, vectors = synthetic_catalog(30)
    run_cell(first, vectors, capsys)
    build_later_sections()
    broken = first.assign(product_name=[f"Broken load {n}" for n in range(30)])
    with pytest.raises(psycopg.errors.CardinalityViolation):
        run_cell(*with_repeated_id(broken, vectors), capsys)

    build_later_sections()

    assert_catalog_usable(first, vectors)
    second = first.assign(product_name=[f"Second load {n}" for n in range(30)])
    assert "Loaded 30 rows: 0 new, 30 updated" in run_cell(second, vectors, capsys)
    assert products_table_without_search()["indexes"] == ["products_pkey"]
    build_later_sections()
    assert_catalog_usable(second, vectors)


def notebook_function(name: str) -> ast.FunctionDef:
    """Return the definition of ``name`` from the notebook's code cells."""
    cells = [c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    found = [
        node for cell in cells for node in ast.parse("".join(cell["source"])).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(found) == 1, name
    return found[0]


def hnsw_cell_plans() -> ast.Module:
    """Return section 3's cell up to its recall loop: the build and the two plans it prints."""
    tree = next(
        tree for tree in index_cells()
        if "products_embedding_hnsw" in CREATED_INDEX.search(index_ddl_calls(tree)[-1][1])[1]
    )
    loop = next(n for n, node in enumerate(tree.body) if isinstance(node, ast.For))
    return ast.Module(body=[notebook_function("explain"), *tree.body[:loop]], type_ignores=[])


def test_a_rerun_of_section_3_prints_the_exact_scan_plan_again(catalog_db, capsys):
    first, vectors = synthetic_catalog(30)
    run_cell(first, vectors, capsys)
    code = compile(hnsw_cell_plans(), "section-3", "exec")
    printed = []
    with connect() as db:
        namespace = {
            "conn": db, "np": np, "re": re, "time": __import__("time"),
            "EXACT_SQL": "SELECT id FROM products ORDER BY embedding <=> %s LIMIT 10",
            "eval_vectors": [vectors[0]],
        }
        for _ in range(2):
            exec(code, namespace)
            printed.append(capsys.readouterr().out)

    first_run, rerun = (out.split("With sequential scans disabled")[0] for out in printed)
    assert "Seq Scan on products" in first_run
    assert rerun.split("\n", 1)[1] == first_run.split("\n", 1)[1]


class Statements:
    """Stands in for a connection and records the SQL run on it."""

    def __init__(self):
        self.run = []

    def execute(self, sql, *args):
        self.run.append(sql)
        return self


def test_section_6_names_every_setting_its_printed_query_runs_with(capsys):
    (cell,) = cells_with(("print(hybrid_sql(negated=True))",))
    exec(compile(cell, "section-6", "exec"), {"conn": Statements()})
    printed = " ".join(capsys.readouterr().out.split())
    settings = Statements()
    apply_search_settings(settings, None, negated=True)

    assert len(settings.run) == 2
    assert [statement for statement in settings.run if statement not in printed] == []


def test_a_failed_load_in_the_script_says_so_and_keeps_products_and_its_indexes(
    catalog_db, fake_catalog, load_lab_module, capsys
):
    build_later_sections()
    before = products_table()
    refusing_trigger()

    try:
        with pytest.raises(SystemExit) as stop:
            run_script(load_lab_module, capsys)
    finally:
        remove_refusing_trigger()

    assert stop.value.code == 1
    assert capsys.readouterr().out == (
        "The load failed: injected failure while updating P020. The products table was not "
        "changed. Fix the cause, then run this script again.\n"
    )
    assert products_table() == before
    assert before["indexes"] == sorted(LATER_INDEXES)


def test_a_load_that_fails_while_analyzing_leaves_products_as_it_was(
    catalog_db, fake_catalog, load_lab_module, capsys
):
    """The script says the table was not changed, so nothing may commit before the last step."""
    build_later_sections()
    with connect() as db:
        db.execute(
            "CREATE FUNCTION refuse_analyze(id text) RETURNS text LANGUAGE plpgsql IMMUTABLE AS "
            "$$ BEGIN RAISE EXCEPTION 'injected failure while analyzing %', id; END $$"
        )
        db.execute("CREATE STATISTICS refuse_analyze ON (refuse_analyze(id)) FROM products")
    before = products_table()

    try:
        with pytest.raises(SystemExit) as stop:
            load_lab_module(LAB1, "load_products").main()
    finally:
        out = capsys.readouterr().out
        with connect() as db:
            db.execute("DROP STATISTICS IF EXISTS refuse_analyze")
            db.execute("DROP FUNCTION IF EXISTS refuse_analyze(text)")

    assert stop.value.code == 1
    assert out.startswith("The load failed: injected failure while analyzing ")
    assert "The products table was not changed." in out
    assert products_table() == before


@pytest.mark.usefixtures("aurora_admin", "fake_catalog")
def test_an_aurora_shaped_admin_loads_the_catalog_again_after_lab_4(
    load_lab_module, seed_lab4, monkeypatch, capsys
):
    """The loader that the products fix names runs as a master user who is not a superuser."""
    monkeypatch.syspath_prepend(str(LAB_DIR))
    seed_lab4(load_lab_module(LAB, "seed_orders"))
    capsys.readouterr()

    printed = run_script(load_lab_module, capsys)

    assert SUMMARY.search(printed)["total"] == "30"
    with connect() as admin:
        views = admin.execute(
            "SELECT table_name FROM information_schema.views WHERE table_schema = 'analytics' "
            "ORDER BY 1"
        ).fetchall()
    assert [row[0] for row in views] == VIEWS


def products_table_without_search() -> dict:
    with connect() as db:
        columns = db.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'products'"
        ).fetchall()
        indexes = db.execute(
            "SELECT indexname FROM pg_indexes WHERE tablename = 'products' ORDER BY 1"
        ).fetchall()
    return {"columns": [row[0] for row in columns], "indexes": [row[0] for row in indexes]}


def cells_with(markers: tuple[str, ...]) -> list[str]:
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]]
    found = []
    for marker in markers:
        matching = [source for source in cells if marker in source]
        assert len(matching) == 1, f"expected one cell with {marker!r}, found {len(matching)}"
        found.append(matching[0])
    return found


@pytest.fixture
def fake_catalog(monkeypatch):
    """Serve 30 synthetic products to ``read_catalog`` and a fixed vector per text to ``embed``."""
    catalog, vectors = synthetic_catalog(30)
    catalog["text"] = catalog["product_name"] + ". d s"
    by_text = dict(zip(catalog["text"], vectors))
    monkeypatch.setattr(shared, "read_catalog", lambda: catalog.copy())
    monkeypatch.setattr(shared, "embed", lambda text: by_text[text].tolist())
    return catalog


def run_notebook_load(capsys) -> str:
    namespace = {"display": print}
    try:
        for source in cells_with(NOTEBOOK_LOAD):
            exec(compile(source, "notebook-load", "exec"), namespace)
    finally:
        if "conn" in namespace:
            namespace["conn"].close()
    return capsys.readouterr().out


def run_script(load_lab_module, capsys) -> str:
    load_lab_module(LAB1, "load_products").main()
    return capsys.readouterr().out


def products_table() -> dict:
    with connect() as db:
        return {
            "columns": [
                row[0]
                for row in db.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'products' ORDER BY ordinal_position"
                )
            ],
            "rows": db.execute(
                "SELECT id, product_name, category, category_path, price, description, "
                "specification, image_url, product_url, embedding::text, search_vector::text "
                "FROM products ORDER BY id"
            ).fetchall(),
            "indexes": sorted(
                row[0]
                for row in db.execute(
                    "SELECT indexname FROM pg_indexes WHERE tablename = 'products'"
                )
            ),
        }


def test_the_notebook_and_the_script_build_the_same_table(
    catalog_db, fake_catalog, load_lab_module, capsys
):
    with connect() as db:
        db.execute("DROP TABLE products")
    run_notebook_load(capsys)
    from_notebook = products_table()
    with connect() as db:
        db.execute("DROP TABLE products")

    run_script(load_lab_module, capsys)

    assert products_table() == from_notebook
    assert len(from_notebook["rows"]) == 30
    assert from_notebook["indexes"] == ["products_pkey", "products_search_vector_gin"]


def no_embedding(monkeypatch):
    monkeypatch.setattr(shared, "embed", lambda text: pytest.fail("embedded a loaded catalog"))


def test_the_script_loads_a_partial_table_and_says_the_lab_1_indexes_are_not_built(
    catalog_db, fake_catalog, load_lab_module, capsys
):
    out = run_script(load_lab_module, capsys)

    summary = SUMMARY.search(out)
    assert summary.groupdict() == {"rows": "30", "new": "6", "updated": "24", "total": "30"}
    assert out.splitlines()[-1] == INDEXES_NOT_BUILT


def test_a_second_run_finds_the_catalog_loaded_and_embeds_nothing(
    catalog_db, fake_catalog, load_lab_module, monkeypatch, capsys
):
    run_script(load_lab_module, capsys)
    table = products_table()
    no_embedding(monkeypatch)

    out = run_script(load_lab_module, capsys)

    assert out == f"{ALREADY_LOADED}\n"
    assert products_table() == table


def test_the_script_after_a_complete_lab_1_keeps_its_indexes_and_lab_4(
    seeded_reader, fake_catalog, load_lab_module, monkeypatch, capsys
):
    run_script(load_lab_module, capsys)
    with connect() as db:
        for statement in LATER_SECTIONS_DDL[:2]:
            db.execute(statement)
    before, table = lab4_state(), products_table()
    no_embedding(monkeypatch)

    out = run_script(load_lab_module, capsys)

    assert out == f"{ALREADY_LOADED}\n"
    assert lab4_state() == before
    assert products_table() == table
    assert table["indexes"] == [
        "products_embedding_halfvec",
        "products_embedding_hnsw",
        "products_pkey",
        "products_search_vector_gin",
    ]


def test_the_script_after_a_partial_lab_1_and_lab_4_drops_the_indexes_and_says_so(
    seeded_reader, fake_catalog, load_lab_module, capsys
):
    with connect() as db:
        db.execute("ALTER TABLE products DROP COLUMN search_vector")
        for statement in LATER_SECTIONS_DDL:
            db.execute(statement)
    before = lab4_state()

    out = run_script(load_lab_module, capsys)

    assert out.splitlines()[-1] == INDEXES_NOT_BUILT
    assert lab4_state() == before
    assert products_table()["indexes"] == ["products_pkey", "products_search_vector_gin"]
    query = fake_catalog["text"][0]
    with connect() as db:
        vector = np.asarray(shared.embed(query), dtype=np.float32)
        assert run_hybrid(db, vector, "Renamed product 0", 5)[0][0] == "P000"


def test_a_loaded_catalog_without_the_full_text_column_gets_only_that_column(
    catalog_db, fake_catalog, load_lab_module, monkeypatch, capsys
):
    run_script(load_lab_module, capsys)
    with connect() as db:
        db.execute("ALTER TABLE products DROP COLUMN search_vector")
        db.execute(LATER_SECTIONS_DDL[0])
    no_embedding(monkeypatch)

    out = run_script(load_lab_module, capsys)

    assert out == (
        f"{ALREADY_LOADED} Added the full-text column that search_products reads.\n"
    )
    table = products_table()
    assert "search_vector" in table["columns"]
    assert table["indexes"] == [
        "products_embedding_hnsw",
        "products_pkey",
        "products_search_vector_gin",
    ]


NOT_LAB_1_TABLE = (
    "products exists but has no embedding column, so it is not the table Lab 1 builds. The "
    "load stopped before it changed anything. Rename or drop that table, then load the catalog "
    "again."
)


def any_products_table() -> tuple[list, list]:
    """Return every row of ``products`` as text, and its index names, whatever its columns."""
    with connect() as db:
        rows = db.execute("SELECT p::text FROM products p ORDER BY 1").fetchall()
        indexes = db.execute(
            "SELECT indexname FROM pg_indexes WHERE tablename = 'products' ORDER BY 1"
        ).fetchall()
    return rows, indexes


def test_a_products_table_without_embeddings_stops_the_script_before_it_embeds(
    catalog_db, load_lab_module, monkeypatch, capsys
):
    with connect() as db:
        db.execute("ALTER TABLE products DROP COLUMN embedding")
    table = any_products_table()
    no_embedding(monkeypatch)

    with pytest.raises(SystemExit) as stop:
        run_script(load_lab_module, capsys)

    assert stop.value.code == 1
    assert capsys.readouterr().out == f"{NOT_LAB_1_TABLE}\n"
    assert any_products_table() == table


def test_the_load_cell_stops_before_it_changes_a_products_table_without_embeddings(
    catalog_db, capsys
):
    with connect() as db:
        db.execute("ALTER TABLE products DROP COLUMN embedding")
        db.execute(shared.SEARCH_INDEX_SQL)
    table = any_products_table()
    catalog, embeddings = synthetic_catalog(5)

    with pytest.raises(shared.NotLab1TableError) as stop:
        run_cell(catalog, embeddings, capsys)

    assert str(stop.value) == NOT_LAB_1_TABLE
    assert any_products_table() == table


def test_the_notebook_stops_before_it_embeds_on_a_products_table_without_embeddings(
    catalog_db, fake_catalog, monkeypatch, capsys
):
    with connect() as db:
        db.execute("ALTER TABLE products DROP COLUMN embedding")
    table = any_products_table()
    embedded = []
    unit = [1.0] + [0.0] * 1023
    monkeypatch.setattr(shared, "embed", lambda text: embedded.append(text) or unit)

    with pytest.raises(shared.NotLab1TableError) as stop:
        run_notebook_load(capsys)

    assert str(stop.value) == NOT_LAB_1_TABLE
    assert embedded == []
    assert any_products_table() == table


def test_a_row_without_an_embedding_makes_the_script_load_again(
    catalog_db, fake_catalog, load_lab_module, capsys
):
    run_script(load_lab_module, capsys)
    with connect() as db:
        db.execute("ALTER TABLE products ALTER COLUMN embedding DROP NOT NULL")
        db.execute("UPDATE products SET embedding = NULL WHERE id = 'P003'")

    out = run_script(load_lab_module, capsys)

    summary = SUMMARY.search(out)
    assert summary.groupdict() == {"rows": "30", "new": "0", "updated": "30", "total": "30"}
    with connect() as db:
        missing = db.execute("SELECT count(*) FROM products WHERE embedding IS NULL").fetchone()
        assert missing[0] == 0


def test_the_script_without_pghost_exits_1_with_the_fix_before_embedding(
    fake_catalog, load_lab_module, monkeypatch, capsys
):
    monkeypatch.delenv("PGHOST", raising=False)
    monkeypatch.setattr(shared, "embed", lambda text: pytest.fail("embedded without a database"))

    with pytest.raises(SystemExit) as stop:
        run_script(load_lab_module, capsys)

    assert stop.value.code == 1
    assert capsys.readouterr().out == (
        "PGHOST is not set, so the database settings are missing. In the terminal that "
        "started this command or app, stop it, run `source ~/.workshop/pg-env.sh`, then start "
        "it again.\n"
    )


def test_the_script_without_a_region_exits_1_with_the_fix_before_connecting(
    load_lab_module, monkeypatch, tmp_path, capsys
):
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    module = load_lab_module(LAB1, "load_products")
    monkeypatch.setattr(module, "checked_connect", lambda: pytest.fail("connected"))

    with pytest.raises(SystemExit) as stop:
        module.main()

    assert stop.value.code == 1
    assert capsys.readouterr().out.startswith("No AWS Region is set")


def test_the_script_stops_with_the_bedrock_fix_before_it_changes_products(
    catalog_db, fake_catalog, load_lab_module, monkeypatch, capsys
):
    def refuse(text):
        raise ClientError(
            {"Error": {"Code": "ServiceQuotaExceededException", "Message": "Quota used up."}},
            "InvokeModel",
        )

    monkeypatch.setattr(shared, "embed", refuse)
    before = products_table()

    with pytest.raises(SystemExit) as stop:
        run_script(load_lab_module, capsys)

    assert stop.value.code == 1
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"Amazon Bedrock in us-west-2 refused the call to {EMBEDDING_MODEL}: a service quota is "
        "used up (ServiceQuotaExceededException: Quota used up). Fix: Wait a minute, then try "
        f"again. If it keeps failing, ask for a higher Amazon Bedrock quota for {EMBEDDING_MODEL} "
        "in the Service Quotas console. The products table was not changed."
    )
    assert products_table() == before


def test_wrong_id_does_not_hide_missing_product_or_trigger_endless_reloads(
    catalog_db, fake_catalog, load_lab_module, monkeypatch, capsys
):
    run_script(load_lab_module, capsys)
    with connect() as db:
        db.execute("UPDATE products SET id = 'extra' WHERE id = 'P003'")

    output = run_script(load_lab_module, capsys)
    expected = {"rows": "30", "new": "1", "updated": "29", "total": "31"}
    assert SUMMARY.search(output).groupdict() == expected
    assert {row[0] for row in products_table()["rows"]} == set(fake_catalog["id"]) | {"extra"}

    no_embedding(monkeypatch)
    assert run_script(load_lab_module, capsys) == f"{ALREADY_LOADED}\n"


def test_script_repairs_a_missing_gin_index_without_embedding_again(
    catalog_db, fake_catalog, load_lab_module, monkeypatch, capsys
):
    run_script(load_lab_module, capsys)
    before = products_table()
    with connect() as db:
        db.execute("DROP INDEX products_search_vector_gin")
    no_embedding(monkeypatch)

    run_script(load_lab_module, capsys)

    assert products_table() == before


def test_a_failed_search_setup_rolls_back_the_entire_script_load(
    catalog_db, fake_catalog, load_lab_module, monkeypatch, capsys
):
    build_later_sections()
    before = products_table()

    def fail_after_ddl(conn):
        shared.add_search_column(conn)
        conn.execute("SELECT 1 / 0")

    loader = load_lab_module(LAB1, "load_products")
    monkeypatch.setattr(loader, "add_search_column", fail_after_ddl)
    with pytest.raises(SystemExit) as failure:
        loader.main()

    assert failure.value.code == 1
    assert "The products table was not changed." in capsys.readouterr().out
    assert products_table() == before


def test_embedding_failure_stops_queuing_the_rest_of_the_catalog(monkeypatch):
    requested = []

    def refused(text):
        requested.append(text)
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(shared, "embed", refused)
    monkeypatch.setattr(shared, "MAX_WORKERS", 2)
    with pytest.raises(RuntimeError, match="model unavailable"):
        shared.embed_all([str(i) for i in range(500)])
    assert 1 <= len(requested) <= 6


def test_filter_example_sorts_the_candidates_returned_by_the_index(catalog_db):
    (source,) = cells_with(("FILTER_SQL =",))
    query = source[source.index("FILTER_SQL ="):source.index("def filtered_count")]
    namespace = {"TOP_K": 10}
    exec(query, namespace)
    with connect() as db:
        db.execute(LATER_SECTIONS_DDL[0])
        db.execute("SET enable_seqscan = off")
        db.execute("SET hnsw.iterative_scan = relaxed_order")
        params = {"vec": synthetic_catalog(1)[1][0], "category": "Books"}
        plan = plan_of(db, namespace["FILTER_SQL"], params)
    assert "Index Scan using products_embedding_hnsw" in plan
    assert "Sort Key:" in plan
    assert plan.index("Sort Key:") < plan.index("Index Scan")
