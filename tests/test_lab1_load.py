"""Lab 1's load: the notebook's cells and ``load_products.py`` build the same ``products`` table.

The load must stay re-runnable after Lab 4 seeds views and a foreign key on ``products``.
"""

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
from workshop_common.pins import EMBEDDING_MODEL
from workshop_common.tools.products import run_hybrid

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
VIEWS = ["customers", "order_items", "order_lines", "order_lines_history", "orders", "products"]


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
