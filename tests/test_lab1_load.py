"""The lab 1 load cell must stay re-runnable after lab 4 seeds views and a foreign key on it."""

import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import pytest

from workshop_common.db import connect

LAB = "04-mcp-data-agent"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
NOTEBOOK = (
    Path(__file__).resolve().parent.parent
    / "01-pgvector-fundamentals"
    / "pgvector-fundamentals.ipynb"
)
MARKER = "# load-products:"
LATER_SECTIONS_DDL = (
    "CREATE INDEX products_embedding_hnsw ON products USING hnsw (embedding vector_cosine_ops)",
    "CREATE INDEX products_embedding_halfvec ON products "
    "USING hnsw ((embedding::halfvec(1024)) halfvec_cosine_ops)",
    "ALTER TABLE products ADD COLUMN search_vector tsvector GENERATED ALWAYS AS "
    "(to_tsvector('english', coalesce(product_name, ''))) STORED",
    "CREATE INDEX products_search_vector_gin ON products USING gin (search_vector)",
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
def seeded_reader(catalog_db, load_lab_module, monkeypatch, seed_lab4):
    """Seed lab 4 over the 24 catalog products, with an existing ``mcp_reader`` role."""
    monkeypatch.syspath_prepend(str(LAB_DIR))
    with connect() as admin:
        admin.execute("CREATE ROLE mcp_reader LOGIN")
    seed_lab4(load_lab_module(LAB, "seed_orders"))
    yield
    with connect() as admin:
        admin.execute("DROP OWNED BY mcp_reader")
        admin.execute("DROP ROLE mcp_reader")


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
