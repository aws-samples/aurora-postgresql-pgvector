"""Tests for the search_products tool against a real PostgreSQL with pgvector."""

import json

import numpy as np
import psycopg
import pytest

from workshop_common.db import connect
from workshop_common.tools import products
from workshop_common.tools.products import (
    CANDIDATES,
    RRF_K,
    TEXT_LEG_SQL,
    query_terms,
    run_hybrid,
    search_products,
)

DIMENSIONS = 1024
SCHEMA = "products_test"
NEAR_ROWS = 300
FAR_ROWS = 8
KEYWORD = "zorblax"
EMPTY_DATABASE = "products_empty_test"


def _unit(vector: np.ndarray) -> np.ndarray:
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def _query_vector() -> np.ndarray:
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    vector[0] = 1.0
    return vector


def _fixture_rows() -> list[tuple]:
    """Rows as (id, name, category, description, vector).

    The 300 Toys rows sit closer to the query than the 8 Pet Supplies rows, so a filtered
    search for pets finds nothing among the first ``ef_search`` HNSW candidates.
    """
    rng = np.random.default_rng(22)
    query = _query_vector()
    rows = [("semantic", "Trail runner", "Toys & Games", "comfortable running shoes", query)]
    keyword_vector = _unit(query + 0.01 * rng.standard_normal(DIMENSIONS))
    rows.append(("keyword", "Gadget", "Toys & Games", f"the {KEYWORD} adapter", keyword_vector))
    for i in range(NEAR_ROWS):
        vector = _unit(query + 0.05 * rng.standard_normal(DIMENSIONS))
        rows.append((f"near-{i}", f"Toy {i}", "Toys & Games", f"plastic toy number {i}", vector))
    for i in range(FAR_ROWS):
        vector = _unit(0.3 * query + rng.standard_normal(DIMENSIONS))
        rows.append((f"far-{i}", f"Bowl {i}", "Pet Supplies", f"steel pet bowl {i}", vector))
    return rows


@pytest.fixture
def catalog(conn, monkeypatch):
    """Create a products table in its own schema and point the tool's connection at it.

    Sequential scans are disabled so the planner uses the HNSW index, as it does on the full
    catalog; on 310 rows it would otherwise scan exactly and hide the filtering problem.
    """
    conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    conn.execute(f"CREATE SCHEMA {SCHEMA}")
    conn.execute(f"SET search_path = {SCHEMA}, public")
    conn.execute(
        """
        CREATE TABLE products (
            id text PRIMARY KEY, product_name text NOT NULL, category text NOT NULL,
            price numeric(10, 2), description text, image_url text,
            embedding vector(1024) NOT NULL,
            search_vector tsvector GENERATED ALWAYS AS (
                to_tsvector('english', coalesce(product_name, '') || ' '
                            || coalesce(description, ''))) STORED)
        """
    )
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO products (id, product_name, category, description, embedding) "
            "VALUES (%s, %s, %s, %s, %s)",
            _fixture_rows(),
        )
    conn.execute(
        "CREATE INDEX ON products USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )
    conn.execute("CREATE INDEX ON products USING gin (search_vector)")
    conn.execute("ANALYZE products")
    conn.execute("SET enable_seqscan = off")
    monkeypatch.setenv("PGOPTIONS", f"-c search_path={SCHEMA},public -c enable_seqscan=off")
    monkeypatch.setattr(products, "embed", lambda text: _query_vector().tolist())
    yield conn
    conn.execute("RESET search_path")
    conn.execute("RESET enable_seqscan")
    conn.execute(f"DROP SCHEMA {SCHEMA} CASCADE")


def test_exact_keyword_match_outranks_a_closer_vector_match(catalog):
    result = search_products(KEYWORD, max_results=3)

    ids = [row["id"] for row in result["results"]]
    assert ids[0] == "keyword"
    assert ids[1] == "semantic"


def test_strict_filter_returns_fewer_rows_than_the_fixture_holds(catalog):
    catalog.execute("SET hnsw.iterative_scan = off")
    strict = catalog.execute(
        "SELECT id FROM products WHERE category = 'Pet Supplies' "
        "ORDER BY embedding <=> %s LIMIT 5",
        (_query_vector(),),
    ).fetchall()

    assert len(strict) < 5


def test_category_filter_returns_the_requested_count_beyond_the_first_candidates(catalog):
    result = search_products(KEYWORD, max_results=5, category="Pet Supplies")

    assert result["count"] == 5
    assert {row["category"] for row in result["results"]} == {"Pet Supplies"}


def test_results_are_json_serializable_and_carry_the_documented_fields(catalog):
    result = search_products(KEYWORD, max_results=1)

    json.dumps(result)
    assert set(result["results"][0]) == {
        "id", "product_name", "category", "price", "description", "image_url", "score"}


@pytest.mark.parametrize(("requested", "expected"), [(0, 1), (-5, 1), (1000, 20), (7, 7)])
def test_max_results_is_clamped_between_1_and_20(catalog, requested, expected):
    result = search_products("toy", max_results=requested)

    assert result["count"] == expected


def test_missing_products_table_returns_the_error_dict(conn, monkeypatch):
    conn.execute(f"DROP DATABASE IF EXISTS {EMPTY_DATABASE}")
    conn.execute(f"CREATE DATABASE {EMPTY_DATABASE}")
    try:
        with psycopg.connect(dbname=EMPTY_DATABASE, autocommit=True) as empty:
            empty.execute("CREATE EXTENSION vector")
        monkeypatch.setenv("PGDATABASE", EMPTY_DATABASE)
        monkeypatch.setattr(products, "embed", lambda text: _query_vector().tolist())
        result = search_products("anything")
    finally:
        conn.execute(f"DROP DATABASE {EMPTY_DATABASE}")

    assert "products table" in result["error"]
    assert "Lab 1" in result["fix"]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (
            "ALTER TABLE products DROP COLUMN search_vector",
            "the products table has no search_vector column",
        ),
        ("TRUNCATE products", "the products table is empty"),
    ],
)
def test_a_products_table_search_cannot_use_returns_the_load_command(catalog, change, error):
    catalog.execute(change)

    result = search_products("anything")

    assert result == {"error": error, "fix": products.PRODUCTS_FIX}
    assert "`uv run python 01-pgvector-fundamentals/load_products.py`" in result["fix"]


def test_a_products_table_lab_1_did_not_build_says_to_rename_or_drop_it(catalog):
    catalog.execute("ALTER TABLE products DROP COLUMN embedding")

    result = search_products("anything")

    assert result == {
        "error": "the products table has no embedding column",
        "fix": products.NOT_LAB_1_FIX,
    }
    assert result["fix"] == (
        "It is not the table Lab 1 builds, so the Lab 1 load stops without changing it. "
        f"Rename or drop that table first. {products.PRODUCTS_FIX}"
    )


def test_a_row_without_an_embedding_returns_the_load_command(catalog):
    catalog.execute("ALTER TABLE products ALTER COLUMN embedding DROP NOT NULL")
    catalog.execute(
        "UPDATE products SET embedding = NULL WHERE id = (SELECT min(id) FROM products)"
    )
    rows = catalog.execute("SELECT count(*) FROM products").fetchone()[0]

    result = search_products("anything")

    assert result == {
        "error": f"1 of the {rows} rows in products has no embedding",
        "fix": products.PRODUCTS_FIX,
    }


def test_missing_pghost_returns_the_error_dict_without_calling_bedrock(monkeypatch):
    monkeypatch.delenv("PGHOST", raising=False)

    def fail(text):
        raise AssertionError("embed must not run when the database settings are missing")

    monkeypatch.setattr(products, "embed", fail)
    result = search_products("anything")

    assert "PGHOST" in result["error"]
    assert "pg-env.sh" in result["fix"]


def test_unreachable_database_returns_the_error_dict(monkeypatch):
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", "1")
    monkeypatch.setattr(products, "embed", lambda text: _query_vector().tolist())
    result = search_products("anything")

    assert "database" in result["error"]
    assert "PGHOST" in result["fix"]


def test_connection_opens_after_the_embedding_call(catalog, monkeypatch):
    events = []
    real_connect = products.checked_connect

    def embed_spy(text):
        events.append("embed")
        return _query_vector().tolist()

    def connect_spy():
        events.append("connect")
        return real_connect()

    monkeypatch.setattr(products, "embed", embed_spy)
    monkeypatch.setattr(products, "checked_connect", connect_spy)
    search_products(KEYWORD)

    assert events == ["embed", "connect"]


def test_blank_query_returns_the_error_dict(catalog):
    result = search_products("   ")

    assert "query" in result["error"]
    assert result["fix"]


def test_vector_leg_contributes_every_candidate_from_the_hnsw_index(catalog):
    rows = run_hybrid(catalog, _query_vector(), "nomatchtoken", limit=100)

    assert len(rows) == CANDIDATES


def test_vector_leg_contributes_every_candidate_on_a_fresh_connection(catalog):
    with connect() as fresh:
        rows = run_hybrid(fresh, _query_vector(), "nomatchtoken", limit=100)

    assert len(rows) == CANDIDATES


def test_vector_leg_contributes_every_candidate_inside_a_category(catalog):
    rows = run_hybrid(catalog, _query_vector(), "nomatchtoken", limit=100, category="Toys & Games")

    assert len(rows) == CANDIDATES


def test_default_ef_search_would_cap_the_vector_leg_below_the_candidate_count(catalog):
    plain = catalog.execute(
        "SELECT id FROM products ORDER BY embedding <=> %s LIMIT %s",
        (_query_vector(), CANDIDATES),
    ).fetchall()

    assert len(plain) < CANDIDATES


def test_negated_word_does_not_turn_into_a_match(catalog):
    catalog.execute(
        "INSERT INTO products (id, product_name, category, description, embedding) VALUES "
        "('wood', 'Wooden toy', 'Toys & Games', 'a wooden toy', %(v)s), "
        "('bin', 'Storage bin', 'Toys & Games', 'plastic bin', %(v)s)",
        {"v": _query_vector()},
    )
    positive, negative = query_terms("toy -plastic")
    rows = catalog.execute(
        TEXT_LEG_SQL.format(filter=""),
        {"positive": positive, "negative": negative, "candidates": CANDIDATES},
    ).fetchall()

    assert [row[0] for row in rows] == ["wood"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("toy -plastic", ("toy", "plastic")),
        ('red -"toy car" truck', ("red truck", '"toy car"')),
        ("t-shirt", ("t-shirt", "")),
        ("-plastic", ("", "plastic")),
    ],
)
def test_query_terms_separates_negated_words(query, expected):
    assert query_terms(query) == expected


def test_rrf_score_is_the_sum_of_the_reciprocal_ranks_from_both_lists(catalog):
    result = search_products(KEYWORD, max_results=2)

    by_id = {row["id"]: row["score"] for row in result["results"]}
    assert by_id["keyword"] == round(1 / (RRF_K + 1) + 1 / (RRF_K + 2), 6)
    assert by_id["semantic"] == round(1 / (RRF_K + 1), 6)


def test_unknown_category_returns_no_rows_and_lists_the_valid_categories(catalog):
    result = search_products(KEYWORD, category="Toys and Games")

    assert result["count"] == 0
    assert result["results"] == []
    assert "Toys & Games" in result["hint"]
    assert "Pet Supplies" in result["hint"]
