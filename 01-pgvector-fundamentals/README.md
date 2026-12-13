# Lab 1: pgvector Fundamentals

## Overview

A shopper who searches for "a gift for a toddler who loves trucks" wants toy trucks, even when a
product description never uses those words. In this lab you build that kind of search over a
catalog of 10,002 Amazon products in Amazon Aurora PostgreSQL with pgvector.

The lab is one notebook, `pgvector-fundamentals.ipynb`. It embeds every product with Amazon Titan
Text Embeddings V2, stores the vectors in the `products` table, and measures what pgvector does
with them. Each section ends with a printed measurement. Lab 4 and Lab 6 read the `products`
table, and so does the `search_products` agent tool.

## What you will learn

- How to store embeddings in a `vector(1024)` column and find the nearest products by cosine
  distance.
- What an HNSW index trades: recall against latency as `hnsw.ef_search` changes.
- Why a search with a filter can return fewer rows than you asked for, and how
  `hnsw.iterative_scan` fixes it.
- How much smaller a `halfvec` index is, and what it costs in recall.
- How hybrid search fuses a full-text ranking and a vector ranking with reciprocal rank fusion.

## Prerequisites

- Nothing from an earlier lab. This lab creates the data the later labs read.
- The database settings, an AWS Region, and Titan Text Embeddings V2 in Amazon Bedrock, a
  serverless model that is on by default. In the workshop's Code Editor, setup provides them. On
  your own machine, follow [Set up once](../README.md#set-up-once) in the root README.

## Before you start

From the repository root, run:

```bash
uv run python -m workshop_common.check 1
```

When everything is in place, it prints these lines, with your Region on the second:

```text
✅ Database: the settings are loaded and the database answers.
✅ AWS Region: us-west-2.
Ready for Lab 1.
```

A ❌ line names what is missing and the fix. If the database settings are missing, the fix is
"In the terminal that started this command or app, stop it, run `source ~/.workshop/pg-env.sh`,
then start it again." If the database does not answer, the fix begins "On the workshop box,
check that the Aurora cluster is available, and reload the database settings: in the terminal
that started this command or app, stop it, run `workshop-refresh-env`, then start it again. ..."

## Run it

In the workshop:

1. Open `01-pgvector-fundamentals/pgvector-fundamentals.ipynb` in Code Editor and choose the
   kernel named `workshop`. The first cell checks that the kernel runs the repository's `.venv`,
   and tells you how to choose it if not.
2. Run the cells from the top. Embedding the catalog is the longest step.

The notebook installs nothing. The packages come from the locked environment.

On your own machine, after [Set up once](../README.md#set-up-once), open the notebook and choose
the interpreter at `.venv/bin/python` as the kernel. Export the database settings and the Region
in the shell that starts the editor, so the kernel sees them.

### Load the table without the notebook

If you skipped this lab and a later lab needs `products`, run from the repository root:

```bash
uv run python 01-pgvector-fundamentals/load_products.py
```

It embeds the catalog and loads it through the same functions as the notebook, in
`workshop_common/catalog.py`, then adds the full-text column that `search_products` reads.
Embedding takes a few minutes. It ends with two lines:

```text
Loaded 10,002 rows into products in <seconds> s: <new> new, <updated> updated. products now holds 10,002 rows.
The Lab 1 vector indexes are not built: Lab 1, task 2 builds products_embedding_hnsw (notebook section 3), and Lab 1, task 3 builds products_embedding_halfvec (notebook section 5). Until then, a vector search reads every row.
```

A load keeps the table, so Lab 4's views and foreign key stay in place. It removes the HNSW and
`halfvec` indexes if they exist, and searches still work without them.

The load is one transaction. If it fails, the script prints `The load failed: <reason>. The
products table was not changed. Fix the cause, then run this script again.` and exits with 1.
The rows, the indexes and the full-text column stay as they were. The notebook's load cell works
the same way.

When `products` already holds all 10,002 catalog rows with their embeddings, as it does after
the notebook, the script embeds, loads and drops nothing, and prints:

```text
products already holds all 10,002 catalog rows with their embeddings. Nothing was embedded, loaded or dropped.
```

If the full-text column is missing, it adds only that column, and the line ends with
`Added the full-text column that search_products reads.`

A `products` table with no `embedding` column is not the one Lab 1 builds. The script stops
before it embeds anything, changes nothing and exits with 1:

```text
products exists but has no embedding column, so it is not the table Lab 1 builds. The load stopped before it changed anything. Rename or drop that table, then load the catalog again.
```

The notebook stops the same way before it embeds anything: the embed cell of section 1 raises
`NotLab1TableError` with the same message.

## How it works

### What each section builds

| Section | What you build | Measurement printed at the end |
|---------|----------------|--------------------------------|
| 1 | Load `data/amazon.csv` and embed every product with Titan V2 (1024 dimensions, normalized) | Rows, seconds and embeddings per second |
| 2 | `products` table with `embedding vector(1024)` and exact nearest-neighbor search | Exact search latency over 50 queries |
| 3 | HNSW index (`m = 16`, `ef_construction = 64`) and `hnsw.ef_search` of 10, 40 and 100 | recall@10 and p50 and p95 latency for each setting |
| 4 | Search filtered by top-level category, with and without `hnsw.iterative_scan = relaxed_order` | Rows returned out of 10 asked, per category |
| 5 | `halfvec` expression index on `(embedding::halfvec(1024))` | Index sizes from `pg_relation_size` and recall against the `vector` index |
| 6 | Generated `tsvector` column, GIN index and reciprocal rank fusion (k = 60) | Top-1 rate, top-10 rate and MRR on 40 exact-attribute queries |

The recall and latency numbers come from the run itself and shift a little between runs, because
HNSW graph construction is not deterministic. If a run reaches a recall of 1.0 at every
`ef_search`, the notebook says so.

Sections 3 and 5 drop their index first if it exists, then time the build, so the time they print
is always a full build. Section 3 also resets `enable_seqscan` first, so a rerun prints the same
plans. A successful load drops both HNSW indexes and the full-text column, so after one, run
sections 3 to 6 again in order. A failed load keeps them. Section 5 needs section 3 first: it
compares with that index and relies on the `enable_seqscan = off` that section 3 sets for the
session.

### The `search_products` tool

`workshop_common/tools/products.py` offers the section 6 query as a Strands `@tool`:

```python
search_products(query: str, max_results: int = 5, category: str | None = None) -> dict
```

- It embeds the query, ranks the catalog by cosine distance and by full-text rank (50 candidates
  each), and fuses the two rankings with reciprocal rank fusion (k = 60). Exact words such as a
  model number and descriptions by meaning both work. A word or quoted phrase with a leading `-`
  (`toy -plastic`) excludes the products that contain it, from both lists, before each list is
  cut to 50. Only the other words are embedded, because the embedding model does not read `-`
  as "not". A query with only `-` words is embedded as typed.
- `max_results` is clamped to 1 through 20.
- In the same transaction it runs `SET LOCAL hnsw.ef_search = 100`, because HNSW returns at most
  `ef_search` rows (40 by default) and the vector list needs 50. With `category` set or a
  `-` word in the query, it also runs `SET LOCAL hnsw.iterative_scan = relaxed_order`, so a
  filtered search can keep scanning for matches until it reaches the limit or exhausts the
  scan budget. It [sorts the candidates again](https://github.com/pgvector/pgvector#iterative-index-scans)
  by distance before assigning ranks. Fewer matches can still mean fewer rows.
- It returns `{"query", "category", "count", "results"}`. If `category` matches no product,
  `count` is 0 and a `hint` lists the valid categories.
- It returns `{"error", "fix"}` instead when the query is blank, the database settings are
  missing or the database does not answer, or the `products` table is missing, empty, has a
  row without an embedding or has no full-text column. The fix names `load_products.py` and
  Lab 1, or the settings command. A `products` table with no `embedding` column is not the one
  Lab 1 builds, so its fix says to rename or drop that table first.

### The dataset

`data/amazon.csv` is a sample of the
[Amazon Product Dataset 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020)
with 10,002 products. The notebook uses the name, category path, selling price, description,
specification, image and product URL. The top-level category is the first part of the
` | `-separated category path. 830 products have no category and are stored as `Uncategorized`.

### Tests

`tests/test_products.py` runs the tool against a real PostgreSQL with pgvector, and
`tests/test_lab1_load.py` checks that the notebook and `load_products.py` build the same table.
Set `PGHOST`, and `PGSSLMODE=disable` for a local database without TLS, to run them. The test
role needs `CREATEDB`, because one test creates and drops a scratch database.

## Clean up

Keep the `products` table while you work through the workshop. Lab 4 and Lab 6 read it, and
Lab 4's views and a foreign key depend on it. The table lives in the Aurora cluster, so deleting
the stack removes it.
