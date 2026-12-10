# Lab 1: pgvector fundamentals

This lab is one notebook, `pgvector-fundamentals.ipynb`. It loads a 10,002-product Amazon
catalog into Amazon Aurora PostgreSQL, embeds it with Amazon Titan Text Embeddings V2, and
measures what pgvector does with it. Each section ends with a printed measurement.

The notebook creates the `products` table that the later labs and the `search_products` agent
tool read.

## Sections

| Section | What you build | Measurement printed at the end |
|---------|----------------|--------------------------------|
| 1 | Load `data/amazon.csv` and embed every product with Titan V2 (1024 dimensions, normalized) | Rows, seconds and embeddings per second |
| 2 | `products` table with `embedding vector(1024)` and exact nearest-neighbor search | Exact search latency over 50 queries |
| 3 | HNSW index (`m = 16`, `ef_construction = 64`) and `hnsw.ef_search` of 10, 40 and 100 | recall@10 and p50 and p95 latency for each setting |
| 4 | Search filtered by top-level category, with and without `hnsw.iterative_scan = relaxed_order` | Rows returned out of 10 asked, per category |
| 5 | `halfvec` expression index on `(embedding::halfvec(1024))` | Index sizes from `pg_relation_size` and recall against the `vector` index |
| 6 | Generated `tsvector` column, GIN index and reciprocal rank fusion (k = 60) | Top-1 rate, top-10 rate and MRR on 40 exact-attribute queries |

The recall and latency numbers come from the run itself and shift a little between runs,
because HNSW graph construction is not deterministic. If a run reaches a recall of 1.0 at every
`ef_search`, the notebook says so.

## Run it in the workshop

1. Open the notebook in Code Editor and choose the kernel named `workshop`. The first cell
   checks that the kernel runs the repository's `.venv` and tells you how to pick it if not.
2. Run `source ~/.workshop/pg-env.sh` in a terminal before you start the kernel, so the notebook
   sees `PGHOST`, `PGUSER`, `PGPASSWORD` and `PGDATABASE`. Run the cells from the top. Embedding
   the catalog is the longest step.

The notebook installs nothing. The packages come from the locked environment.

## Run it locally

You need Python 3.14.11, [uv](https://docs.astral.sh/uv/) 0.11.21, a PostgreSQL 18 database with
pgvector 0.8 or later, and AWS credentials that can call `amazon.titan-embed-text-v2:0` in your
Region.

Install Python 3.14.11 with the installer from python.org or with `pyenv install 3.14.11`.
A package manager's older 3.14.x, such as Homebrew's, does not satisfy the exact pin, and
uv 0.11.21 cannot download this patch release (`uv python install 3.14.11` fails with "No
download found"). `uv sync --locked` then finds the interpreter through the `.python-version`
file.

Option for a laptop only: if you cannot install 3.14.11, run `export UV_PYTHON=3.14` to make uv
use any 3.14.x interpreter. Results may differ from CI and the hosted environment, which run
3.14.11. `UV_PYTHON` affects every uv project in that shell, so run `unset UV_PYTHON` when you are
done.

```bash
# From the repository root
uv sync --locked
export AWS_REGION=us-west-2
export PGHOST=... PGPORT=5432 PGUSER=... PGPASSWORD=... PGDATABASE=...
```

Open the notebook and choose the interpreter at `.venv/bin/python` as the kernel. Set
`PGSSLMODE=disable` only for a local database without TLS; the default is `require`.

Titan V2 is enabled by default in Amazon Bedrock. If a call fails with an access error, confirm
that your credentials allow `bedrock:InvokeModel` on that model in your Region.

## The `search_products` tool

`workshop_common/tools/products.py` exposes the section 6 query as a Strands `@tool`:

```python
search_products(query: str, max_results: int = 5, category: str | None = None) -> dict
```

- It embeds the query, ranks the catalog by cosine distance and by full-text rank (50
  candidates each), and fuses the two rankings with reciprocal rank fusion (k = 60). Exact
  words such as a model number and descriptions by meaning both work. A word with a leading
  `-` excludes the products that contain it.
- `max_results` is clamped to 1 through 20.
- In the same transaction it runs `SET LOCAL hnsw.ef_search = 100`, because HNSW returns at most
  `ef_search` rows (40 by default) and the vector list needs 50. With `category` set, it also
  runs `SET LOCAL hnsw.iterative_scan = relaxed_order`, so a narrow category still returns the
  number of rows you asked for.
- It returns `{"query", "category", "count", "results"}`. If `category` matches no product,
  `count` is 0 and a `hint` lists the valid categories. If the query is blank, the database
  settings are missing or unreachable, or the `products` table does not exist, it returns
  `{"error", "fix"}`, and the fix names this module or the settings script.

The tests in `tests/test_products.py` run it against a real PostgreSQL with pgvector. Set
`PGHOST` (and `PGSSLMODE=disable` for a local database without TLS) to run them. The test
role needs `CREATEDB`: one test creates and drops a scratch database to check the missing-table
error.

## Dataset

`data/amazon.csv` is a sample of the
[Amazon Product Dataset 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020)
with 10,002 products. The notebook uses the name, category path, selling price, description,
specification, image and product URL. The top-level category is the first part of the
` | `-separated category path; 830 products have no category and are stored as
`Uncategorized`.
