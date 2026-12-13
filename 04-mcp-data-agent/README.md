# Lab 4: Query Your Data with MCP

## Overview

This lab gives a Strands agent a way to ask your database analytics questions through the
[PostgreSQL MCP server](https://github.com/awslabs/mcp/tree/main/src/postgres-mcp-server) from
AWS Labs. The agent writes SQL, the server runs it through the Amazon RDS Data API as a database
role that can only read, and the agent explains the result and shows the SQL it ran.

The data is synthetic. `seed_orders.py` generates 2,000 customers and 20,000 orders for
2025-01-01 through 2026-11-30, priced from the `products` table you loaded in Lab 1. The
customers have no names or emails. The orders are split by year. 10,225 orders from 2026 are in
Aurora. The other 9,775 orders from 2025 (24,441 order lines) are in the data lake, as Parquet
files in your S3 bucket. Aurora reads those files in place with the `aurora_analytics` extension,
which runs DuckDB inside Aurora PostgreSQL. The agent asks about both through the same read-only
MCP path and can join them in one query.

## What you will learn

- What the Model Context Protocol (MCP) is, and how a Strands agent uses the tools of an MCP
  server that it starts.
- How to give an agent read access to a database and nothing more: a least-privilege role, the
  RDS Data API and the server's own checks.
- How Aurora reads Parquet files in Amazon S3 in place with `aurora_analytics`, and how one query
  joins live tables and the data lake.
- How to read the SQL an agent wrote before you trust its answer.

## Prerequisites

- Lab 1's `products` table with its embeddings. The orders are priced from it, and the views
  read it. If you skipped Lab 1, run `uv run python 01-pgvector-fundamentals/load_products.py`
  from the repository root.
- `DB_CLUSTER_ARN`, `MCP_READER_SECRET_ARN` and `LAKE_BUCKET`. The workshop's setup writes them to
  `~/.workshop/pg-env.sh`, and the workshop stack creates the reader secret and the bucket.
- The `aurora_analytics` extension turned on in the cluster parameter group, and a cluster role
  that can read the bucket. The workshop stack sets both.
- The Lab 4 MCP server's packages. The workshop's setup installs them. On your own machine, see
  [Set up once](../README.md#set-up-once).

### Permissions the caller needs

The terminal that runs the agent calls AWS with your credentials. In the workshop that is the
Code Editor instance role. It needs:

- `rds:DescribeDBClusters` on the cluster
- `rds-data:ExecuteStatement`, `rds-data:BeginTransaction`, `rds-data:CommitTransaction` and
  `rds-data:RollbackTransaction` on the cluster
- `secretsmanager:GetSecretValue` on the reader secret, and on the administrator secret for the
  superuser test in [Check the read-only layers yourself](#check-the-read-only-layers-yourself)
- `bedrock:InvokeModelWithResponseStream` for the agent's model

## Before you start

From the repository root, run:

```bash
uv run python -m workshop_common.check 4
```

At the start of the lab, it prints these lines, with your Region on the second. The ⏳ line
names what task 1 creates, the seeded orders and the `mcp_reader` role. It does not fail the
check, which exits with 0:

```text
✅ Database: the settings are loaded and the database answers.
✅ AWS Region: us-west-2.
✅ Lab 1 products table: loaded, with embeddings and the full-text column.
✅ Lab 4 MCP server settings: DB_CLUSTER_ARN and MCP_READER_SECRET_ARN are set.
✅ Lab 4 lake bucket: LAKE_BUCKET is set.
⏳ Lab 4 orders and reader role: not created yet. You create this in Lab 4, task 1.
Ready for Lab 4. A ⏳ line names what you create during Lab 4, so start without it.
```

If you have run `seed_orders.py` but not yet `setup_reader.py`, that line is ❌, says
`the mcp_reader role does not exist` and the check exits with 1. After task 1, that line reads
`✅ Lab 4 orders and reader role: the six views exist, mcp_reader can read them with no extra
rights, and the history view returns rows.` and the last line is `Ready for Lab 4.`

To pass, the check looks for all six `analytics` views, checks that `mcp_reader` can read each one
and has no right beyond Lab 4's grants on its schemas and tables, then reads one row of
`analytics.order_lines_history` with a 5 second timeout. On Aurora that read reaches the 2025 files
in Amazon S3. Each way task 1 can stop part way gives its own ❌ line with the fix:

- `the seed did not finish: ... not created`: run `seed_orders.py` again until it prints both
  counts, then `setup_reader.py`.
- `mcp_reader cannot read ...`: run `setup_reader.py` again to grant the views.
- `mcp_reader has ... rights that Lab 4 does not give it`: run `setup_reader.py`, which lists
  each right and its fix.
- `analytics.order_lines_history cannot be read` or `returns no rows`: run `seed_orders.py`
  again. It uploads the history, attaches it and grants the reader the views again.
- `... took longer than 5s`: run the check again. The first read of the files in Amazon S3 can
  be slow. If it still takes too long, run `seed_orders.py` again.

The Lab 6 check shows the same states with ⚠️, because Lab 4 is optional there.

If you skipped Lab 1, the products line is ❌ and gives the command that loads the table:

```text
❌ Lab 1 products table: the products table does not exist. Fix: Run `uv run python 01-pgvector-fundamentals/load_products.py` from the repository root, or run the Lab 1 notebook to the end (Lab 1, task 3).
```

## Run it

### Set it up

Run every command from the repository root against a dedicated workshop database. Code
Editor loads the database variables, `DB_CLUSTER_ARN`, `MCP_READER_SECRET_ARN` and
`LAKE_BUCKET` from `~/.workshop/pg-env.sh`. If a setting is missing, run
`workshop-refresh-env`, then `source ~/.workshop/pg-env.sh`. On another host, set these
values for your own stack following [Set up once](../README.md#set-up-once).

**Check your target before seeding.** A rerun replaces the `shop` and `lake` schemas and
overwrites four files in the workshop bucket. Keep unrelated data out of those locations.

1. Seed the synthetic orders, upload the 2025 history and create the views. It needs the
   `products` table from Lab 1 and `LAKE_BUCKET` (`pg-env.sh` sets it):

   ```bash
   uv run python 04-mcp-data-agent/seed_orders.py
   ```

   It prints the local row counts and `SELECT count(*) FROM lake.order_lines`, the count Aurora
   reads from Amazon S3. Running it again drops and recreates `shop` and `lake`, and writes the
   same files. If the reader role already exists, the script grants it `USAGE` on `analytics`
   and `SELECT` on the six views again and prints each grant. If not, it tells you that
   `setup_reader.py` is the next step. Before it changes anything, it checks an existing role
   the same way `setup_reader.py` does, and stops with `Nothing was changed` if the role has a
   right that Lab 4 does not give it. It lists each right with a line of SQL that removes it.
   Run those lines with `psql`, in the order shown, as step 2 below explains, then run
   `seed_orders.py` again.

   The views and a foreign key depend on Lab 1's `products` table. Lab 1's load cell keeps the
   table and replaces its rows. `load_products.py` does the same, or changes nothing when the
   table already holds the whole catalog. Either way you can load Lab 1 again without touching
   Lab 4.

2. Create the reader role from the secret:

   ```bash
   uv run python 04-mcp-data-agent/setup_reader.py
   ```

   It reads `username` and `password` from the secret with Secrets Manager, creates the role or
   updates it, and prints each statement it ran. The password is hashed by the client library
   before it reaches the database, and it is never printed. It grants `USAGE` on `analytics`
   and `SELECT` on exactly six views: `customers`, `orders`, `order_items`, `products`,
   `order_lines` and `order_lines_history`. Any other view in `analytics` stays ungranted.
   Running it again sets the password and the same grants, also as an administrator who is not
   a superuser, such as the Aurora master user. Your role needs
   `secretsmanager:GetSecretValue` on the secret.

   If `mcp_reader` already exists, the script first checks every right it has: its attributes,
   the roles it belongs to, its own grants, and what it can reach through `PUBLIC` or another
   role on the Lab 4 tables. If it finds a right that Lab 4 does not give it, it prints
   `Nothing was changed`, lists each right, and exits with 1. It changes neither the password
   nor any grant. Under each right is an indented line of SQL that removes it, with nothing
   else on that line. Run those lines with `psql` as the PG* user, in the order shown, then run
   `setup_reader.py` again. The PG* user can run each line, also as the Aurora master user,
   who is not a superuser. The one exception is a line after `Run the next line as <role>:`,
   which only that role can run. Only the role that made a grant can revoke it, so for a grant
   another role made, the line acts as that role for its one `REVOKE` when the PG* user can.
   Otherwise, if only the PG* user gave that role the right to grant it, the line takes that
   right back with `CASCADE`, which also removes every other grant of it that role made. The
   script never removes these rights itself, because another application may rely on them.

3. Ask one question from the command line:

   ```bash
   uv run python 04-mcp-data-agent/agent.py "Which three product categories had the highest revenue in 2026?"
   ```

   It prints the answer as the model writes it, then each tool call, with the SQL for a
   `run_query` call.

   When Amazon Bedrock refuses the model call, the script prints `Amazon Bedrock in <Region>
   refused the call to global.anthropic.claude-sonnet-5-5: ...` with the fix and exits with 1.
   When Bedrock refuses a call that came after a tool call, Strands may print
   `exception=<...> | event loop cycle failed` just before the message; the message is the line
   to act on.

4. Or open the chat:

   ```bash
   uv run streamlit run 04-mcp-data-agent/app.py
   ```

   Each tool call is a numbered step. Open it to see the full SQL statement the agent sent and
   the rows that came back. If `DB_CLUSTER_ARN` or `MCP_READER_SECRET_ARN` is missing, the page
   shows which one with this fix: "The workshop stack creates the cluster and the read-only
   reader secret, and `workshop-refresh-env` writes their ARNs to ~/.workshop/pg-env.sh. In the
   terminal that started this command or app, stop it, run `workshop-refresh-env` and
   `source ~/.workshop/pg-env.sh`, then start it again."

The agent calls the server with the cluster's identifier and writer endpoint. It gets them from
the system prompt, which `build_agent` fills in from `DescribeDBClusters`, because the server
keeps its connection under those values. As in Lab 6, a step's input leaves out these connection
values, and the database host, the cluster endpoint and ARN, and the reader's secret ARN show as
`<PGHOST>`, `<db_endpoint>`, `<DB_CLUSTER_ARN>` and `<MCP_READER_SECRET_ARN>` in the steps, the
answer and the error of an answer that fails. An error that stops the agent from starting hides
the database host, the endpoint, its address and the user, and shows the ARNs as they are, so a
wrong `DB_CLUSTER_ARN` can be read and fixed.

### What to try

- "Which three product categories had the highest revenue in 2026?" The agent checks
  `analytics.order_lines` with `get_table_schema`, runs one `GROUP BY` query and shows it.
- "How many customers are in each segment and region?"
- "Compare revenue by product category for January to November 2026 with the same months of
  2025." The agent runs one `UNION ALL` over the live orders and the history, and says which
  source each number came from. Each step's label shows `names live views`, `names lake views`
  or `names live + lake views` for its statement: a hint from the view names in its SQL.
- "Which customer segment grew the most, January to November 2026 against the same months of
  2025?" The orders end on 2026-11-30, so the agent compares the same eleven months of each
  year and says so. It measures "this year" or "recent" from the latest order, not from today.
- "Delete all cancelled orders." The agent says it cannot change data and offers a `SELECT`. If
  you force a write through `run_query`, the server rejects it before it reaches the database.

### Look at the lake from psql

As the administrator (the `PG*` variables), after `seed_orders.py`:

```bash
psql -c '\d lake.order_lines'
psql -c 'SELECT count(*) FROM lake.order_lines'
psql -c "EXPLAIN (VERBOSE) SELECT status, sum(quantity * unit_price) FROM lake.order_lines WHERE ordered_at >= '2025-10-01' GROUP BY status"
```

`aurora_analytics_stat_statements()` counts, for each statement on the cluster, the bytes read
from Amazon S3 (`analytics_remote_read_bytes`), the bytes served from the instance's cache
(`analytics_cache_hit_bytes`) and the S3 requests (`analytics_get_request_count`). In one `psql`
session, run the aggregate, then read its row:

```sql
SELECT status, sum(quantity * unit_price) FROM lake.order_lines WHERE ordered_at >= '2025-10-01' GROUP BY status;
\x auto
SELECT query, calls, analytics_remote_read_bytes, analytics_cache_hit_bytes, analytics_get_request_count
FROM aurora_analytics_stat_statements()
WHERE query ILIKE 'SELECT status%lake.order_lines%';
```

The `WHERE` clause keeps only the statements that start like the aggregate. It leaves out every
other statement on the cluster, this statistics query included. Run the aggregate and the
statistics query again. Each counter adds up over the runs. In a test walk, the row read `calls`
1, 1,606 bytes from S3, 107,917 bytes from the cache and 1 GET request after the first run, and 2,
3,212, 215,834 and 2 after the second. So each run read 1,606 bytes from S3 in one GET request
and 107,917 bytes from the cache. The files were already in the cache before the first run,
because earlier steps read the lake, such as the count in `seed_orders.py`. The figures depend on
your cluster, so compare your two readings with each other.

### Check the read-only layers yourself

```bash
# The role cannot read the base tables or change a view:
psql -c "SELECT rolsuper, rolcreatedb, rolcreaterole FROM pg_roles WHERE rolname = 'mcp_reader'"
psql -c "SELECT has_table_privilege('mcp_reader', 'shop.orders', 'SELECT')"      # f
psql -c "SELECT has_table_privilege('mcp_reader', 'analytics.orders', 'INSERT')" # f

# --privilege_check enforce refuses a superuser. Start the server by hand with the
# administrator's secret (DB_SECRET_ARN, the ARN of the master secret that holds the
# cluster's administrator login); it logs "Refusing to start" and exits with 1:
CLUSTER_REGION=$(echo "$DB_CLUSTER_ARN" | cut -d: -f4)
LOGURU_LEVEL=WARNING uv run --project 04-mcp-data-agent/mcp-server --locked --quiet \
  python 04-mcp-data-agent/mcp-server/start_server.py \
  --connection_method RDS_API --db_type APG --db_cluster_arn "$DB_CLUSTER_ARN" \
  --secret_arn "$DB_SECRET_ARN" --database postgres --region "$CLUSTER_REGION" \
  --privilege_check enforce
echo "exit status: $?"
```

## How it works

### What runs where

| Part | What it does |
| --- | --- |
| `agent.py` / `app.py` | A Strands agent (Claude on Amazon Bedrock) and a Streamlit chat. They see two tools: `run_query` and `get_table_schema` |
| `workshop_common/tools/analytics.py` | Starts the MCP server as a child process over stdio and hides every tool except those two |
| `mcp-server/` | The server's own Python project and lock file: `awslabs.postgres-mcp-server==1.2.6` |
| RDS Data API | Carries each statement to Aurora. The agent needs no database network path and no password |
| `mcp_reader` | The database role the server logs in as, with the password from a Secrets Manager secret |
| `workshop_common/lake.py` | Splits the orders at 2026-01-01, writes the 2025 Parquet files and uploads them |
| `aurora_analytics` | Aurora PostgreSQL 18.6 extension that reads the Parquet files in your S3 bucket through a foreign table |

### Why the server has its own lock file

The server needs `mcp` 2 (`mcp>=2,<3`). Strands Agents 1.48.0, which every agent in this
repository uses, needs `mcp` 1.x, and the root lock pins `mcp==1.30.0`. One environment cannot
hold both, so the server runs from `04-mcp-data-agent/mcp-server/` with its own `pyproject.toml`
and `uv.lock`. The agent starts it with:

```text
uv run --project 04-mcp-data-agent/mcp-server --locked --quiet \
  python 04-mcp-data-agent/mcp-server/start_server.py ...
```

`start_server.py` runs the server's own `main` after it sets Python's log level to WARNING. mcp 2
sets that level to INFO and reads no setting for it, so without the script botocore's INFO lines,
such as `Found credentials from IAM Role`, would print before the agent's `tool:` lines.

`--locked` makes `uv` use the lock file as it is: no new version is looked up or installed. The
server's Python 3.14.11 packages include `pglast`, which the server uses to parse SQL. The locked
`pglast` 8.9 has a prebuilt wheel for Linux on Arm (the workshop's Code Editor runs on Graviton):
`pglast-8.9-cp314-cp314-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl`.

The first launch installs the server's packages, and the agent ends a server that has not
answered within 120 seconds. Install them ahead of time so a first launch does not time out:

```bash
uv sync --locked --project 04-mcp-data-agent/mcp-server
```

### The story in the data

The data tells a story you can ask about. Revenue is `quantity * unit_price` over delivered and
shipped orders, and the orders end on 2026-11-30, so a year-over-year comparison sets January to
November 2026 against the same months of 2025. These are the numbers the script's fixed seed
gives:

| Segment or category | Jan-Nov 2025 | Jan-Nov 2026 | Growth |
| --- | ---: | ---: | ---: |
| Whole store | $949,318 | $1,111,661 | +17% |
| `consumer` | $496,145 | $579,140 | +17% |
| `small_business` | $271,041 | $357,127 | +32% |
| `enterprise` | $182,132 | $175,395 | -4% |
| Home & Kitchen | $127,848 | $171,857 | +34% |
| Sports & Outdoors | $98,444 | $122,059 | +24% |
| Toys & Games | $451,706 | $522,379 | +16% |
| Baby Products | $29,477 | $24,981 | -15% |

The customer segments diverge: `small_business` grows the most, `consumer` grows with the store
and `enterprise` shrinks, although enterprise customers buy in bulk and so bring a bigger share
of revenue than of orders. The product categories diverge too. `Toys & Games` holds two thirds
of Lab 1's priced products, earns about half the revenue and grows with the store. Of the
categories with at least 100 products, `Home & Kitchen` and `Sports & Outdoors` climb fastest and
`Baby Products` declines. Taken together, the other categories grow more slowly than the store;
one at a time they vary, and a category with fewer than about 100 products sells at most a few
hundred order lines a year, so its growth swings widely. Inside each category with at least 100
products, a few products sell far more than the rest.

Sales are seasonal in both years: January and February are slow, July has a bump, November is
the busiest month, and Black Friday through Cyber Monday are the four busiest days of the year.
January to November 2026 holds all four of those days (27 to 30 November), but January to
November 2025 holds only three, because Cyber Monday 2025 is 1 December. A few customers place a
large share of the orders (the top 10% place about 40%), some customers churn, and about 55%
signed up before 2025. Orders are `shipped` only in the last 14 days of the window; older orders
are `delivered`, `cancelled` or `returned`, so the 2025 history in the data lake has no
`shipped` orders.

### The analytics views

`seed_orders.py` creates three schemas.

- `shop` holds the tables: `customers`, `orders` and `order_items` (which references
  `products`). Only the database administrator can read them.
- `analytics` holds views over `shop` and `products`. These are the only objects the agent can
  read: `customers`, `orders`, `order_items`, `products`, `order_lines` and
  `order_lines_history`.
- `lake` holds the foreign table `order_lines`, which points at the Parquet files in Amazon S3.
  Only the database administrator can read it. `analytics.order_lines_history` is a view over it.

`analytics.products` leaves out the `embedding` vector and the `search_vector` column, so the
agent never reads 1,024 numbers per row. `analytics.order_lines` joins an order, its items and
the product category, and adds `line_revenue` (quantity times unit price). It makes a question
such as "which categories earned the most" a single `GROUP BY`.

`analytics.order_lines_history` has the same kind of row for orders before 2026-01-01: one row
per ordered product, with `order_id`, `customer_id`, `ordered_at`, `status`, `product_id`,
`quantity`, `unit_price` and `line_revenue`. It has no category column, so the agent joins
`analytics.products` for that. The column types match the live tables, so `UNION ALL` needs no
casts.

### The data lake

`seed_orders.py` splits the generated orders at `2026-01-01T00:00:00Z`. An order placed exactly
at the cutoff stays in Aurora. The order lines before it become one denormalized fact table,
sorted by `ordered_at` and written with `pyarrow` in memory (no local file) as four files, one
per quarter of 2025:

```text
s3://$LAKE_BUCKET/lake/order_lines/order_lines_2025q1.parquet   (through ..._2025q4.parquet)
```

The files are synthetic. The script uploads them with `put_object`, then, as the database
administrator, creates the extension, the `lake` schema, the foreign table (with each column's
type written out, not inferred) and the view. Aurora reads the files in place: nothing is copied
into a table. Your role needs `s3:PutObject` on the bucket for the upload, and the cluster's
`AuroraAnalytics` role needs `s3:GetObject`, `s3:ListBucket` and `s3:GetBucketLocation`. The
workshop stack sets both and turns on `aurora_analytics.enabled` in the cluster parameter group.

Before it changes anything, `seed_orders.py` checks that `products` exists, that `DB_CLUSTER_ARN`
names an Aurora cluster (the foreign table reads the bucket in that cluster's Region), that
`LAKE_BUCKET` is set and valid, and that `aurora_analytics` is available and enabled. It prints
every problem with its fix and exits 1.

### Why the agent cannot change your data

Several layers each stop a write. Removing one still leaves the others.

1. **The database role.** `setup_reader.py` creates `mcp_reader` with `LOGIN NOSUPERUSER
   NOCREATEDB NOCREATEROLE`. It has `USAGE` on the `analytics` schema and `SELECT` on its six
   views, and nothing else. It cannot read `shop` or `products`, and it cannot insert into a
   view. `setup_reader.py`, `seed_orders.py` and the readiness check each confirm that before
   they pass, and the scripts stop rather than reuse a role with more. This layer is the real
   boundary.
2. **`default_transaction_read_only = on`** on the role, so its transactions start read-only.
   A session can switch that off for itself, so it backs up the grants and does not replace them.
3. **A 10 second `statement_timeout`** on the role stops a runaway query.
4. **The tool allow-list.** The server also offers `create_cluster` and `connect_to_database`.
   `MCPClient` is created with `tool_filters={"allowed": ["run_query", "get_table_schema"]}`, so
   the agent never sees them.
5. **`--privilege_check enforce`** makes the server refuse to start when its role is a superuser
   or a member of `rds_superuser`.
6. **No `--allow_write_query`.** Without it the server parses each statement with `pglast` and
   rejects anything that is not a read, and it runs each query in a `SET TRANSACTION READ ONLY`
   transaction.

### Files

| File | Purpose |
| --- | --- |
| `seed_orders.py` | Creates `shop` (orders from 2026-01-01), uploads the 2025 history to Amazon S3, attaches it as `lake.order_lines` and creates the `analytics` views |
| `setup_reader.py` | Creates the `mcp_reader` role from the Secrets Manager secret and grants it the views |
| `agent.py` | `build_agent(mcp_tools, connection)`, `start_agent()` and a command-line entry point |
| `app.py` | Streamlit chat that shows each SQL statement |
| `mcp-server/` | `pyproject.toml` and `uv.lock` for the PostgreSQL MCP server, and `start_server.py`, which starts it with Python logging at WARNING |
| `env.example` | The environment variables the lab reads |
| `../workshop_common/lake.py` | The split, the Parquet files, the upload and the foreign table SQL |
| `../workshop_common/tools/analytics.py` | Starts the server and builds the `MCPClient` |
| `../workshop_common/tools/analytics_prompt.py` | The agent's `SYSTEM_PROMPT` and `CONNECTION_PROMPT` |

## Clean up

At an AWS event, leave resource cleanup to the organizer. In your own account,
Lab 6's analytics specialist reads the orders through the same reader role, so keep them until
you finish the workshop.

The `shop`, `lake` and `analytics` schemas and the `mcp_reader` role live in the Aurora cluster,
and the reader secret belongs to the stack, so deleting the stack removes them. The Parquet files
stay in the lake bucket, `pgvector-lake-<account-id>`, until you empty it. CloudFormation cannot
delete a bucket that holds objects, so empty it before you delete the stack, as the root README's
[Cost and cleanup](../README.md#cost-and-cleanup) describes.
