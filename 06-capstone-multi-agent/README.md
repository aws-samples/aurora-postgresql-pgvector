# Lab 6: Capstone: Multi-Agent Assistant

## Overview

This lab joins Labs 1, 2, 4 and 5 into one assistant. An orchestrator agent reads a question,
decides which of three specialists it needs, calls them, and combines their answers. Each
specialist is a separate agent with its own tools. The orchestrator keeps the conversation in
Valkey, as in Lab 5.

You ask in one chat, for example "Recommend a jigsaw puzzle for an adult, explain how Aurora fails
over, and tell me which category earned the most in 2026". The orchestrator asks the catalog
specialist for the puzzle, the knowledge specialist for failover and the analytics specialist for
the revenue, then answers and cites what each specialist's answer named. A trace under every
answer shows which specialists ran, which tools each of them called, what each answer cites, and
what the turn cost.

```mermaid
flowchart LR
    You([Participant]) --> App["Streamlit app<br/>app.py"]
    App --> Orch["Orchestrator<br/>Claude Sonnet 5.5"]
    Orch <--> Memory[("Conversation memory<br/>Valkey, or this process")]
    Orch -->|ask_catalog| Cat["Catalog specialist<br/>Claude Haiku 5.5"]
    Orch -->|ask_knowledge| Know["Knowledge specialist<br/>Claude Haiku 5.5"]
    Orch -->|ask_analytics| Ana["Analytics specialist<br/>Claude Haiku 5.5"]
    Cat --> T1["search_products<br/>hybrid search on products, Lab 1"]
    Know --> T2["search_documents<br/>PDF chunks in Aurora, Lab 2"]
    Know -.->|only when KB_ID is set| T3["retrieve_from_knowledge_base<br/>Bedrock Knowledge Base, Lab 2"]
    Ana --> T4["run_query, get_table_schema<br/>PostgreSQL MCP server, Lab 4"]
```

## What you will learn

- How to make an agent a tool of another agent.
- How an orchestrator splits a question across specialists and combines their answers with their
  citations.
- How to read a trace of which specialists and tools ran, and what a turn cost.
- How to tell a result that a search returned from a source that an answer cites.
- How an assistant keeps answering when one of its parts is missing.

## Prerequisites

- Lab 1's `products` table, for the catalog specialist. If you skipped Lab 1, run
  `uv run python 01-pgvector-fundamentals/load_products.py` from the repository root.
- The database settings, an AWS Region, and Claude Sonnet 5.5, Claude Haiku 5.5 and Titan Text
  Embeddings V2 in Amazon Bedrock. Serverless models are on by default, and the first call to
  each Claude model subscribes the account to it in AWS Marketplace. In the workshop's Code
  Editor, setup provides all of this. In your own account, follow
  [Set up once](../README.md#set-up-once) in the root README, which names the permissions and
  the payment method that subscription needs.

The other labs are optional. Each specialist works when its lab is done, and says what is missing
when it is not. The other specialists keep working.

| Specialist | Needs | Created by |
|------------|-------|------------|
| `ask_catalog` | The `products` table, embedded | Lab 1 |
| `ask_knowledge` | The `rag.documents` table, and for the Knowledge Base `KB_ID` | Lab 2 |
| `ask_analytics` | `DB_CLUSTER_ARN`, `MCP_READER_SECRET_ARN`, the orders data and the reader role | Lab 4 |
| Valkey memory | `VALKEY_HOST` | Lab 5 |

## Before you start

From the repository root, run:

```bash
uv run python -m workshop_common.check 6
```

Lines for Labs 2, 4 and 5 are optional. When one of them is missing, the line starts with ⚠️ and
gives the fix, and the check still exits with 0. Only a ❌ line, for the database, the Region or
the `products` table, makes it exit with 1. With Labs 1 and 2 done and Labs 4 and 5 not, it
prints:

```text
✅ Database: the settings are loaded and the database answers.
✅ AWS Region: us-west-2.
✅ Lab 1 products table: loaded, with embeddings and the full-text column.
✅ Lab 2 documents in rag.documents (optional): loaded.
✅ Lab 2 Knowledge Base (optional): KB_ID is set.
✅ Lab 4 MCP server settings (optional): DB_CLUSTER_ARN and MCP_READER_SECRET_ARN are set.
⚠️ Lab 4 orders and reader role (optional): the analytics views do not exist, so the orders are not seeded. Fix: Finish Lab 4, task 1: run `uv run python 04-mcp-data-agent/seed_orders.py`, then `uv run python 04-mcp-data-agent/setup_reader.py`.
⚠️ Lab 5 Valkey cache (optional): VALKEY_HOST is not set. Fix: Set it to the cache endpoint from Lab 5, task 1: in the terminal that started this command or app, stop it, run `export VALKEY_HOST=<endpoint>`, then start it again.
Ready for Lab 6. What a ⚠️ line names is optional: Lab 6 runs without it.
```

With every lab done, each line is ✅ and the last line is `Ready for Lab 6.`

## Run it

Run every command from the repository root. In the workshop's Code Editor, terminals load
`~/.workshop/pg-env.sh` for you. The core path takes about 40 minutes. It needs Lab 1, and
step 3 also uses the documents from Lab 2, task 1.

1. **Ask one catalog question (10 minutes).** The command prints the memory in use and the
   answer as the model writes it, then each specialist call with its tool calls and what its
   answer cites, and the turn's cost:

   ```bash
   uv run python 06-capstone-multi-agent/orchestrator.py --session demo \
     "Which robot kits do you sell, and which suits a beginner who wants to learn to code?"
   ```

   Read the trace: one `ask_catalog` call and its `search_products` calls. A `cited:` line
   names a product that the specialist's answer gives by ID. A `retrieved, not cited:` line is
   another product from the top five of a search, which the answer did not use.

   If the memory line says `Memory: Valkey at <endpoint>`, run a follow-up in the same session:

   ```bash
   uv run python 06-capstone-multi-agent/orchestrator.py --session demo "What did I just ask?"
   ```

   It prints `session demo: 2 earlier messages restored` or more, and the orchestrator answers
   from the restored conversation. If the memory line says `Memory: this process only`, each
   command is a new process. The follow-up prints `0 earlier messages restored` and has no
   first question to recall.

2. **Start the chat app (5 minutes):**

   ```bash
   uv run streamlit run 06-capstone-multi-agent/app.py
   ```

   The sidebar says which memory is in use. Each answer lists the specialist calls. Open one to
   see its tool calls, **Cited in the answer**, **Retrieved, not cited** and its answer. The last
   line is the turn's time and the orchestrator's token usage.

3. **Ask a question that needs two specialists (15 minutes).** Ask "Recommend a jigsaw puzzle
   for an adult and explain how Amazon Aurora handles failover." The orchestrator calls
   `ask_catalog` and `ask_knowledge` in the same step, even after the robot kit question in the
   same session. Compare the two calls in the trace, then check that the answer names the
   specialist each fact came from, and that each product or passage it cites is under **Cited
   in the answer** in that specialist's step.

4. **Break a prerequisite on purpose (10 minutes).** Stop the app with Ctrl-C. In the same
   terminal, remove the database host and start the app again:

   ```bash
   unset PGHOST
   uv run streamlit run 06-capstone-multi-agent/app.py
   ```

   Ask the robot kit question again. The `ask_catalog` entry in the trace shows the `error`
   `PGHOST is not set, so the database settings are missing` and its `fix`, and the
   orchestrator relays both. A question about a lab you have not done fails the same way, and
   the orchestrator still answers the parts that other specialists could answer. To restore the
   setting, stop the app, run `source ~/.workshop/pg-env.sh` and start the app again. The app
   starts a new conversation. Ask the robot kit question again: `ask_catalog` shows a
   `search_products` call and cites the kit it recommends. With `orchestrator.py`, retry with a
   new `--session`: the same session restores the failed turn, and the orchestrator can repeat
   the earlier error instead of asking again.

The exit codes of `orchestrator.py` are those of Lab 5's `agent.py`: 2 for a wrong command, 3
when Valkey fails during the question, 4 when the saved conversation cannot be loaded, 130 for
Ctrl-C, and 1, with the fix, when Amazon Bedrock refuses the orchestrator's model call. With no
AWS Region set, it exits with 1 before it starts and prints the one-line fix, like the agents of
Labs 2 to 5.

### Which memory is in use

The sidebar and the first lines of the command-line output say where the conversation is kept:

- `Memory: Valkey at <endpoint>`: Lab 5's `ValkeySessionRepository`. The conversation outlives
  the process: a later `orchestrator.py` run with the same `--session` continues it, until it
  expires 24 hours after the last message. The app starts a new session on every page load,
  so an app conversation continues only from `orchestrator.py`, with the session ID from the
  sidebar as `--session`.
- `Memory: this process only`: Valkey cannot be used, so the conversation is kept only in the
  running app or command, and no later run can continue it. The line gives the reason:
  `VALKEY_HOST` not set, `VALKEY_PORT` not a port number, or Valkey not answering.

Both print "Checking Valkey…" first, because a cache that does not answer at all can take up to
25 seconds to give up. The client tries each address the endpoint resolves to in turn, three on
the test events, and waits up to 5 seconds to connect to each. An address that accepts the
connection and then does not answer adds up to 10 seconds. A cache that answers at first and then
stops can take longer, because after a timeout the client looks up the cache's nodes again and
can retry reading the saved conversation.

Lab 5 stops when Valkey is down, because the memory is what that lab teaches. Lab 6 keeps
going on the process memory, because the memory is one part of an assistant whose specialists
can still answer.

A saved conversation that cannot be loaded is not a reason to fall back. The app shows the error
and "New conversation" starts a new session.

### If something goes wrong

Each message below is what the lab prints. The first eight come from a specialist or the memory
and appear in the trace or the sidebar; the orchestrator relays them.

| What you see | Why | What to do |
|--------------|-----|------------|
| `PGHOST is not set, so the database settings are missing` | The terminal has no database settings | In the terminal that started this command or app, stop it, run `source ~/.workshop/pg-env.sh`, then start it again. |
| `the products table does not exist` (or is empty, has no `search_vector` column, or has rows with no embedding) | Lab 1 did not finish | Run `uv run python 01-pgvector-fundamentals/load_products.py` from the repository root, or run the Lab 1 notebook to the end (Lab 1, task 3). |
| `the products table has no embedding column` | A `products` table that Lab 1 did not build is in the way | It is not the table Lab 1 builds, so the Lab 1 load stops without changing it. Rename or drop that table first. Run `uv run python 01-pgvector-fundamentals/load_products.py` from the repository root, or run the Lab 1 notebook to the end (Lab 1, task 3). |
| `the rag.documents table does not exist` (or is empty) | The documents are not loaded | Load the documents in Lab 2, task 1: run `uv run python 02-agentic-rag/ingest.py` from the repository root. |
| `DB_CLUSTER_ARN and MCP_READER_SECRET_ARN are not set, so the MCP server has no cluster to use.` (or one of them is not set) | The analytics specialist has no cluster or reader secret | The workshop stack creates the cluster and the read-only reader secret, and `workshop-refresh-env` writes their ARNs to ~/.workshop/pg-env.sh. In the terminal that started this command or app, stop it, run `workshop-refresh-env` and `source ~/.workshop/pg-env.sh`, then start it again. |
| `The PostgreSQL MCP server did not start. The server's error line in the terminal, if there is one, gives the reason.` | The server did not answer within 120 seconds, or refused to start | The `fix` lists the causes: an admin secret instead of the `mcp_reader` secret, an unreadable secret, a wrong `DB_CLUSTER_ARN`, or a first start that was still installing packages. Fix the one it names and ask again |
| `Memory: this process only ... VALKEY_HOST is not set. Set it to the cache endpoint from Lab 5, task 1: ...` | No cache is configured | Nothing: the assistant answers on the process memory. To continue a conversation later with `orchestrator.py --session`, finish Lab 5 and export `VALKEY_HOST` |
| `Memory: this process only ... Could not reach Valkey at <endpoint>: <reason>.` | The cache did not answer | Check VALKEY_HOST and VALKEY_PORT, run the lab from a host inside the cache's VPC (the cache has no public endpoint and requires TLS), and check that the cache's security group allows TCP 6379 and 6380 from that host. A new cache can refuse connections for up to four minutes after it reports available. If the check or the app reports a timeout, wait a minute and try again. The assistant works meanwhile, on the process memory. |
| `The answer failed: Amazon Bedrock in <Region> refused the call to global.anthropic.claude-sonnet-5-5: the account's AWS Marketplace subscription to the model is not complete ...` in the app, with the fix. `orchestrator.py` prints the same message without `The answer failed:` and exits with 1 | The first call to Claude started the account's AWS Marketplace subscription, which is still being set up, or it failed because the account has no valid payment method for AWS Marketplace purchases | Wait up to 15 minutes, then ask again. If it still fails, add a valid payment method to the account |
| `The answer failed: Amazon Bedrock in <Region> refused the call to global.anthropic.claude-sonnet-5-5: the AWS identity in use ...` in the app, with the fix. `orchestrator.py` prints the same message without `The answer failed:` and exits with 1 | The IAM role cannot call Claude in your Region, its temporary credentials expired, or it may not make the first call that subscribes the account to the model in AWS Marketplace | Do what the message's fix says. Allow the IAM role to invoke Claude Sonnet 5.5 and Claude Haiku 5.5, or allow the AWS Marketplace subscription permissions it names (or have someone who has them make the first call), then ask again. For expired keys, the fix is: On the workshop box, the instance role supplies the credentials: in the terminal that started this command or app, stop it, run `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE`, then start it again. On your own computer, refresh your AWS credentials, then start it again the same way. |

When Bedrock refuses a call that came after a tool call, Strands may print
`exception=<...> | event loop cycle failed` just before the message; the message is the line to
act on.

A specialist that returns an error does not stop the others: the orchestrator answers the parts
that worked. A SQL error from the analytics database is not a missing prerequisite, so it stays
in that specialist's answer.

### Go further

- **Keep the conversation in Valkey.** The app starts a new session each time the page loads,
  so continue a conversation from the command line. Finish Lab 5, export `VALKEY_HOST`, then ask
  in a new session and follow up in the same one:

  ```bash
  uv run python 06-capstone-multi-agent/orchestrator.py --session kits \
    "Which robot kits do you sell?"
  uv run python 06-capstone-multi-agent/orchestrator.py --session kits "What did I just ask?"
  ```

  Each command is a new process. The second prints `session kits: 2 earlier messages restored`
  or more, and the orchestrator answers from the restored conversation.
- **Add the Knowledge Base.** Export `KB_ID` from Lab 2, task 3. The knowledge
  specialist then searches the Knowledge Base next to the documents in Aurora.
- **Ask for numbers.** With Lab 4 done, ask "Which category earned the most in 2026, and how
  does that compare with 2025?" The analytics specialist writes SQL over the live orders and
  the data lake. Each query that returned rows is a candidate such as
  `query 2: 12 rows, names live + lake views`, and it is cited when the answer shows that
  exact query in a fenced SQL block. Check the filters, dates and quoted values. A different
  string literal or a missing `ORDER BY` can change the result. A citation alone cannot tell
  you whether a number in the answer agrees with the rows.
  The views come from the names in the SQL text, with comments and quoted text left out. They
  hint at the data the query read. Read the SQL to see what produced each figure.
- **Read the citations critically.** A search keeps its best five results as candidates, even
  when fewer answer the question, and a candidate supports nothing until the answer cites it. A
  citation only says where to look. Find a case where a cited product or passage does not
  support the claim next to it.
- **Change a specialist.** Edit its prompt in `specialists.py` and compare the traces.

### On your own machine

You need AWS credentials that can call Titan Text Embeddings V2, Claude Sonnet 5.5 and Claude
Haiku 5.5 in your Region, and the setup of each lab behind the specialists you want to use. Follow
[Set up once](../README.md#set-up-once) in the root README. `env.example` lists every variable.

## How it works

### How agents become tools

A specialist is a Strands `@tool` function. Each call builds a new `Agent` on
Claude Haiku 5.5, gives it only its own tools, asks it the question, and
returns:

```python
{"answer": str, "tool_calls": [{"name", "input", "outcome"}],
 "cited": [str], "candidates": [str]}
```

The specialist does not see the conversation, so the orchestrator writes each question in full.
`candidates` lists what the tools found: the best five results of each search, as
`product <id>: <name>`, `<file>, chunk <n>` or a Knowledge Base document URI, and each SQL
statement that returned rows, as `query <n>: <rows>, names live views` (or `lake views`,
`live + lake views`, `no analytics view`). `<n>` counts the specialist's `run_query` calls in
order, failed and empty ones included, so `query 2` is its second `run_query` call. A failed or
empty query is not a candidate.
`cited` lists the results that the specialist's answer names, from any rank: a product ID, a
file with its chunk number, a document URI, each as a whole name, or the exact SQL of a query in
a fenced block. A citation says where
to look. It does not prove the claim, and the views a query names are a hint about the data it
read, not proof of which rows gave a figure.

The orchestrator runs on Claude Sonnet 5.5, and the specialists run on Claude Haiku 5.5. Both
model IDs are in `workshop_common/pins.py`, and `agent_model()` builds every model. No agent sets
sampling parameters. The orchestrator calls independent specialists in the same step. It cites
what each specialist cites and relays a specialist's error.

When a specialist cannot run because something it needs is missing, it returns the tool's own
`{"error", "fix"}`, whose fix is for the failure that happened. Missing database settings give
the settings fix, which runs `source ~/.workshop/pg-env.sh`. A database that does not answer
gives the connection fix, which says to check that the Aurora cluster is available and to reload
the settings with `workshop-refresh-env`. The Lab 2 ingest fix comes only when the database
answered and `rag.documents` is missing or empty, and the `KB_ID` fix only from the Knowledge
Base. When the analytics MCP server does not start, the cause is not known, so the fix also names
the one cause Lab 4 fixes: the `mcp_reader` role does not exist until Lab 4, task 1 creates it.
The orchestrator tells you what is missing and answers the parts the other specialists could
answer. A SQL error from the analytics specialist's database is not a missing prerequisite, so it
stays in that specialist's answer.

The analytics specialist starts the PostgreSQL MCP server on its first question and keeps it for
the next ones, because starting it takes seconds. The command-line entry point stops it when the
command ends, and Ctrl-C stops it and exits with status 130.

### The trace

The trace comes from the orchestrator's messages and from `AgentResult.metrics`:

- Each `ask_*` call shows the question, the specialist's tool calls with their outcome, what its
  answer cites, its other candidates and its answer. A search that found more than five results
  says so in its outcome, such as `12 results, top 5 kept as candidates`.
- Tool inputs leave out the connection values that the analytics specialist passes to the MCP
  server in every call. In the tool calls and the answers, the database host, the cluster
  endpoint and ARN, and the reader's secret ARN show as `<PGHOST>`, `<db_endpoint>`,
  `<DB_CLUSTER_ARN>` and `<MCP_READER_SECRET_ARN>`. The orchestrator's model and the Valkey
  memory get each result as the trace shows it.
- When a specialist cannot start, or a prerequisite is missing, its error hides the database
  host, the endpoint, its address and the user, and shows the ARNs as they are, so a wrong
  `DB_CLUSTER_ARN` can be read and fixed.
- The turn line shows the time of the orchestrator's event loop cycles, which includes the
  specialists' time, the number of orchestrator model calls, and the orchestrator's input,
  cached and output tokens. The specialists' Haiku tokens are not counted.

Strands' metrics add up across the whole conversation, so the app reads the agent's latest
invocation for the tokens and the last cycles' durations for the time.

### Files

| File | Purpose |
|------|---------|
| `specialists.py` | The three specialist tools: `ask_catalog`, `ask_knowledge` and `ask_analytics` |
| `orchestrator.py` | `build_orchestrator(session_id)`, the memory fallback, the trace helpers and a command-line entry point |
| `app.py` | Streamlit chat with the trace panel |
| `env.example` | The environment variables the lab reads, for use outside the workshop |

The tools and the memory come from the earlier labs and are not copied:
`workshop_common/tools/products.py` (Lab 1), `workshop_common/tools/rag.py` and `kb.py` (Lab 2),
`workshop_common/tools/analytics.py` and `analytics_prompt.py` (Lab 4), and
`workshop_common/valkey_memory.py` and `valkey_connection.py` (Lab 5).

### Tests

```bash
uv run pytest tests/test_capstone.py
```

The tests need no AWS access: the models are scripted, the search tools are stubs and the MCP
server is a stub tool provider. The tests that read a real `products` or `rag.documents` table
need PostgreSQL with pgvector (`PGHOST`) and skip without it.

## Clean up

Stop the app with **Ctrl+C**. With Valkey memory, each conversation's keys expire 24
hours after its last message. The data the specialists read belongs to the earlier labs: see the
Clean up sections of [Lab 2](../02-agentic-rag/README.md#clean-up) and
[Lab 5](../05-valkey-cache-memory/README.md#clean-up) for what to delete before the stack.
