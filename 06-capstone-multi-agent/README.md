# Lab 6: Capstone: Multi-Agent Assistant

This lab joins labs 1, 2, 4 and 5 into one assistant. An orchestrator agent reads a question,
decides which of three specialists it needs, calls them, and combines their answers. Each
specialist is a separate agent with its own tools. The orchestrator keeps the conversation in
Valkey, as in Lab 5. The core path takes about 40 minutes; "Go further" is optional.

You ask in one chat, for example "Recommend a keyboard, explain how Aurora fails over, and tell
me which category earned the most in 2026". The orchestrator asks the catalog specialist for the
keyboard, the knowledge specialist for failover and the analytics specialist for the revenue,
then answers with the sources of each part. A trace under every answer shows which specialists
ran, which tools each of them called, and what the turn cost.

```mermaid
flowchart LR
    You([Participant]) --> App["Streamlit app<br/>app.py"]
    App --> Orch["Orchestrator<br/>Claude Sonnet 5.5"]
    Orch <--> Memory[("Conversation memory<br/>Valkey, or this process")]
    Orch -->|ask_catalog| Cat["Catalog specialist<br/>Claude Haiku 5.5"]
    Orch -->|ask_knowledge| Know["Knowledge specialist<br/>Claude Haiku 5.5"]
    Orch -->|ask_analytics| Ana["Analytics specialist<br/>Claude Haiku 5.5"]
    Cat --> T1["search_products<br/>hybrid search on products (lab 1)"]
    Know --> T2["search_documents<br/>PDF chunks in Aurora (lab 2)"]
    Know -.->|only when KB_ID is set| T3["retrieve_from_knowledge_base<br/>Bedrock Knowledge Base (lab 2)"]
    Ana --> T4["run_query, get_table_schema<br/>PostgreSQL MCP server (lab 4)"]
```

## Files

| File | Purpose |
|------|---------|
| `specialists.py` | The three specialist tools: `ask_catalog`, `ask_knowledge` and `ask_analytics` |
| `orchestrator.py` | `build_orchestrator(session_id)`, the memory fallback, the trace helpers and a command-line entry point |
| `app.py` | Streamlit chat with the trace panel |
| `env.example` | The environment variables the lab reads |

The tools and the memory come from the earlier labs and are not copied:
`workshop_common/tools/products.py` (lab 1), `workshop_common/tools/rag.py` and `kb.py` (lab 2),
`workshop_common/tools/analytics.py` and `analytics_prompt.py` (lab 4), and
`workshop_common/valkey_memory.py` and `valkey_connection.py` (lab 5).

## What you need from the earlier labs

Each specialist works when its lab is done, and says what is missing when it is not. The other
specialists keep working.

| Specialist | Needs | Created by |
|------------|-------|------------|
| `ask_catalog` | The `products` table, embedded | Lab 1 |
| `ask_knowledge` | The `rag.documents` table, and for the Knowledge Base `KB_ID` | Lab 2 |
| `ask_analytics` | `DB_CLUSTER_ARN`, `MCP_READER_SECRET_ARN`, the orders data and the reader role | Lab 4 |
| Valkey memory | `VALKEY_HOST` | Lab 5 |

## How agents become tools

A specialist is a Strands `@tool` function. Each call builds a new `Agent` on
Claude Haiku 5.5, gives it only its own tools, asks it the question, and
returns:

```python
{"answer": str, "tool_calls": [{"name", "input", "outcome"}], "sources": [str]}
```

The specialist does not see the conversation, so the orchestrator writes each question in full.
`sources` lists the best five results of each search, as `product <id>: <name>`,
`<file>, chunk <n>`, a Knowledge Base document URI, or `analytics: live`, `lake` or
`live + lake`.

The orchestrator runs on Claude Sonnet 5.5 through `agent_model()`. The model IDs live in one
place, `workshop_common/pins.py`. No sampling parameters are set for any of the agents. It calls independent specialists in the same
step, cites each specialist's sources, and relays a specialist's error.

When a specialist cannot run because something it needs is missing, it returns the tool's own
`{"error", "fix"}` with the lab that creates the prerequisite added. The orchestrator tells you
what is missing and answers the parts the other specialists could answer. A SQL error from the
analytics specialist's database is not a missing prerequisite, so it stays in that specialist's
answer.

The analytics specialist starts the PostgreSQL MCP server on its first question and keeps it for
the next ones, because starting it takes seconds. The command-line entry point stops it when the
command ends, and Ctrl-C stops it and exits with status 130.

## Run it in the workshop

Run every command from the repository root, in a terminal where you have run
`source ~/.workshop/pg-env.sh`. The core path takes about 40 minutes and needs Labs 1 and 2 done:

1. **Ask one catalog question (10 minutes).** The command prints the memory in use, each
   specialist call with its tool calls and sources, the turn's cost and the answer:

   ```bash
   uv run python 06-capstone-multi-agent/orchestrator.py --session demo \
     "Which keyboards do you sell, and which suits someone who types a lot?"
   ```

   Read the trace: one `ask_catalog` call, its `search_products` calls, and the products it
   found as sources. Run it again with the same `--session` and the orchestrator remembers the
   first question.

2. **Start the chat app (5 minutes):**

   ```bash
   uv run streamlit run 06-capstone-multi-agent/app.py
   ```

   The sidebar says which memory is in use. Each answer lists the specialist calls. Open one to
   see its tool calls, its sources and its answer. The last line is the turn's time and the
   orchestrator's token usage.

3. **Ask a question that needs two specialists (15 minutes).** Ask "Recommend a keyboard and
   explain how Amazon Aurora handles failover." The orchestrator calls `ask_catalog` and
   `ask_knowledge` in the same step. Compare the two calls in the trace, then check that the
   answer names the specialist each fact came from and cites its sources.

4. **Break a prerequisite on purpose (10 minutes).** Start the app from a terminal where you
   have not run `source ~/.workshop/pg-env.sh`, or ask a question about a lab you have not done,
   and ask the same question again. The specialist's `error` and `fix` appear in its trace
   entry, and the orchestrator tells you what to do and answers the rest. See "If something goes
   wrong" for the messages.

The exit codes of `orchestrator.py` are those of Lab 5's `agent.py`: 2 for a wrong command, 3
when Valkey fails during the question, 4 when the saved conversation cannot be loaded, 130 for
Ctrl-C.

## Which memory is in use

The sidebar and the first lines of the command-line output say where the conversation is kept:

- `Memory: Valkey at <endpoint>`: Lab 5's `ValkeySessionRepository`. The conversation survives
  a restart and expires 24 hours after the last message.
- `Memory: this process only`: Valkey cannot be used, so the conversation lives in the running
  app and is lost when it restarts. The line gives the reason: `VALKEY_HOST` not set,
  `VALKEY_PORT` not a port number, or Valkey not answering.

Both print "Checking Valkey…" first, because an unreachable cache can take up to five seconds to
give up.

Lab 5 stops when Valkey is down, because the memory is what that lab teaches. Lab 6 keeps
going on the process memory, because the memory is one part of an assistant whose specialists
can still answer.

A saved conversation that cannot be loaded is not a reason to fall back. The app shows the error
and "New conversation" starts a new session.

## The trace

The trace comes from the orchestrator's messages and from `AgentResult.metrics`:

- Each `ask_*` call shows the question, the specialist's tool calls with their outcome, its
  sources and its answer.
- The turn line shows the time of the orchestrator's event loop cycles, which includes the
  specialists' time, the number of orchestrator model calls, and the orchestrator's input,
  cached and output tokens. The specialists' Haiku tokens are not counted.

Strands' metrics add up across the whole conversation, so the app reads the agent's latest
invocation for the tokens and the last cycles' durations for the time.

## If something goes wrong

Each message below is what the lab prints. The first six come from a specialist or the memory
and appear in the trace or the sidebar; the orchestrator relays them.

| What you see | Why | What to do |
|--------------|-----|------------|
| `PGHOST is not set, so the database settings are missing` | The terminal has no database settings | Run `source ~/.workshop/pg-env.sh` in the terminal that starts this agent. Then start the app again |
| `the rag.documents table does not exist` | The documents are not loaded | Load the documents in Lab 2, task 1: run `uv run python 02-agentic-rag/ingest.py` from the repository root. |
| `DB_CLUSTER_ARN and MCP_READER_SECRET_ARN not set, so the MCP server has no cluster to use.` (or just one of them) | The analytics specialist has no cluster or reader secret | Finish Lab 4, task 1. The workshop stack creates the secret; run `workshop-refresh-env`, then `source ~/.workshop/pg-env.sh` |
| `The PostgreSQL MCP server did not start. The server's error line in the terminal, if there is one, gives the reason.` | The server did not answer within 120 seconds, or refused to start | The `fix` lists the causes: an admin secret instead of the `mcp_reader` secret, an unreadable secret, a wrong `DB_CLUSTER_ARN`, or a first start that was still installing packages. Fix the one it names and ask again |
| `Memory: this process only ... VALKEY_HOST is not set. Set it to the cache endpoint from Lab 5, step 'Create the cache', for example: export VALKEY_HOST=<endpoint>.` | No cache is configured | Nothing, if you do not need the conversation to survive a restart. Otherwise finish Lab 5 and export `VALKEY_HOST` |
| `Memory: this process only ... Could not reach Valkey at <endpoint>: <reason>.` | The cache did not answer | Check `VALKEY_HOST` and `VALKEY_PORT`, run the lab from a host inside the cache's VPC, and check the security group allows TCP 6379 and 6380. The assistant works meanwhile, on the process memory |
| `The answer failed: An error occurred (AccessDeniedException) ...` | Your credentials cannot call a model in `AWS_REGION` | Enable access to Claude Sonnet 5.5, Claude Haiku 5.5 and Titan Text Embeddings V2 in that Region, check your credentials, and ask again |

A specialist that returns an error does not stop the others: the orchestrator answers the parts
that worked. A SQL error from the analytics database is not a missing prerequisite, so it stays
in that specialist's answer.

## Go further

- **Keep the conversation in Valkey.** Finish Lab 5, export `VALKEY_HOST`, ask a question, stop
  the app, start it again with the same session ID and watch the conversation come back.
- **Add the Knowledge Base.** Export `KB_ID` from Lab 2's Knowledge Base task. The knowledge
  specialist then searches the Knowledge Base next to the documents in Aurora.
- **Ask for numbers.** With Lab 4 done, ask "Which category earned the most in 2026, and how
  does that compare with 2025?" The analytics specialist writes SQL over the live orders and
  the data lake. Read its sources: `analytics: live`, `lake` or `live + lake`.
- **Read the sources critically.** A search returns its best five results as sources, even when
  fewer answer the question. Find a case where a source does not support the answer.
- **Change a specialist.** Edit its prompt in `specialists.py` and compare the traces.

## Run it locally

You need Python 3.14.11, [uv](https://docs.astral.sh/uv/) 0.11.21, a PostgreSQL 18 database with
pgvector 0.8 or later, and AWS credentials that can call Titan Text Embeddings V2, Claude
Sonnet 5.5 and Claude Haiku 5.5 in your Region (`workshop_common/pins.py` holds the model IDs).
The labs behind each specialist need their own setup (see the table above).

```bash
uv sync --locked
export AWS_REGION=us-west-2
export PGHOST=... PGPORT=5432 PGUSER=... PGPASSWORD=... PGDATABASE=...
```

`env.example` lists every variable. Set `PGSSLMODE=disable` only for a local database without
TLS.

## Tests

```bash
uv run pytest tests/test_capstone.py
```

The tests need no AWS access and no database: the models are scripted, the search tools are
stubs and the MCP server is a stub tool provider.
