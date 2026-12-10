# Capstone: Multi-Agent Assistant

This lab joins labs 1, 2, 4 and 5 into one assistant. An orchestrator agent reads a question,
decides which of three specialists it needs, calls them, and combines their answers. Each
specialist is a separate agent with its own tools. The orchestrator keeps the conversation in
Valkey, as in lab 5.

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
| `lab_modules.py` | Loads the lab 4 prompts and the lab 5 Valkey code from their own folders |
| `env.example` | The environment variables the lab reads |

The tools and the memory come from the earlier labs and are not copied:
`workshop_common/tools/products.py` (lab 1), `workshop_common/tools/rag.py` and `kb.py` (lab 2),
`workshop_common/tools/analytics.py` and the prompts of `04-mcp-data-agent/agent.py` (lab 4),
and `05-valkey-cache-memory/memory.py` and `agent.py` (lab 5).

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
`global.anthropic.claude-haiku-5-5`, gives it only its own tools, asks it the question, and
returns:

```python
{"answer": str, "tool_calls": [{"name", "input", "outcome"}], "sources": [str]}
```

The specialist does not see the conversation, so the orchestrator writes each question in full.
`sources` lists the best five results of each search, as `product <id>: <name>`,
`<file>, chunk <n>`, a Knowledge Base document URI, or `analytics: live`, `lake` or
`live + lake`.

The orchestrator runs on `global.anthropic.claude-sonnet-5-5` through `agent_model()`. No
sampling parameters are set for any of the agents. It calls independent specialists in the same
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
`source ~/.workshop/pg-env.sh`. Export `VALKEY_HOST` to keep the conversation in Valkey.

1. Ask one question on the command line. It prints the memory in use, each specialist call with
   its tool calls and sources, the turn's cost and the answer:

   ```bash
   uv run python 06-capstone-multi-agent/orchestrator.py --session demo \
     "Recommend a keyboard and explain how Amazon Aurora handles failover."
   ```

   Run it again with the same `--session` and the orchestrator remembers the first question.
   The exit codes are those of lab 5's `agent.py`: 2 for a wrong command, 3 when Valkey fails
   during the question, 4 when the saved conversation cannot be loaded.

2. Start the chat app:

   ```bash
   uv run streamlit run 06-capstone-multi-agent/app.py
   ```

   Each answer lists the specialist calls. Open one to see its tool calls, its sources and its
   answer. A specialist that could not run shows its error and its fix. The last line is the
   turn's time and token usage.

## Which memory is in use

The sidebar and the first line of the command-line output say where the conversation is kept:

- `Memory: Valkey at <endpoint>`: lab 5's `ValkeySessionRepository`. The conversation survives
  a restart and expires 24 hours after the last message.
- `Memory: this process only`: Valkey cannot be used, so the conversation lives in the running
  app and is lost when it restarts. The line gives the reason in lab 5's words: `VALKEY_HOST`
  not set, `VALKEY_PORT` not a port number, or Valkey not answering.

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

## Run it locally

You need Python 3.14.11, [uv](https://docs.astral.sh/uv/) 0.11.21, a PostgreSQL 18 database with
pgvector 0.8 or later, and AWS credentials that can call `amazon.titan-embed-text-v2:0`,
`global.anthropic.claude-sonnet-5-5` and `global.anthropic.claude-haiku-5-5` in your Region.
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
