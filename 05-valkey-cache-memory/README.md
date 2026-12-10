# Lab 5: semantic caching and agent memory with Valkey

This lab puts Amazon ElastiCache for Valkey in front of and behind a travel agent:

- A semantic cache answers a question that is similar to an earlier one without calling the
  model. "How do I get from the airport to the city?" and "What is the best way to travel from
  the airport into town?" find the same stored answer.
- Agent memory keeps the conversation in Valkey. Build the agent again with the same session ID,
  from another terminal or after a restart, and it continues where it stopped.

The agent is a Strands agent with one tool, `search_travel_knowledge`, which searches 500 travel
sentences stored in Amazon Aurora PostgreSQL with pgvector.

## Files

| File | Purpose |
|------|---------|
| `load_travel_knowledge_base.py` | Creates `travel_knowledge_base`, embeds the CSV sentences with Titan V2 and loads them |
| `cache.py` | `SemanticCache`: the `semantic_cache` vector index, `lookup` and `store` |
| `memory.py` | `ValkeySessionRepository`: stores a Strands session in Valkey |
| `agent.py` | `build_agent(session_id)` and a command-line entry point |
| `app.py` | Streamlit chat with the cache in front of the agent |
| `travel_knowledge_base.csv` | The 500 sentences and their categories |
| `env.example` | The environment variables the lab reads |
| `../workshop_common/tools/travel.py` | The `search_travel_knowledge` tool |

## Create the cache

Vector search on ElastiCache Serverless needs Valkey 9.0 or later, so the cache is created with
major engine version 9:

```bash
aws elasticache create-serverless-cache \
  --serverless-cache-name azflights-cache \
  --engine valkey \
  --major-engine-version 9 \
  --subnet-ids <subnet-id> <subnet-id> \
  --security-group-ids <security-group-id>
```

The security group must allow inbound TCP 6379 from the host that runs the lab. The cache has no
public endpoint, so run the lab from a host inside its VPC.

When the status is `available`, print the engine version and the endpoint:

```bash
aws elasticache describe-serverless-caches --serverless-cache-name azflights-cache \
  --query 'ServerlessCaches[0].{Status:Status,Engine:Engine,Major:MajorEngineVersion,Full:FullEngineVersion,Host:Endpoint.Address,Port:Endpoint.Port}'
```

`Engine` must be `valkey` and `Major` must be `9`. Set the endpoint for the terminal that starts
the agent and the app:

```bash
export VALKEY_HOST=<Host from the output>
export VALKEY_PORT=6379
```

## Run it in the workshop

Run every command from the repository root, in a terminal where you have run
`source ~/.workshop/pg-env.sh` and exported `VALKEY_HOST`.

1. Load the travel knowledge base into Aurora. The loader calls Titan V2 once per sentence, so
   it takes a minute or two:

   ```bash
   uv run python 05-valkey-cache-memory/load_travel_knowledge_base.py --truncate
   ```

2. Ask the agent two questions in one session:

   ```bash
   uv run python 05-valkey-cache-memory/agent.py --session trip "What is Sydney known for?"
   uv run python 05-valkey-cache-memory/agent.py --session trip "What food should I try there?"
   ```

   The second run prints `2 earlier messages restored` or more, and answers "there" from the
   first question. Each run is a new process, so the memory comes from Valkey, not from Python.

3. Start the chat app:

   ```bash
   uv run streamlit run 05-valkey-cache-memory/app.py
   ```

   Ask a question, then ask it again in other words. Every turn lists the cache check:

   - `miss`: no stored question was similar enough. The agent answers (a few seconds) and its
     final text is stored for one hour.
   - `hit, similarity 0.97, 41 ms`: a stored question matched. The stored answer appears at once
     and the model is not called.

   The sidebar shows the session ID. "New conversation" starts a new session.

## How the semantic cache works

`SemanticCache(client, threshold=0.90, ttl_seconds=3600)` creates this index when it is missing:

```text
FT.CREATE semantic_cache ON HASH PREFIX 1 cache: SCHEMA
  question TEXT answer TEXT
  embedding VECTOR HNSW 6 TYPE FLOAT32 DIM 1024 DISTANCE_METRIC COSINE
```

- `store(question, answer)` embeds the question with Titan V2 and writes a hash
  `cache:<sha-256 of the question>` with an expiry. Storing the same question again replaces it.
- `lookup(question)` embeds the question and runs a one-nearest-neighbor search. Similarity is
  `1 - cosine distance`. The result is a hit when similarity is at least the threshold, and
  `None` otherwise.

Choose the threshold by what a wrong hit costs. At 0.90 a paraphrase hits and a different
question misses. A lower threshold hits more often and sometimes returns the answer to a
different question.

The cache is keyed by the text of the question and is shared by every session. It suits
self-contained questions. A follow-up such as "What food should I try there?" depends on the
conversation, so another session that asks it in the same words would get that stored answer.
The app does not store an answer when a tool returned an error. A cache hit skips the agent, so
the agent's memory does not contain that turn.

## How the memory works

`ValkeySessionRepository` implements every abstract method of the Strands `SessionRepository`
and is used through `RepositorySessionManager`. Every value is JSON, and every key expires 24
hours after the conversation's last write.

| Key | Value | Written by |
|-----|-------|------------|
| `session:<id>` | The session | `create_session` |
| `session:<id>:agent:<agent_id>` | The agent: state and conversation manager | `create_agent`, `update_agent` |
| `session:<id>:agent:<agent_id>:message:<n>` | Message number `n`, from 0 | `create_message`, `update_message` |
| `session:<id>:agent:<agent_id>:messages` | Sorted set of message numbers, for order | `create_message` |

`read_session`, `read_agent` and `read_message` read the keys above. `list_messages` reads the
sorted set by rank for `offset` and `limit`, then the message keys. Tool calls and results are
stored as they are: an assistant `toolUse` message and the user `toolResult` message that answers
it. ElastiCache Serverless is a cluster and these keys hash to different slots, so every command
names one key and no pipeline is a transaction. IDs may hold only letters, digits, `_`, `.` and `-`, so one ID can never reach another
session's keys.

## Run it locally

You need Python 3.13, [uv](https://docs.astral.sh/uv/) 0.11.21, a PostgreSQL 18 database with
pgvector 0.8 or later, a Valkey 9 with the search module (for example the
`valkey/valkey-bundle:9.1.6` container), and AWS credentials that can call
`amazon.titan-embed-text-v2:0` and `global.anthropic.claude-haiku-5-5` in your Region.

```bash
uv sync --locked
export AWS_REGION=us-west-2
export PGHOST=... PGPORT=5432 PGUSER=... PGPASSWORD=... PGDATABASE=...
export VALKEY_HOST=localhost VALKEY_PORT=6379 VALKEY_TLS=false
```

`env.example` lists these variables. Set `PGSSLMODE=disable` only for a local database without
TLS; the default is `require`.

## Tool contract

```python
search_travel_knowledge(query: str, k: int = 5) -> dict
```

Returns `{"results": [{"id", "content", "category", "distance"}]}` ordered by cosine distance,
nearest first. `k` is clamped to 1 through 10. It returns `{"error": ..., "fix": ...}` instead of
raising when the query is blank, `PGHOST` is not set, the database is unreachable, or
`travel_knowledge_base` does not exist (run `load_travel_knowledge_base.py`).

## Tests

```bash
uv run pytest tests/test_valkey_memory.py tests/test_travel_tool.py tests/test_valkey_app.py
```

These run without Valkey: the memory tests use `fakeredis`, and the travel tests need
PostgreSQL (`PGHOST`). `tests/test_valkey_cache.py` runs its search tests against the Valkey in
`VALKEY_HOST` and skips them when it is unset.
