# Lab 5: Semantic Caching and Agent Memory

## Overview

This lab puts Amazon ElastiCache for Valkey in front of and behind a travel agent:

- A semantic cache answers a question that is similar to an earlier one without calling the
  model. After "How do I get from Sydney Airport to the city?", the question "What are my options
  for getting from Sydney Airport to the city?" finds the same stored answer.
- Agent memory keeps the conversation in Valkey. Build the agent again with the same session ID,
  from another terminal or after a restart, and it continues where it stopped.

The agent is a Strands agent with one tool, `search_travel_knowledge`, which searches 500 travel
sentences stored in Amazon Aurora PostgreSQL with pgvector.

## What you will learn

- How a semantic cache matches a new question to a stored one by vector similarity, and how the
  threshold trades more hits against wrong answers.
- How to create a vector index in Amazon ElastiCache for Valkey and run a nearest-neighbor search
  on it.
- How to keep a Strands agent's conversation in Valkey, so that another process can continue it
  after a restart.
- What an agent does when its memory store stops answering.

## Prerequisites

- Nothing from an earlier lab. This lab does not read the `products` table.
- The database settings, an AWS Region, and Titan Text Embeddings V2 and Claude Haiku 5.5 in
  Amazon Bedrock. Serverless models are on by default, and the first call to Claude subscribes
  the account to it in AWS Marketplace. In the workshop's Code Editor, setup provides all of
  this. In your own account, follow [Set up once](../README.md#set-up-once) in the root README,
  which names the permissions and the payment method that subscription needs.
- Permission to create an ElastiCache Serverless cache and a security group in the stack's VPC.
  You create both in task 1.
- On your own machine, a host inside the cache's VPC. The cache has no public endpoint.

## Before you start

From the repository root, run:

```bash
uv run python -m workshop_common.check 5
```

At the start of the lab, it prints these lines, with your Region on the second. The ⏳ line
names the cache you create in task 1. It does not fail the check, which exits with 0:

```text
✅ Database: the settings are loaded and the database answers.
✅ AWS Region: us-west-2.
⏳ Lab 5 Valkey cache: not created yet. You create this in Lab 5, task 1.
Ready for Lab 5. A ⏳ line names what you create during Lab 5, so start without it.
```

After you create the cache and export `VALKEY_HOST`, it prints:

```text
✅ Database: the settings are loaded and the database answers.
✅ AWS Region: us-west-2.
✅ Lab 5 Valkey cache: VALKEY_HOST is set and the cache answers.
Ready for Lab 5.
```

The check sends the cache one PING over TLS. Connecting to each address the endpoint resolves to,
the TLS handshake and the reply are each limited to 5 seconds. The client tries the addresses in
turn, three on the test events, so a cache that does not answer at all can take up to 20 seconds
to give up. A cache that answers at first and then stops can take longer, because after a timeout
the client looks up the cache's nodes again and can retry the PING. When the cache does not answer in that time or refuses the connection, the line is a ❌ with
the reason and what to check. A new
cache can refuse connections for up to four minutes after it reports available. If the check or
the app reports a timeout, wait a minute and try again.

## Run it

### Create the cache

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

The security group must allow inbound TCP 6379 and 6380 from the host that runs the lab, the
workshop's Code Editor instance. The cache serves reads and writes on 6379 and eventually
consistent reads on 6380, both
[under the same hostname](https://repost.aws/knowledge-center/elasticache-connection-test), and
[AWS asks for both ports](https://docs.aws.amazon.com/AmazonElastiCache/latest/dg/set-up.html)
because many clients connect to both even when they do not read from replicas. The lab connects
to 6379, but an error can name port 6380: the cache also advertises 6380, and the client can try
it when it reconnects. The cache has no public endpoint, so run the lab from a host inside its
VPC.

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

### Load the knowledge and ask

Run every command from the repository root, in a terminal that has the database settings and
`VALKEY_HOST`. In the workshop's Code Editor, terminals load the database settings for you.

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

   When `agent.py` cannot answer, its exit code says why. For 2, 3 and 4, and for 1 when Amazon
   Bedrock refuses the model call, it prints the cause and the fix instead of a traceback:

   - 2: the command or its settings are wrong, for example no question (argparse's usage
     error), `VALKEY_HOST` not set, or `VALKEY_PORT` not a port number.
   - 3: Valkey cannot be reached or returned an error.
   - 4: the saved conversation for `--session` cannot be loaded, for example because a message
     expired. Run it with another `--session`.
   - 1: no AWS Region is set, with the one-line fix; or Amazon Bedrock or AWS refused the model
     call, for example because the IAM role may not invoke Claude Haiku 5.5, the account's AWS
     Marketplace subscription to it is not set up yet, or the credentials expired. The message
     names the fix. For expired or unknown credentials, the fix is "On the workshop box, the
     instance role supplies the credentials: in the terminal that started this command or app,
     stop it, run `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE`,
     then start it again. On your own computer, refresh your AWS credentials, then start it
     again the same way." Any other error also exits with 1, with Python's traceback.

   When Bedrock refuses a call that came after a tool call, Strands may print
   `exception=<...> | event loop cycle failed` just before the message; the message is the line
   to act on.

3. Start the chat app:

   ```bash
   uv run streamlit run 05-valkey-cache-memory/app.py
   ```

   Ask "How do I get from Sydney Airport to the city?", then "What are my options for getting
   from Sydney Airport to the city?". Every turn lists the cache check:

   - `miss, the cache holds no question yet, <t> ms`: the cache is empty, as it is for your
     first question. The agent answers (a few seconds) and its final text is stored for one hour.
   - `miss, nearest stored question at similarity <n> (needs 0.90), <t> ms`: no stored question
     was similar enough. The agent answers and its final text is stored the same way.
   - `hit, similarity <n>, <t> ms`: a stored question matched. The stored answer appears at once
     and the model is not called. The second question is a hit, at about 0.95.

   Then ask "Once I land in Sydney, how do I get downtown?". It means the same, but it is a miss,
   at about 0.73: Titan Text Embeddings V2 weighs the key words, the places and the airport,
   heavily. Rewording that keeps them hits, and rewording that replaces them can miss. [How the
   semantic cache works](#how-the-semantic-cache-works) lists more of what we measured.

   The sidebar shows the session ID. "New conversation" starts a new session.

### If Valkey stops answering

The agent saves every message to Valkey as it is added, so it cannot answer while Valkey is
unreachable:

- In the app, the cache check shows `error: <reason>; asked the agent instead`, and then the
  answer fails with `the app lost its connection to Valkey at <endpoint> (<reason>)` and what
  to check. `<reason>` is the socket error, for example `Timeout reading from socket`. The
  question is taken out of the chat. When Valkey answers again, ask it again: the same session
  continues and the app does not need a restart.
- `agent.py` stops with `Could not reach Valkey at <endpoint>: <reason>` and what to check, and
  exits with 3. Run it again with the same `--session` when Valkey answers. If Valkey stopped
  after your question was saved but before the answer was, that run restores the question
  without an answer, so the conversation has two of your questions in a row. In our test the
  model still answered the new one. A new `--session` starts a conversation without it.

A connection that Valkey closes, for example with `CLIENT KILL`, is opened again at the next
command without an error.

### On your own machine

You need a Valkey 9 endpoint in cluster mode with the search module and TLS, such as the cache
from task 1, and AWS credentials that can call `amazon.titan-embed-text-v2:0` and
`global.anthropic.claude-haiku-5-5` in your Region. Set the endpoint next to the database
settings:

```bash
export VALKEY_HOST=<endpoint> VALKEY_PORT=6379
```

The lab connects with `valkey.cluster.ValkeyCluster` over TLS, the only client ElastiCache
Serverless supports. `env.example` lists every variable the lab reads.

## How it works

### How the semantic cache works

`SemanticCache(client, threshold=0.90, ttl_seconds=3600)` creates this index when it is missing:

```text
FT.CREATE semantic_cache ON HASH PREFIX 1 cache: SCHEMA
  question TEXT
  embedding VECTOR HNSW 6 TYPE FLOAT32 DIM 1024 DISTANCE_METRIC COSINE
```

- `store(question, answer)` embeds the question with Titan V2 and writes a hash
  `cache:<sha-256 of the question>` with an expiry. Storing the same question again replaces it.
- `lookup(question)` embeds the question and runs a one-nearest-neighbor search. Similarity is
  `1 - cosine distance`. The result is a hit when similarity is at least the threshold, and
  a miss otherwise. Either way the result carries the nearest stored question's similarity, so the
  app can show how close a miss was. The answer is stored in the hash but is not an index field.

Titan Text Embeddings V2 weighs the key words of a question, here the places and the airport,
heavily. Rewording that keeps them scores high and hits. Rewording that replaces them can miss,
even when it means the same thing. With "How do I get from Sydney Airport to the city?" stored,
we measured these similarities with `workshop_common.bedrock.embed`:

| Asked next | Similarity | At 0.90 |
| --- | --- | --- |
| What are my options for getting from Sydney Airport to the city? | 0.946 | hit |
| Once I land in Sydney, how do I get downtown? | 0.734 | miss, though it means the same |
| What food should I try in Sydney? | 0.279 | miss |
| How do I get from the city to Sydney Airport? | 0.977 | hit, and a wrong one: it returns the answer for the opposite trip |
| How do I get from Melbourne Airport to the city? | 0.749 | miss |

No threshold separates the two trips: the wrong hit scores higher than the right one. Choose the
threshold by what a wrong hit costs. A lower threshold hits more rewordings and returns the
answer to a different question more often. A higher one misses more rewordings. The lab uses
0.90.

The cache is keyed by the text of the question and is shared by every session. It suits
self-contained questions. A follow-up such as "What food should I try there?" depends on the
conversation, so another session that asks it in the same words would get that stored answer.
The app does not store an answer when a tool returned an error. A cache hit skips the model, but the
app still adds the question and the stored answer to the agent's memory, so a follow-up such as
"And how do I get around?" sees that turn.

### How the memory works

`ValkeySessionRepository` (in `workshop_common/valkey_memory.py`) implements every abstract
method of the Strands `SessionRepository` and is used through `RepositorySessionManager`. Every
value is JSON, and every key expires 24 hours after the conversation's last write.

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
names one key and no pipeline is a transaction. IDs may hold only letters, digits, `_`, `.` and
`-`, so one ID can never reach another session's keys. `list_messages` raises a `SessionException`
that names the message number when a message in the sorted set has expired or been deleted.

### Tool contract

```python
search_travel_knowledge(query: str, k: int = 5) -> dict
```

Returns `{"results": [{"id", "content", "category", "distance"}]}` ordered by cosine distance,
nearest first. `k` is clamped to 1 through 10. It returns `{"error": ..., "fix": ...}` instead of
raising when the query is blank, `PGHOST` is not set, the database is unreachable, or
`travel_knowledge_base` does not exist (run `load_travel_knowledge_base.py`).

### Files

| File | Purpose |
|------|---------|
| `load_travel_knowledge_base.py` | Creates `travel_knowledge_base`, embeds the CSV sentences with Titan V2 and loads them |
| `cache.py` | `SemanticCache`: the `semantic_cache` vector index, `lookup` and `store` |
| `agent.py` | `build_agent(session_id)` and a command-line entry point |
| `app.py` | Streamlit chat with the cache in front of the agent |
| `travel_knowledge_base.csv` | 500 facts, 25 for each of 20 cities: `id`, `content` and `category`, no header |
| `env.example` | The environment variables the lab reads, for use outside the workshop |
| `../workshop_common/tools/travel.py` | The `search_travel_knowledge` tool |
| `../workshop_common/valkey_memory.py` | `ValkeySessionRepository`: stores a Strands session in Valkey |
| `../workshop_common/valkey_connection.py` | `valkey_client`, the settings errors and the messages and exit codes for a Valkey failure |

### Tests

```bash
uv run pytest tests/test_valkey_memory.py tests/test_travel_tool.py tests/test_valkey_app.py
```

These run without Valkey: the memory tests use `fakeredis`, and the travel tests need
PostgreSQL (`PGHOST`). `tests/test_valkey_cache.py`, a few memory tests and the app tests named
"on a real cluster" also run against a real Valkey with the search module in cluster mode,
through `ValkeyCluster`, when `VALKEY_HOST` is set; they skip without it. The app tests pause
the server with `CLIENT PAUSE` to check that the next question works once it answers again.
CI starts the container pinned in `workshop_common/pins.py` as a single-node cluster (see
`.github/workflows/ci.yml`).

## Clean up

Lab 6 can keep its conversation in this cache, so keep it until you finish the workshop. The
`travel_knowledge_base` table lives in the Aurora cluster and goes with the stack. The cache and
its security group do not belong to the stack. Delete them before you delete the stack, because
the stack cannot delete its VPC while the security group is still in it.

1. Delete the cache:

   ```bash
   aws elasticache delete-serverless-cache --serverless-cache-name azflights-cache --region "$AWS_REGION"
   ```

2. Wait until the cache is gone. This loop checks every 15 seconds. If you press Ctrl-C, the
   deletion continues, because the loop only watches it:

   ```bash
   while aws elasticache describe-serverless-caches --serverless-cache-name azflights-cache --region "$AWS_REGION" > /dev/null 2>&1; do echo "The cache is still deleting"; sleep 15; done
   ```

3. Delete the security group:

   ```bash
   aws ec2 delete-security-group --group-id "$(aws ec2 describe-security-groups --filters Name=group-name,Values=azflights-cache-sg --query 'SecurityGroups[0].GroupId' --output text --region "$AWS_REGION")" --region "$AWS_REGION"
   ```

   If it reports `DependencyViolation`, the cache is still deleting. Run step 2 again, then this
   command.
