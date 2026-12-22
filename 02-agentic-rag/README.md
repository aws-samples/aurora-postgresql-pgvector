# Lab 2: Agentic RAG

## Overview

A support engineer asks questions about Amazon Aurora, Amazon Bedrock and PostgreSQL, and wants
answers that cite where each fact came from. In this lab you build one Strands agent that answers
from documents. The agent has two retrievers and decides which one to call:

- `search_documents` searches PDF chunks that you load into Amazon Aurora PostgreSQL with
  pgvector.
- `retrieve_from_knowledge_base` searches an Amazon Bedrock Knowledge Base that you create in
  task 3.

The agent answers only from the passages the tools return, cites the source of every claim,
searches again with different words when the results are weak, and says so when nothing relevant
is found.

## What you will learn

- How to split PDFs into chunks, embed them and search them with pgvector, with chunking you
  control.
- What a Bedrock Knowledge Base manages for you, such as chunking and syncing, and what you no
  longer control.
- How an agent chooses a tool from the tool's description and the question.
- How to make an agent cite its sources and say when it found nothing.

## Prerequisites

- Nothing from an earlier lab. This lab does not read the `products` table.
- The database settings, an AWS Region, and Titan Text Embeddings V2 and Claude Sonnet 5.5 in
  Amazon Bedrock. Serverless models are on by default, and the first call to Claude subscribes
  the account to it in AWS Marketplace. In the workshop's Code Editor, setup provides all of
  this. In your own account, follow [Set up once](../README.md#set-up-once) in the root README,
  which names the permissions and the payment method that subscription needs.
- For tasks 2 to 4, the bucket and the service role that the workshop stack creates for the
  Knowledge Base.

## Before you start

From the repository root, run:

```bash
uv run python -m workshop_common.check 2
```

At the start of the lab, it prints these lines, with your Region on the second. The two ⏳
lines name what you create in this lab: the documents in task 1 and the Knowledge Base in
task 3. They do not fail the check, which exits with 0:

```text
✅ Database: the settings are loaded and the database answers.
✅ AWS Region: us-west-2.
⏳ Lab 2 documents in rag.documents: not created yet. You create this in Lab 2, task 1.
⏳ Lab 2 Knowledge Base: not created yet. You create this in Lab 2, task 3.
Ready for Lab 2. A ⏳ line names what you create during Lab 2, so start without it.
```

After task 3, with `KB_ID` exported, every line is ✅:

```text
✅ Database: the settings are loaded and the database answers.
✅ AWS Region: us-west-2.
✅ Lab 2 documents in rag.documents: loaded.
✅ Lab 2 Knowledge Base: KB_ID is set.
Ready for Lab 2.
```

The Knowledge Base line checks only that `KB_ID` looks like a Knowledge Base ID, so the check
stays quick. The separate retrieval check in [Add the Knowledge Base](#add-the-knowledge-base)
proves that the Knowledge Base answers from the release notes.

`KB_ID` lives only in the terminal where you set it. When it is not set, the check lists the
Knowledge Bases in your Region. The Knowledge Base line waits with ⏳ only when none is named
`aurora-pg-demo-kb`. When one is, the line is ⚠️ and says that the Knowledge Base exists but
`KB_ID` is not set in this terminal. Its fix is the lookup from task 3, section 4, "Set `KB_ID`
in a new terminal", and the check still exits with 0. Lab 6's check prints the same line. When
the list call fails, the line is ❌ with the AWS error and the fix for it, such as the
credentials, the Region or the network, and the check exits with 1.

## Run it

Run every command from the repository root. In the workshop's Code Editor, terminals already have
the database settings and the Region.

1. Ingest the two FAQ PDFs (about 40 seconds):

   ```bash
   uv run python 02-agentic-rag/ingest.py
   ```

   The script prints the number of chunks stored for each file. To ingest other PDFs, name them:
   `uv run python 02-agentic-rag/ingest.py path/to/file.pdf`. Running the script again for a file
   replaces that file's rows, so the table never holds duplicates.

2. Ask the agent one question from the command line:

   ```bash
   uv run python 02-agentic-rag/agent.py "How many copies of my data does Aurora keep?"
   ```

   The script prints the cited answer as the model writes it, then each tool call with its
   result count.

   When Amazon Bedrock refuses the model call, the script prints `Amazon Bedrock in <Region>
   refused the call to global.anthropic.claude-sonnet-5-5: ...` with the fix and exits with 1.
   When Bedrock refuses a call that came after a tool call, Strands may print
   `exception=<...> | event loop cycle failed` just before the message; the message is the line
   to act on.

3. Start the chat app:

   ```bash
   uv run streamlit run 02-agentic-rag/app.py
   ```

   Pick a suggested question or type your own. When the answer ends, each claim has a button for
   the passage it cites. Choose one to open the passage beside the answer. The app marks the
   sentence that shares the most words with the claim. That shows you where to look. It does not
   prove the claim. A grayed-out button means that no search returned the passage.

   The map under the passage shows what that search returned. A passage nearer to the question
   mark is a better match. The dots on the right are the stored chunks it did not return, in no
   particular order.

   The tool calls follow the answer as numbered steps. A step shows the retriever, the query,
   what it found, such as `5 chunks, nearest 0.182` or `4 passages, best score 0.710`, and how
   long it took. Open a step to see the chunks or passages in a table. **Add PDFs** at the top
   ingests more PDFs into Aurora.

### Add the Knowledge Base

In tasks 2 and 3 of the workshop guide you prepare Aurora and the bucket, create the Knowledge
Base `aurora-pg-demo-kb`, upload the PostgreSQL 16 release notes
(`02-agentic-rag/data/postgresql-16-US.pdf`) to its bucket and sync it. Then set its ID in the
terminal that starts the agent or the app. This lookup uses the AWS CLI and `jq` (included
in Code Editor). A duplicate name is ambiguous. Resolve it before you continue. Check that
the Knowledge Base answers from the release notes.

```bash
export KB_ID=$(aws bedrock-agent list-knowledge-bases --output json --query "knowledgeBaseSummaries[?name=='aurora-pg-demo-kb'].knowledgeBaseId" | jq -er 'if length > 1 then error("Duplicate names") else .[0] // "None" end')
uv run python -m workshop_common.tools.kb
```

The retrieval check runs four steps in order and stops at the first that fails, with its fix:

1. Exactly one Knowledge Base in the Region is named `aurora-pg-demo-kb`, and `KB_ID` selects it.
2. It belongs to this stack: it uses the service role
   `AmazonBedrockExecutionRoleForKnowledgeBase_pgvector`, the cluster in `DB_CLUSTER_ARN` and the
   table `public.bedrock_kb`. If a Knowledge Base of that name belongs to another stack or
   project, do not reuse it.
3. The latest sync of the data source `kb-s3-data-source` is `COMPLETE`, scanned at least one
   document and failed none.
4. The lab's question retrieves a passage from the PostgreSQL 16 release notes in the stack's
   bucket, `s3://knowledgebase-<account-id>/postgresql-16-US.pdf`, that names a `VACUUM` option
   new in PostgreSQL 16: `BUFFER_USAGE_LIMIT`, `PROCESS_MAIN`, `SKIP_DATABASE_STATS` or
   `ONLY_DATABASE_STATS`.

When every step passes, it prints these lines, with your Region, ID, account and one of the
options, and exits with 0:

```text
Checking aurora-pg-demo-kb in us-west-2 with the Lab 2 question "Which VACUUM options are new in PostgreSQL 16?"
✅ Knowledge Base: aurora-pg-demo-kb is KB_ID <your KB_ID>.
✅ Owner: it uses this stack's service role, the cluster in DB_CLUSTER_ARN and public.bedrock_kb.
✅ Sync: the latest sync of kb-s3-data-source is COMPLETE: 1 scanned, 0 failed.
✅ Retrieval: a passage from s3://knowledgebase-<account-id>/postgresql-16-US.pdf names SKIP_DATABASE_STATS.
The Knowledge Base answers the Lab 2 question from the PostgreSQL 16 release notes.
```

A Knowledge Base that is not `ACTIVE`, an empty result, a sync that failed or is still running,
passages from another file or bucket, or release-notes passages that name no option each give a
❌ line with its own fix, and the check exits with 1. A Knowledge Base that is still `CREATING`
or `UPDATING` only needs a wait. The check only reads: it calls `ListKnowledgeBases`,
`GetKnowledgeBase`, `ListDataSources`, `ListIngestionJobs` and `Retrieve`, so your role needs those
`bedrock:` permissions.

Then ask the agent the same question that only the release notes answer:

```bash
uv run python 02-agentic-rag/agent.py --kb "Which VACUUM options are new in PostgreSQL 16?"
```

When the Region has no Knowledge Base named `aurora-pg-demo-kb`, the lookup sets `KB_ID` to
`None`. The tool and `python -m workshop_common.check` treat that as not set and name the
Knowledge Base and the Region to check.

In the app, the toggle "Add the Knowledge Base tool" starts off. It can be switched on
only when `KB_ID` holds a usable Knowledge Base ID; otherwise its help says what is wrong with
`KB_ID` and how to fix it. Switch it on to give the agent the tool. The agent keeps its
conversation when you switch the toggle. The tool calls the Knowledge Base in the same Region as
the model and the embeddings: `AWS_REGION`, or the `region` in `~/.aws/config` when `AWS_REGION`
is not set. With neither, the agent stops and says how to set one.

## How it works

### How the two retrievers differ

| | pgvector in Aurora | Amazon Bedrock Knowledge Base |
|---|---|---|
| Who ingests | You: `ingest.py` reads the PDFs, splits them and calls Titan V2 | The Knowledge Base syncs its data source |
| Chunking | You choose it: 1,000 characters with 150 overlap (`workshop_common/chunking.py`) | The Knowledge Base manages it |
| Query | Your SQL: cosine distance on `rag.documents.embedding` | The `Retrieve` API |
| Result | `source`, `chunk_no`, `content`, `distance` (smaller is closer) | `content`, `source_uri`, `score` (larger is closer) |

The two stores hold different documents. `data/` has three PDFs:

| File | Where it goes |
|------|---------------|
| `Amazon Aurora FAQs.pdf` | Ingested into Aurora by default |
| `Amazon Bedrock FAQs.pdf` | Ingested into Aurora by default |
| `postgresql-16-US.pdf` | The PostgreSQL 16 release notes. You upload them to the Knowledge Base's S3 bucket in task 2 |

A question about Aurora or Bedrock is answered from the database. A question about PostgreSQL 16
is answered from the PostgreSQL 16 release notes in the Knowledge Base. A question that needs both
uses both tools.

### Tool contracts

Both tools return a JSON-serializable dict. When a prerequisite is missing they return
`{"error": ..., "fix": ...}` instead of raising, and the agent tells you the fix.

```python
search_documents(query: str, k: int = 5) -> dict
```

Returns `{"results": [{"source", "chunk_no", "content", "distance"}]}` ordered by cosine
distance, nearest first. `k` is clamped to 1 through 10. `error` and `fix` are returned when the
query is blank, `PGHOST` is not set, the database is unreachable, or `rag.documents` does not
exist or is empty (run `ingest.py`, Lab 2, task 1). Other database errors raise.

```python
retrieve_from_knowledge_base(query: str, k: int = 5) -> dict
```

Calls `bedrock-agent-runtime` `retrieve` for the Knowledge Base in `KB_ID` and returns
`{"results": [{"content", "source_uri", "score"}]}`. `k` is clamped to 1 through 10 and sent as
`numberOfResults`. `source_uri` is the S3 URI (or web URL) of the source document, or `null` when
the Knowledge Base gives none. `error` and `fix` are returned when the query is blank, `KB_ID` is
not set, or the Knowledge Base does not exist. Other service errors, such as access denied, raise.

### `rag.documents`

```sql
CREATE TABLE rag.documents (
    id bigserial PRIMARY KEY,
    source text NOT NULL,        -- the file name
    chunk_no int NOT NULL,       -- position in the file, from 0
    content text NOT NULL,
    embedding vector(1024) NOT NULL,
    UNIQUE (source, chunk_no)
);
CREATE INDEX documents_embedding_idx ON rag.documents USING hnsw (embedding vector_cosine_ops);
```

Each file is ingested in one transaction: its old rows are deleted and the new chunks inserted,
so a failure leaves the previous rows in place.

### Files

| File | Purpose |
|------|---------|
| `ingest.py` | Creates `rag.documents` and its HNSW index, then ingests PDFs |
| `agent.py` | `build_agent(with_kb=...)` and a command-line entry point |
| `app.py` | Streamlit chat that shows each claim beside the passage it cites, and each tool call |
| `evidence.py` | Finds the claims and their passages in an answer, and draws the passage and the map |
| `evidence.css` | The look and motion of the app |
| `env.example` | The environment variables the lab reads, for use outside the workshop |
| `../workshop_common/tools/rag.py` | The `search_documents` tool |
| `../workshop_common/tools/kb.py` | The `retrieve_from_knowledge_base` tool, and the retrieval check run as `python -m workshop_common.tools.kb` |

## Clean up

Lab 6's knowledge specialist reads `rag.documents` and the Knowledge Base, so keep them until you
finish the workshop. The table lives in the Aurora cluster and goes with the stack.

At an AWS event, your facilitator handles cleanup. In your own account, follow
[step 1 of the cleanup guide](https://catalog.workshops.aws/pgvector/en-US/9-lab-cleanup).
Check the Region, service role, Aurora cluster and bucket before deleting anything.
If you created `kb-s3-data-source`, delete it and wait for it to disappear. Then delete
`aurora-pg-demo-kb`. CloudFormation owns the service role and buckets. Keep those for
[stack cleanup](../README.md#cost-and-cleanup).
