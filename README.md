![Workshop cover: Build Agentic AI Applications with pgvector on Amazon Aurora PostgreSQL, a self-paced workshop of six labs in 4 hours: pgvector Fundamentals, Agentic RAG, In-Database AI with Aurora ML, Query Your Data with MCP, Semantic Caching and Agent Memory, and Capstone: Multi-Agent Assistant](docs/images/workshop-cover.png)

# Build Agentic AI Applications with pgvector on Amazon Aurora PostgreSQL

[![Python](https://img.shields.io/badge/Python-3.14.11_%28exact%29-3776AB?style=for-the-badge&logo=python&logoColor=white)](#set-up-once)
[![Aurora PostgreSQL](https://img.shields.io/badge/Aurora_PostgreSQL-18.6-527FFF?style=for-the-badge&logo=amazonrds&logoColor=white)](https://aws.amazon.com/rds/aurora/)
[![Amazon Bedrock](https://img.shields.io/badge/Amazon-Bedrock-FF9900?style=for-the-badge&logo=amazonwebservices&logoColor=white)](https://aws.amazon.com/bedrock/)
[![Claude Sonnet 5.5](https://img.shields.io/badge/Claude-Sonnet_5.5-D97757?style=for-the-badge&logo=anthropic&logoColor=white)](https://aws.amazon.com/bedrock/anthropic/)
[![pgvector](https://img.shields.io/badge/pgvector-HNSW-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Strands Agents](https://img.shields.io/badge/Strands-Agents-232F3E?style=for-the-badge&logo=amazonwebservices&logoColor=white)](https://strandsagents.com/)
[![License](https://img.shields.io/badge/License-MIT--0-green?style=for-the-badge)](LICENSE)

This repository holds the code for a workshop of six labs that takes 4 hours. You build Python
agents with [Strands Agents](https://strandsagents.com/) and
[Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html) that
search, query and remember data in
[Amazon Aurora PostgreSQL](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/Aurora.AuroraPostgreSQL.html)
with [pgvector](https://github.com/pgvector/pgvector) and in
[Amazon ElastiCache for Valkey](https://docs.aws.amazon.com/AmazonElastiCache/latest/dg/WhatIs.html).

## What you will build

Each lab builds one part of an assistant, and Lab 6 puts the parts together. An orchestrator agent
reads your question, asks one or more of three specialist agents, and combines their answers with
their sources. Each specialist is an agent with the tools from an earlier lab.

```mermaid
flowchart LR
    User([You]) --> Orch["Orchestrator agent<br/>Claude Sonnet 5.5"]
    Orch <--> Memory[("Amazon ElastiCache for Valkey<br/>conversation memory, Lab 5")]
    subgraph Specialists["Specialist agents on Claude Haiku 5.5"]
        Cat["Catalog specialist"]
        Know["Knowledge specialist"]
        Ana["Analytics specialist"]
    end
    Orch -->|ask_catalog| Cat
    Orch -->|ask_knowledge| Know
    Orch -->|ask_analytics| Ana
    Cat --> T1["search_products<br/>hybrid search, Lab 1"]
    Know --> T2["search_documents<br/>PDF chunks, Lab 2"]
    Know --> T3["retrieve_from_knowledge_base<br/>Lab 2"]
    Ana --> MCP["PostgreSQL MCP server, Lab 4<br/>run_query, get_table_schema"]
    T1 --> APG[("Amazon Aurora PostgreSQL 18.6<br/>with pgvector")]
    T2 --> APG
    T3 --> KB["Amazon Bedrock Knowledge Base"]
    KB --> APG
    MCP -->|RDS Data API, read-only role| APG
    APG -->|aurora_analytics| Lake[("Amazon S3<br/>2025 orders in Parquet")]
    Orch -.-> Bedrock["Amazon Bedrock<br/>Claude and Titan Text Embeddings V2"]
    Specialists -.-> Bedrock
    T1 -.-> Bedrock
    T2 -.-> Bedrock
```

Solid arrows are calls that the agents and tools make. Dotted arrows are model calls to Amazon
Bedrock: Claude for the agents, and Titan Text Embeddings V2 to turn a search into a vector.

## The six labs

| Lab | Name | What you build | AWS services | Time |
| --- | --- | --- | --- | --- |
| 1 | [pgvector Fundamentals](01-pgvector-fundamentals/) | Semantic search over a 10,002-product catalog: embeddings, an HNSW index, filtered search and hybrid search | Aurora PostgreSQL, Amazon Bedrock | 40 min |
| 2 | [Agentic RAG](02-agentic-rag/) | An agent that chooses between PDF chunks in pgvector and an Amazon Bedrock Knowledge Base, and cites its sources | Aurora PostgreSQL, Amazon Bedrock, Amazon Bedrock Knowledge Bases, Amazon S3 | 40 min |
| 3 | [In-Database AI with Aurora ML](03-aurora-ml/) | Movie search and review summaries that Aurora computes by calling Bedrock from SQL, used as an agent's tools | Aurora PostgreSQL with Aurora machine learning, Amazon Bedrock | 35 min |
| 4 | [Query Your Data with MCP](04-mcp-data-agent/) | An agent that answers analytics questions about live orders and a data lake through the PostgreSQL MCP server, with read-only access | Aurora PostgreSQL, RDS Data API, AWS Secrets Manager, Amazon S3, Amazon Bedrock | 40 min |
| 5 | [Semantic Caching and Agent Memory](05-valkey-cache-memory/) | A semantic cache in front of a travel agent, and conversation memory that survives a restart | Amazon ElastiCache for Valkey, Aurora PostgreSQL, Amazon Bedrock | 30 min |
| 6 | [Capstone: Multi-Agent Assistant](06-capstone-multi-agent/) | An orchestrator that asks three specialist agents, keeps the conversation in Valkey and shows a trace of every turn | Amazon Bedrock, Aurora PostgreSQL, RDS Data API, Amazon ElastiCache for Valkey | 40 min |

The times are estimates. The introduction and setup take about 15 more minutes. Work through the
labs in order. Lab 1 creates the `products` table that Lab 4 and Lab 6 read. Lab 6 also uses
what Labs 2, 4 and 5 create, when you have done them.

## Choose how to run it

- **At an AWS event.** Workshop Studio gives you an AWS account with everything deployed. Follow
  the workshop guide at
  [catalog.workshops.aws/pgvector](https://catalog.workshops.aws/pgvector/en-US).
  You work in a browser-based Code Editor, where this repository is at
  `/workshop/aurora-postgresql-pgvector`.
- **In your own AWS account.** Deploy
  [`cloudformation/genai-pgvector-labs.yml`](cloudformation/genai-pgvector-labs.yml) in US West
  (Oregon) `us-west-2` or US East (N. Virginia) `us-east-1`. The stack refuses any other Region.
  `ParticipantRoleArn` is the one parameter without a default: give the ARN of any IAM role in
  your account, such as your console role. Keep the defaults for the others. The stack takes 25
  to 40 minutes. Then open the `CodeEditorURL` output and follow the same workshop guide.
  [`cloudformation/README.md`](cloudformation/README.md) has the console and CLI steps, every
  parameter and every output.
- **On your own machine.** Use this to read and change the code, or to run a lab against your own
  PostgreSQL 18 and your AWS credentials. Follow [Set up once](#set-up-once) and
  [Quick start](#quick-start). Lab 3 and Lab 4 need features that only Aurora has: the `aws_ml`
  extension, the RDS Data API and `aurora_analytics`.

## Prerequisites

- Basic SQL and a little Python. You do not need machine learning experience.
- For your own AWS account: permission to create a CloudFormation stack that creates IAM roles,
  in `us-west-2` or `us-east-1`.
- Claude Sonnet 5.5, Claude Haiku 5.5 and Amazon Titan Text Embeddings V2 in Amazon Bedrock, in
  that Region. Serverless models such as these are on by default, and the labs call Claude
  through global cross-Region inference profiles. The first call to each Claude model subscribes
  the account to it in AWS Marketplace, which needs the permissions and the payment method that
  [Set up once](#set-up-once) names. At an AWS event, the account is ready.
- For your own machine: Python 3.14.11, [uv](https://docs.astral.sh/uv/) 0.11.21, Git,
  PostgreSQL 18 with pgvector 0.8 or later, and AWS credentials for that Region.

## Set up once

In the workshop's Code Editor, setup has already done this. The Python environment is installed,
and every terminal loads the database settings, the Region and the Lab 4 settings from
`~/.workshop/pg-env.sh`. Go to [Before you start](#before-you-start).

On your own machine:

1. Install Python 3.14.11 with the installer from python.org or with `pyenv install 3.14.11`. A
   package manager's older 3.14 release, such as Homebrew's, does not satisfy the exact pin, and
   uv 0.11.21 cannot download this patch release. uv finds the interpreter through the
   `.python-version` file.

   Option for a laptop only: if you cannot install 3.14.11, run `export UV_PYTHON=3.14` to make
   uv use any 3.14.x interpreter. Results may differ from CI and the hosted environment, which
   run 3.14.11. `UV_PYTHON` affects every uv project in that shell, so run `unset UV_PYTHON`
   when you are done.

2. Install uv 0.11.21, for example with `python3 -m pip install uv==0.11.21`.
3. Clone the repository and change into it:

   ```bash
   git clone https://github.com/aws-samples/aurora-postgresql-pgvector.git
   cd aurora-postgresql-pgvector
   ```

4. Install the locked packages for the labs and for the Lab 4 MCP server, from the repository
   root. The server has its own lock file, because it needs a newer `mcp` package than Strands
   Agents does:

   ```bash
   uv sync --locked
   uv sync --locked --project 04-mcp-data-agent/mcp-server
   ```

5. Choose the Region for the labs, `us-west-2` or `us-east-1`. Set it as `region` in
   `~/.aws/config`, or run `export AWS_REGION=<region>`. The labs read `AWS_REGION` first, then
   the Region in your AWS configuration. With neither, they stop and say how to set one.
6. Check what the first call to Claude needs. The first call to Claude Sonnet 5.5 and the first
   call to Claude Haiku 5.5 each subscribe the account to that model in AWS Marketplace. These
   models need no use case form. The subscription needs:
   - `aws-marketplace:Subscribe`, `aws-marketplace:Unsubscribe` and
     `aws-marketplace:ViewSubscriptions` for the IAM role or user that makes the first call. The
     `AmazonBedrockFullAccess` managed policy grants them for calls through Amazon Bedrock.
   - a valid payment method for AWS Marketplace purchases in the account.

   Amazon Bedrock sets up the subscription in the background, which takes up to 15 minutes, or
   up to 2 minutes after a missing permission is granted. Titan Text Embeddings V2 is not sold
   through AWS Marketplace and needs no subscription.
7. Give the labs your database settings: `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD` and
   `PGDATABASE`. The [Quick start](#quick-start) does this with a `.env` file. Set
   `PGSSLMODE=disable` only for a local database without TLS. The default is `require`.

## Quick start

On your own machine, after [Set up once](#set-up-once), from the repository root:

```bash
cp 06-capstone-multi-agent/env.example .env
```

`06-capstone-multi-agent/env.example` lists every variable the labs read. Fill in `.env`. No lab
reads the file, so export its values into your shell, then check Lab 1 and load its catalog:

```bash
set -a; source .env; set +a
uv run python -m workshop_common.check 1
uv run python 01-pgvector-fundamentals/load_products.py
```

A line you leave blank exports an empty value, and the labs treat an empty value as not set.
Do not source `.env` in the workshop's Code Editor: its blank lines would replace the settings
that `~/.workshop/pg-env.sh` loaded. Then open the README of the lab you want to run.

## Before you start

Each lab starts with a check of what it needs. Run it from the repository root with the lab's
number. For Lab 1:

```bash
uv run python -m workshop_common.check 1
```

When everything is in place, it prints:

```text
✅ Database: the settings are loaded and the database answers.
✅ AWS Region: us-west-2.
Ready for Lab 1.
```

The check prints one line for each thing the lab needs, and the Region line shows your Region.

- ✅ means that item is ready.
- ❌ means the lab needs that item and it is missing. The line says what is wrong, then gives the
  fix: the lab and task that create it, or the command to run.
- ⏳ marks an item that a task of this lab creates and that does not exist yet, and names that
  task. It does not fail the check. Labs 2, 4 and 5 show these lines at their start. If such an
  item exists but something about it is wrong, such as a `VALKEY_PORT` that is not a port
  number, the line is ❌ with the fix. When the Database line is ❌, the ⏳ line for an item in
  the database says that the item was not checked.
- ⚠️ marks an item that is optional for this lab, with `(optional)` after its name. Only Lab 6
  has optional items: each specialist works when its own lab is done.
- ⚠️ also marks a Knowledge Base that exists while `KB_ID` is not set in this terminal, in the
  Lab 2 and Lab 6 checks. The fix sets `KB_ID`, and the line does not fail the check.

The check exits with 0 when no line is ❌, and with 1 otherwise. It reads your environment and
opens one database connection, and for Labs 5 and 6 it sends the Valkey cache one PING. When
`KB_ID` is not set, the Lab 2 and Lab 6 checks also list the Knowledge Bases in your Region,
because `KB_ID` lives only in the terminal that set it. It changes nothing and calls no other
AWS service. Each lab's README shows what its check prints.

## Versions

Every version is pinned. `workshop_common/pins.py`, `uv.lock` and
`04-mcp-data-agent/mcp-server/uv.lock` hold them, and `scripts/check_pins.py` fails in CI when a
file states another one.

| Component | Version |
| --- | --- |
| Python | 3.14.11 |
| uv | 0.11.21 |
| Amazon Aurora PostgreSQL | 18.6, with automatic minor version upgrades turned off |
| pgvector | 0.8.2 |
| Strands Agents | 1.48.0 |
| PostgreSQL MCP server (`awslabs.postgres-mcp-server`) | 1.2.6 |
| Amazon ElastiCache for Valkey | Serverless, major engine version 9 |
| Claude Sonnet 5.5 | `global.anthropic.claude-sonnet-5-5`, a global cross-Region inference profile |
| Claude Haiku 5.5 | `global.anthropic.claude-haiku-5-5`, a global cross-Region inference profile |
| Amazon Titan Text Embeddings V2 | `amazon.titan-embed-text-v2:0`, 1,024 dimensions |

## How the labs are built

- Every vector column in Aurora is `vector(1024)` and holds a Titan Text Embeddings V2 embedding.
  Every vector index in Aurora is HNSW with cosine distance (`vector_cosine_ops`, queried with
  `<=>`). Lab 1 also builds a `halfvec(1024)` index with `halfvec_cosine_ops`.
- Python reaches PostgreSQL through psycopg 3.
- Agents call Claude through the Strands Agents `BedrockModel`, which uses the Bedrock
  ConverseStream API, and no agent sets sampling parameters. Python calls `InvokeModel` only to
  embed text. In Lab 3 the database calls Bedrock itself, through the `aws_bedrock` functions of
  the `aws_ml` extension.
- Python takes its model IDs from `workshop_common/pins.py`, and Lab 3's SQL names the same IDs.
  `scripts/check_pins.py` fails on any other ID.

## Cost and cleanup

At an AWS event, the account is closed when the event ends, so you have nothing to clean up.

In your own account, the resources bill while they exist:

- The Aurora cluster runs Aurora Serverless v2 with a minimum of 8 ACUs, so it bills compute
  even when it is idle.
- The Code Editor instance bills while it runs.
- The Lab 5 cache bills for at least 100 MB of data, about $0.20 a day when idle in `us-west-2`.
  See [ElastiCache pricing](https://aws.amazon.com/elasticache/pricing/).
- Amazon Bedrock bills for each model call. The three S3 buckets hold little data.

When you finish, delete in this order. The stack cannot delete while the cache's security group
is still in its VPC or while its buckets hold objects.

1. The Knowledge Base `aurora-pg-demo-kb` and its data source `kb-s3-data-source`, from Lab 2.
2. The cache `azflights-cache`, then its security group `azflights-cache-sg`, from Lab 5.
3. The objects in the stack's three S3 buckets.
4. The CloudFormation stack.

The Clean up sections of [Lab 2](02-agentic-rag/README.md#clean-up) and
[Lab 5](05-valkey-cache-memory/README.md#clean-up) have the steps for the first two. To empty the
buckets, run these in a terminal that has access to your account:

```bash
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
aws s3 rm "s3://knowledgebase-${ACCOUNT_ID}" --recursive
aws s3 rm "s3://pgvector-lake-${ACCOUNT_ID}" --recursive
aws s3 rm "s3://knowledgebase-${ACCOUNT_ID}-access-logs" --recursive
```

The access-logs bucket receives log files from the other two. If the stack reports that it is not
empty, run the last command again. Then delete the stack in the CloudFormation console, in the
Region where you created it.

## Security

- Lab 4's agent reaches the database only as `mcp_reader`, through the RDS Data API. That role
  can read the `analytics` views and nothing else, and its transactions start read-only. The MCP
  server refuses to start as a superuser and rejects any statement that is not a read. The
  [Lab 4 README](04-mcp-data-agent/README.md#why-the-agent-cannot-change-your-data) lists every
  layer.
- The labs are sample code for learning. Review authentication, network access, logging and data
  handling before you adapt them for production.
- If you find a security issue, follow
  [Security issue notifications](CONTRIBUTING.md#security-issue-notifications). Do not open a
  public GitHub issue.

## Resources

- [Workshop: Build Agentic AI Applications with pgvector on Amazon Aurora PostgreSQL](https://catalog.workshops.aws/pgvector/en-US)
- [AWS Blog: Leverage pgvector and Aurora PostgreSQL for NLP, Chatbots and Sentiment Analysis](https://aws.amazon.com/blogs/database/leverage-pgvector-and-amazon-aurora-postgresql-for-natural-language-processing-chatbots-and-sentiment-analysis/)
- [AWS Blog: Supercharging Vector Search with pgvector 0.8.0](https://aws.amazon.com/blogs/database/supercharging-vector-search-performance-and-relevance-with-pgvector-0-8-0-on-amazon-aurora-postgresql/)
- [Amazon Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [Strands Agents Documentation](https://strandsagents.com/docs/)
- [pgvector Official Repository](https://github.com/pgvector/pgvector)
- [Amazon Aurora Documentation](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Before you open a pull request, run the checks that CI
runs, from the repository root:

```bash
uv sync --locked --group dev
uv sync --locked --project 04-mcp-data-agent/mcp-server
uv run --locked ruff check .
python3 -I scripts/check_pins.py
uv run pytest
```

The tests need PostgreSQL 18 with pgvector, named by `PGHOST`. The tests that need Valkey run
when `VALKEY_HOST` names a Valkey 9 endpoint with the search module, and skip without it.

## License

This project is licensed under the [MIT-0 License](LICENSE).
