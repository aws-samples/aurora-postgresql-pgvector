![Workshop cover: Build Agentic AI Applications with pgvector on Amazon Aurora PostgreSQL, a self-paced workshop of six labs in 4 hours: pgvector Fundamentals, Agentic RAG, In-Database AI with Aurora ML, Query Your Data with MCP, Semantic Caching and Agent Memory, and Capstone: Multi-Agent Assistant](docs/images/workshop-cover.png)

# Build Agentic AI Applications with pgvector on Amazon Aurora PostgreSQL

[![CI](https://img.shields.io/github/actions/workflow/status/aws-samples/aurora-postgresql-pgvector/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/aws-samples/aurora-postgresql-pgvector/actions/workflows/ci.yml?query=branch%3Amain)
[![License](https://img.shields.io/badge/License-MIT--0-green?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.14.11_%28exact%29-3776AB?style=flat-square)](#set-up-once)
[![Aurora PostgreSQL](https://img.shields.io/badge/Aurora_PostgreSQL-18.6-527FFF?style=flat-square)](https://aws.amazon.com/rds/aurora/)
[![pgvector](https://img.shields.io/badge/pgvector-0.8.2-4169E1?style=flat-square)](https://github.com/pgvector/pgvector)
[![Strands Agents](https://img.shields.io/badge/Strands_Agents-1.48.0-232F3E?style=flat-square)](https://strandsagents.com/)
[![Amazon Bedrock with Claude Sonnet 5.5](https://img.shields.io/badge/Amazon_Bedrock-Claude_Sonnet_5.5-D97757?style=flat-square)](https://aws.amazon.com/bedrock/anthropic/)

This repository holds the code for a 4-hour workshop of six labs, in which you build Python agents
with [Strands Agents](https://strandsagents.com/) and
[Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html) that
search, query and remember data in
[Amazon Aurora PostgreSQL](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/Aurora.AuroraPostgreSQL.html)
with [pgvector](https://github.com/pgvector/pgvector) and in
[Amazon ElastiCache for Valkey](https://docs.aws.amazon.com/AmazonElastiCache/latest/dg/WhatIs.html).

Run it [at an AWS event](#at-an-aws-event), [in your own AWS account](#in-your-own-aws-account) or
[on your own machine](#set-up-once).

## What you build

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
[How the labs are built](docs/how-the-labs-are-built.md) lists the choices that every lab shares.

## The six labs

| Lab | Name | What you build | Time |
| --- | --- | --- | --- |
| 1 | [pgvector Fundamentals](01-pgvector-fundamentals/) | Semantic search over a 10,002-product catalog: embeddings, an HNSW index, filtered and hybrid search | 40 min |
| 2 | [Agentic RAG](02-agentic-rag/) | An agent that chooses between PDF chunks in pgvector and an Amazon Bedrock Knowledge Base, and cites its sources | 40 min |
| 3 | [In-Database AI with Aurora ML](03-aurora-ml/) | Movie search and review summaries that Aurora computes by calling Bedrock from SQL, used as an agent's tools | 35 min |
| 4 | [Query Your Data with MCP](04-mcp-data-agent/) | An agent that answers analytics questions about live orders and a data lake through the PostgreSQL MCP server, with read-only access | 40 min |
| 5 | [Semantic Caching and Agent Memory](05-valkey-cache-memory/) | A semantic cache in front of a travel agent, and conversation memory that survives a restart | 30 min |
| 6 | [Capstone: Multi-Agent Assistant](06-capstone-multi-agent/) | An orchestrator that asks three specialist agents, keeps the conversation in Valkey and shows a trace of every turn | 40 min |

The times are estimates, and the introduction and setup take about 15 more minutes. Work through
the labs in order: Lab 1 creates the `products` table that Lab 4 and Lab 6 read, and Lab 6 also
uses what Labs 2, 4 and 5 create, when you have done them. You need basic SQL and a little Python,
and no machine learning experience.

## Get started

Choose one way to run the labs:

- [At an AWS event](#at-an-aws-event): Workshop Studio gives you an AWS account with everything
  deployed.
- [In your own AWS account](#in-your-own-aws-account): one CloudFormation stack deploys the same
  environment.
- [On your own machine](#set-up-once): read and change the code, or run a lab against your own
  PostgreSQL 18 and your AWS credentials.

### At an AWS event

1. Follow the [workshop guide](https://catalog.workshops.aws/pgvector/en-US).
2. Open the browser-based Code Editor as the guide shows. This repository is at
   `/workshop/aurora-postgresql-pgvector`, the Python environment is installed, and every terminal
   loads the database settings, the Region and the Lab 4 settings from `~/.workshop/pg-env.sh`.
   Do not source a `.env` file there: its blank lines would replace those settings.
3. The Code Editor also has the Claude Code CLI, set up to use Claude Sonnet 5.5 through Amazon
   Bedrock. To ask it about a lab, run `claude` in a terminal. If its steps differ from the guide,
   follow the guide.
4. Start each lab with its [lab check](#lab-checks).

### In your own AWS account

You need permission to create a CloudFormation stack that creates IAM roles.
[`cloudformation/README.md`](cloudformation/README.md) has the console and CLI steps, every
parameter and every output.

1. Deploy [`cloudformation/genai-pgvector-labs.yml`](cloudformation/genai-pgvector-labs.yml) in
   US West (Oregon) `us-west-2` or US East (N. Virginia) `us-east-1`. It refuses other Regions.
2. Set `ParticipantRoleArn`, the one parameter without a default, to the ARN of any IAM role in
   your account, such as your console role. Keep the defaults for the others.
3. Wait 25 to 40 minutes for `CREATE_COMPLETE`, then open the `CodeEditorURL` output and follow
   the same [workshop guide](https://catalog.workshops.aws/pgvector/en-US). The first call to each
   Claude model subscribes the account to it in AWS Marketplace, which needs the permissions and
   the payment method that [Set up once](#set-up-once) names.
4. When you finish, delete everything in the order that [Cost and cleanup](#cost-and-cleanup) gives.

## Set up once

In the workshop's Code Editor, setup has already done this: go to [Lab checks](#lab-checks). On
your own machine, you need Git, PostgreSQL 18 with pgvector 0.8 or later, and AWS credentials.
Lab 3 and Lab 4 also need features that only Aurora has: the `aws_ml` extension, the RDS Data API
and `aurora_analytics`.

1. Install Python 3.14.11 with the installer from python.org or with `pyenv install 3.14.11`. A
   package manager's older 3.14 release, such as Homebrew's, does not satisfy the exact pin, and
   uv 0.11.21 cannot download this patch release. uv finds the interpreter through the
   `.python-version` file.

   Option for a laptop only: if you cannot install 3.14.11, run `export UV_PYTHON=3.14` to make
   uv use any 3.14.x interpreter. Results may differ from CI and the hosted environment, which
   run 3.14.11. `UV_PYTHON` affects every uv project in that shell, so run `unset UV_PYTHON`
   when you are done.

2. Install uv 0.11.21, for example with `python3 -m pip install uv==0.11.21`.
3. Clone the repository, then install the locked packages for the labs and for the Lab 4 MCP
   server. The server has its own lock file, because it needs a newer `mcp` package than Strands
   Agents does:

   ```bash
   git clone https://github.com/aws-samples/aurora-postgresql-pgvector.git
   cd aurora-postgresql-pgvector
   uv sync --locked
   uv sync --locked --project 04-mcp-data-agent/mcp-server
   ```

4. Choose the Region, `us-west-2` or `us-east-1`. Set it as `region` in `~/.aws/config`, or run
   `export AWS_REGION=<region>`. The labs read `AWS_REGION` first, then your AWS configuration,
   and stop with the fix when neither names a Region.
5. Check what the first call to Claude needs. Claude Sonnet 5.5, Claude Haiku 5.5 and Amazon Titan
   Text Embeddings V2 are serverless models, on by default in Amazon Bedrock, and the labs call
   Claude through global cross-Region inference profiles. The first call to Claude Sonnet 5.5 and
   the first call to Claude Haiku 5.5 each subscribe the account to that model in AWS
   Marketplace. These models need no use case form. The subscription needs:
   - `aws-marketplace:Subscribe`, `aws-marketplace:Unsubscribe` and
     `aws-marketplace:ViewSubscriptions` for the IAM role or user that makes the first call. The
     `AmazonBedrockFullAccess` managed policy grants them for calls through Amazon Bedrock.
   - a valid payment method for AWS Marketplace purchases in the account.

   Amazon Bedrock sets up the subscription in the background, which takes up to 15 minutes, or
   up to 2 minutes after a missing permission is granted. Titan Text Embeddings V2 is not sold
   through AWS Marketplace and needs no subscription.
6. Give the labs your database settings. Copy the example file, which lists every variable the
   labs read:

   ```bash
   cp 06-capstone-multi-agent/env.example .env
   ```

   Fill in `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD` and `PGDATABASE` in `.env`. Set
   `PGSSLMODE=disable` only for a local database without TLS. The default is `require`. No lab
   reads the file, so export its values into your shell:

   ```bash
   set -a; source .env; set +a
   ```

   A line you leave blank exports an empty value, and the labs treat an empty value as not set.
7. Check Lab 1 and load its catalog, then open the README of the lab you want to run:

   ```bash
   uv run python -m workshop_common.check 1
   uv run python 01-pgvector-fundamentals/load_products.py
   ```

## Lab checks

Each lab starts with a check of what it needs. Run it from the repository root with the lab's
number, such as `uv run python -m workshop_common.check 1` for Lab 1. It changes nothing, prints
one line for each thing the lab needs, and exits with 1 when a line is ❌.
[Lab checks in detail](docs/lab-checks.md) has the full rules.

| Symbol | Meaning |
| --- | --- |
| ✅ | Ready. |
| ❌ | Missing or wrong, and the lab needs it. The line gives the fix. |
| ⏳ | A task of this lab creates it, and it does not exist yet. It does not fail the check. |
| ⚠️ | Optional, or a Knowledge Base exists while `KB_ID` is not set. It does not fail the check. |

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

- If you find a security issue, follow
  [Security issue notifications](CONTRIBUTING.md#security-issue-notifications). Do not open a
  public GitHub issue.
- The labs are sample code for learning. Review authentication, network access, logging and data
  handling before you adapt them for production.
- Lab 4's agent reaches the database only as the read-only `mcp_reader` role, through the RDS
  Data API. The [Lab 4 README](04-mcp-data-agent/README.md#why-the-agent-cannot-change-your-data)
  lists every layer that stops a write.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). Before you
open a pull request, run the checks that CI runs, from the repository root:

```bash
uv sync --locked --group dev
uv sync --locked --project 04-mcp-data-agent/mcp-server
uv run --locked ruff check .
python3 -I scripts/check_pins.py
uv run pytest
```

The tests need PostgreSQL 18 with pgvector, named by `PGHOST`. The tests that need Valkey run
when `VALKEY_HOST` names a Valkey 9 endpoint with the search module, and skip without it.

To report a bug in a lab,
[open a GitHub issue](https://github.com/aws-samples/aurora-postgresql-pgvector/issues) with the
lab number and the output of its check. Never paste passwords, keys or the contents of `.env`.

## Resources

- [Workshop: Build Agentic AI Applications with pgvector on Amazon Aurora PostgreSQL](https://catalog.workshops.aws/pgvector/en-US)
- [AWS Blog: Leverage pgvector and Aurora PostgreSQL for NLP, Chatbots and Sentiment Analysis](https://aws.amazon.com/blogs/database/leverage-pgvector-and-amazon-aurora-postgresql-for-natural-language-processing-chatbots-and-sentiment-analysis/)
- [AWS Blog: Supercharging Vector Search with pgvector 0.8.0](https://aws.amazon.com/blogs/database/supercharging-vector-search-performance-and-relevance-with-pgvector-0-8-0-on-amazon-aurora-postgresql/)
- [Amazon Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [Strands Agents Documentation](https://strandsagents.com/docs/)
- [pgvector Official Repository](https://github.com/pgvector/pgvector)
- [Amazon Aurora Documentation](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/)

## License

This project is licensed under the [MIT-0 License](LICENSE).
