![Workshop cover: Build Agentic AI Applications with pgvector on Amazon Aurora PostgreSQL, a self-paced workshop of six labs in 4 hours: pgvector Fundamentals, Agentic RAG, In-Database AI with Aurora ML, Query Your Data with MCP, Semantic Caching and Agent Memory, and Capstone: Multi-Agent Assistant](docs/images/workshop-cover.png)

# Build Agentic AI Applications with pgvector on Amazon Aurora PostgreSQL

Which five products would you recommend from a catalog of 10,002? Use pgvector in Aurora
PostgreSQL to find them. Then use Strands Agents and Amazon Bedrock to answer questions about
documents and orders. By the last lab, you can trace a claim back to the tool and data that
support it.

**[Start the four-hour workshop](https://catalog.workshops.aws/pgvector/en-US)** ·
[AWS event](#at-an-aws-event) · [Your AWS account](#in-your-own-aws-account) ·
[Local development](#set-up-once)

<div align="center">

[![CI](https://img.shields.io/github/actions/workflow/status/aws-samples/aurora-postgresql-pgvector/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/aws-samples/aurora-postgresql-pgvector/actions/workflows/ci.yml?query=branch%3Amain)
[![License](https://img.shields.io/badge/License-MIT--0-green?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.14.11_%28exact%29-3776AB?style=flat-square)](#set-up-once)
[![Aurora PostgreSQL](https://img.shields.io/badge/Aurora_PostgreSQL-18.6-527FFF?style=flat-square)](https://aws.amazon.com/rds/aurora/)
[![pgvector](https://img.shields.io/badge/pgvector-0.8.2-4169E1?style=flat-square)](https://github.com/pgvector/pgvector)
[![Strands Agents](https://img.shields.io/badge/Strands_Agents-1.48.0-232F3E?style=flat-square)](https://strandsagents.com/)
[![Amazon Bedrock with Claude Sonnet 5.5](https://img.shields.io/badge/Amazon_Bedrock-Claude_Sonnet_5.5-D97757?style=flat-square)](https://aws.amazon.com/bedrock/anthropic/)

</div>

## What you build

The capstone routes a question to a catalog, knowledge or analytics specialist. Each specialist
uses tools from earlier labs. Inspect the trace to see what the orchestrator asked each one
and which results it used.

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

Allow another 15 minutes for the introduction and event setup. Basic SQL and a little Python
are enough. Keep the Lab 1 catalog for Labs 4 and 6 and the Lab 2 documents for Lab 6.
The capstone can also use Lab 4 analytics and Lab 5 memory. Lab 3 stands alone.

## Get started

Use a browser for the guided labs. Code Editor includes the repository and Python environment.
If you are developing on your own machine, jump to [Set up once](#set-up-once).

### At an AWS event

1. Follow [event setup](https://catalog.workshops.aws/pgvector/en-US/1-introduction/c-prerequisites/awsevent)
   with the access code from your facilitator. The stack is already deployed.
2. Open Code Editor. Keep the sign-in link private. Terminals open in
   `/workshop/aurora-postgresql-pgvector` and load `~/.workshop/pg-env.sh` automatically.
   Sourcing a local `.env` here can erase the workshop settings.
3. Wait for the terminal to say it is ready, then run the [Lab 1 check](#lab-checks).
   For optional help, run `claude` to start the Claude Code CLI, set up to use Claude Sonnet 5.5
   through Amazon Bedrock. Type `/exit` to return to the shell before running lab commands.

### In your own AWS account

1. Follow [self-paced setup](https://catalog.workshops.aws/pgvector/en-US/1-introduction/c-prerequisites/selfpaced).
   Check [model subscriptions](#set-up-once) and permissions to create IAM roles before you
   start. Resources incur charges. Fixed role names limit the workshop to **one stack per account**.
2. Deploy the [CloudFormation template](cloudformation/genai-pgvector-labs.yml) in `us-west-2`
   or `us-east-1`. Supply the ARN of an IAM role in the account as `ParticipantRoleArn`.
   Keep the other defaults. See [deployment steps and outputs](cloudformation/README.md).
3. Allow up to 35 minutes for `CREATE_COMPLETE`, which includes editor setup. Open the private
   `CodeEditorURL` output. If you open it early and the terminal is still installing tools,
   run `cat ~/.workshop/setup-finished`. When it prints `ok`, run `exec bash` and reload the tab.
   If it prints `failed`, follow [troubleshooting](https://catalog.workshops.aws/pgvector/en-US/8-troubleshooting/1-code-editor-application-access).
4. Run the [Lab 1 check](#lab-checks). When you finish, follow [Cost and cleanup](#cost-and-cleanup).

## Set up once

In Code Editor, skip to [Lab checks](#lab-checks). On your own machine, you need Git,
PostgreSQL 18 with pgvector 0.8 or later, and AWS credentials.
Lab 3 requires Aurora ML. Lab 4 uses the RDS Data API and `aurora_analytics`. For Lab 5
you need network access to a Valkey 9 cluster with vector search.
[Local setup details](docs/local-setup.md) explains the interpreter and environment settings.

1. Install Python 3.14.11 with the installer from python.org or with `pyenv install 3.14.11`.
   The workshop pins the patch release. If you cannot install 3.14.11, see
   [Local setup details](docs/local-setup.md#python-version).
2. Install uv 0.11.21, for example with `python3 -m pip install uv==0.11.21`.
3. Clone the repository, then install the locked packages for the labs and for the Lab 4 MCP
   server, which has its own lock file:

   ```bash
   git clone https://github.com/aws-samples/aurora-postgresql-pgvector.git
   cd aurora-postgresql-pgvector
   uv sync --locked
   uv sync --locked --project 04-mcp-data-agent/mcp-server
   ```

4. Choose the Region, `us-west-2` or `us-east-1`. Set it as `region` in `~/.aws/config`, or run
   `export AWS_REGION=us-west-2` (change the value if you use `us-east-1`).
5. Check [Amazon Bedrock model access](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html).
   Claude Sonnet 5.5, Claude Haiku 5.5 and Amazon Titan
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
6. Use a dedicated database. If you already export your PostgreSQL settings, keep them.
   Otherwise, create a private settings file in the repository root.

   ```bash
   cp -n 06-capstone-multi-agent/env.example .env
   chmod 600 .env
   ```

   Set `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD` and `PGDATABASE`. The default
   `PGSSLMODE=require` expects TLS. Use `disable` only for a local database without TLS.
   Bash runs this file as shell code. Quote special characters, review every line and load only
   your own file. The labs read the environment. Repeat the following commands in each new terminal.

   ```bash
   set -a
   source ./.env
   set +a
   ```

7. Run `uv run python -m workshop_common.check 1`, then open the
   [Lab 1 notebook instructions](01-pgvector-fundamentals/README.md#run-it). The notebook
   loads the catalog. **Only if you skip Lab 1** and need the catalog for a later lab, run
   `uv run python 01-pgvector-fundamentals/load_products.py`. Both paths call Amazon
   Bedrock to embed the products on a fresh database.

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
| pgvector | 0.8.2 ([Aurora extension versions](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraPostgreSQLReleaseNotes/AuroraPostgreSQL.Extensions.html)) |
| Strands Agents | 1.48.0 |
| PostgreSQL MCP server (`awslabs.postgres-mcp-server`) | 1.2.6 |
| Amazon ElastiCache for Valkey | Serverless, major engine version 9 |
| Claude Sonnet 5.5 | `global.anthropic.claude-sonnet-5-5`, a global cross-Region inference profile |
| Claude Haiku 5.5 | `global.anthropic.claude-haiku-5-5`, a global cross-Region inference profile |
| Amazon Titan Text Embeddings V2 | `amazon.titan-embed-text-v2:0`, 1,024 dimensions |

## Cost and cleanup

**At an AWS event**, stop running apps with **Ctrl+C**. The event handles resource cleanup.

**In your own account**, closing the browser leaves resources running. Aurora Serverless v2
keeps at least 8 ACUs active. The editor instance, ElastiCache, storage, logs and model calls
also incur charges. Save your work first.

Follow the [workshop cleanup guide](https://catalog.workshops.aws/pgvector/en-US/9-lab-cleanup)
for commands and ownership checks. Verify the account, Region and stack. Skip any optional
resources you did not create. Stop if a resource belongs to another environment.

1. Delete the Lab 2 data source `kb-s3-data-source`, then its Knowledge Base `aurora-pg-demo-kb`.
2. Delete `azflights-cache`, wait for deletion and remove `azflights-cache-sg` in the workshop VPC.
3. In CloudShell, verify and empty the stack's three S3 buckets. Empty the access logs last.
4. Record the four workshop log group names before deleting the CloudFormation stack.
5. After the stack is gone, remove only those log groups. Leave the shared `RDSOSMetrics` group.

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
open a pull request, review the [CI workflow](.github/workflows/ci.yml). **Use disposable test
services.** Tests replace tables and roles and can pause Valkey. Point `PGHOST` at an isolated
PostgreSQL 18 instance with pgvector and password authentication. Use a dedicated Valkey 9
cluster with the search module for `VALKEY_HOST`. Run these checks from the repository root:

```bash
uv sync --locked --group dev
uv sync --locked --project 04-mcp-data-agent/mcp-server
uv run --locked ruff check .
python3 -I scripts/check_pins.py
uv run --locked pytest -rs
```

Without `VALKEY_HOST`, the real Valkey tests skip. Review the skip reasons in the test summary.

Send guide feedback to [pgvector-usecase@amazon.com](mailto:pgvector-usecase@amazon.com).
For a code bug, [search or open a GitHub issue](https://github.com/aws-samples/aurora-postgresql-pgvector/issues)
with the lab, task, expected result and sanitized error. Remove credentials, account IDs,
Code Editor links and private data. Use [private reporting](#security) for security issues.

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
