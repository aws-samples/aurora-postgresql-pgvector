# Lab 3: In-Database AI with Aurora ML

## Overview

A movie site wants "a heist movie with a twist" to return movies, and wants a short summary of
what reviewers said about each one. In this lab, Amazon Aurora PostgreSQL calls Amazon Bedrock
from SQL to do both. The `aws_ml` extension adds `aws_bedrock.invoke_model_get_embeddings`, which
turns text into a Titan Text Embeddings V2 vector, and `aws_bedrock.invoke_model`, which sends a
request to Claude and returns its reply.

A Strands agent uses SQL functions built on these calls as its tools. The embedding and the
review summary are computed in the database, and the Python process only runs queries.

## What you will learn

- How Aurora machine learning calls Bedrock from SQL, for embeddings and for Claude.
- How to embed a whole table inside the database, in batches that several sessions share
  without waiting for one another.
- How SQL functions become an agent's tools, so search and summaries run in the database instead
  of in the agent's Python code.

## Prerequisites

- Nothing from an earlier lab. This lab does not read the `products` table.
- Aurora PostgreSQL 18.6 with the `vector` and `aws_ml` extensions. Creating `aws_ml` needs a user
  with `rds_superuser`.
- An IAM role attached to the cluster with the `Bedrock` feature name. The workshop template
  creates and attaches it. Outside the workshop, create a role that `rds.amazonaws.com` can
  assume, with this policy, replacing `<Region>` and `<account-id>`. It invokes
  `amazon.titan-embed-text-v2:0` and `global.anthropic.claude-sonnet-5-5`; the three Sonnet
  statements are AWS's example policy for
  [global cross-Region inference](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html).
  The last statement lets the cluster's first call to Claude start the account's AWS
  Marketplace subscription to it, through Amazon Bedrock only, as `AmazonBedrockFullAccess`
  grants it.

  ```json
  {
    "Version": "2012-10-17",
    "Statement": [
      {
        "Sid": "TitanEmbeddingsInRegion",
        "Effect": "Allow",
        "Action": "bedrock:InvokeModel",
        "Resource": "arn:aws:bedrock:<Region>::foundation-model/amazon.titan-embed-text-v2:0"
      },
      {
        "Sid": "SonnetGlobalProfile",
        "Effect": "Allow",
        "Action": "bedrock:InvokeModel",
        "Resource": "arn:aws:bedrock:<Region>:<account-id>:inference-profile/global.anthropic.claude-sonnet-5-5",
        "Condition": {
          "StringEquals": {
            "aws:RequestedRegion": "<Region>"
          }
        }
      },
      {
        "Sid": "SonnetInRegionModelThroughProfile",
        "Effect": "Allow",
        "Action": "bedrock:InvokeModel",
        "Resource": "arn:aws:bedrock:<Region>::foundation-model/anthropic.claude-sonnet-5-5",
        "Condition": {
          "StringEquals": {
            "aws:RequestedRegion": "<Region>",
            "bedrock:InferenceProfileArn": "arn:aws:bedrock:<Region>:<account-id>:inference-profile/global.anthropic.claude-sonnet-5-5"
          }
        }
      },
      {
        "Sid": "SonnetGlobalModelThroughProfile",
        "Effect": "Allow",
        "Action": "bedrock:InvokeModel",
        "Resource": "arn:aws:bedrock:::foundation-model/anthropic.claude-sonnet-5-5",
        "Condition": {
          "StringEquals": {
            "aws:RequestedRegion": "unspecified",
            "bedrock:InferenceProfileArn": "arn:aws:bedrock:<Region>:<account-id>:inference-profile/global.anthropic.claude-sonnet-5-5"
          }
        }
      },
      {
        "Sid": "MarketplaceSubscriptionThroughBedrock",
        "Effect": "Allow",
        "Action": [
          "aws-marketplace:Subscribe",
          "aws-marketplace:ViewSubscriptions",
          "aws-marketplace:Unsubscribe"
        ],
        "Resource": "*",
        "Condition": {
          "StringEquals": {
            "aws:CalledViaLast": "bedrock.amazonaws.com"
          }
        }
      }
    ]
  }
  ```

  Then attach the role to the cluster:

  ```bash
  aws rds add-role-to-db-cluster \
    --db-cluster-identifier <your-cluster-id> \
    --role-arn arn:aws:iam::<account-id>:role/<your-bedrock-role> \
    --feature-name Bedrock \
    --region "$AWS_REGION"
  ```

  See [Setting up Aurora PostgreSQL to use Aurora machine learning](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/postgresql-ml.html#postgresql-ml-setting-up-apg-br).
- Both models in Amazon Bedrock, in the cluster's Region: the cluster calls Bedrock in its own
  Region. Serverless models are on by default. Because this lab needs no earlier one, the
  cluster role's call may be the account's first call to Claude Sonnet 5.5, which starts the
  account's AWS Marketplace subscription to it. That call needs the Marketplace statement above,
  and the account needs a valid payment method for AWS Marketplace purchases; the subscription
  can take up to 15 minutes to set up. See
  [Request access to models](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html).
- `psql`, `gunzip` and the repository's Python environment (`uv sync --locked`).

## Before you start

From the repository root, run:

```bash
uv run python -m workshop_common.check 3
```

When everything is in place, it prints these lines, with your Region on the second:

```text
✅ Database: the settings are loaded and the database answers.
✅ AWS Region: us-west-2.
Ready for Lab 3.
```

A ❌ line names what is missing and the fix. The check does not look at the `movie` schema or the
`aws_ml` extension. The setup below creates them, and the tools say what is missing if a step was
skipped.

## Run it

### Set up the database

Use a terminal with your Aurora settings loaded. Code Editor loads `~/.workshop/pg-env.sh`
for you. On another machine, follow [Set up once](../README.md#set-up-once) and point the
connection at your workshop Aurora cluster. Run this from the repository root.

```bash
psql -X -f 03-aurora-ml/setup.sql
```

`setup.sql` creates the `vector` and `aws_ml` extensions, loads `data/movies.sql.gz` (the `movie`
schema with 9,985 movies and their reviews) when `movie.movies` does not exist yet, adds the
`movie_embedding vector(1024)` column, creates the functions in `data/functions.sql`, and creates
the HNSW index `movies_embedding_hnsw_idx`. It verifies the gzip archive before importing
data. If the import fails, resolve the reported error and rerun setup before starting the
workers. Setup does not embed the movies. You can run it again at
any time: it does not reload the data or change a vector.

### Embed the movies

Embedding makes one Amazon Bedrock call per movie, 9,985 on a fresh load. The workshop started
this when it created your environment. Check how far it got:

```bash
psql -c "SELECT count(movie_embedding) AS embedded, count(*) AS movies FROM movie.movies"
```

If `embedded` equals `movies`, go on to the next step. If it is lower, run the filler. It opens
several database sessions at once and calls the same procedure in each:

```bash
uv run python 03-aurora-ml/fill_embeddings.py --workers 4
```

It prints `embedded N/9985` every few seconds and the elapsed time at the end. `--workers` takes
1 to 8 and defaults to 4. It exits with a non-zero status and a message if a worker fails, and you
can run it again: it embeds only the movies that still have no embedding, and on a finished table
it makes no Bedrock call. Ctrl-C stops it at once with status 130 and `Stopped. Finished movies
are kept; run the script again to continue.` Each database session it started notices only when
it reports progress at the end of a batch, so it still embeds and commits up to two more batches
of 25 movies, calling Bedrock for each, and then stops.

How the procedure behaves, whichever way you call it:

- Each session takes its next 25 movies with `FOR UPDATE SKIP LOCKED` and commits them, so sessions
  never repeat a movie or wait for one another. A stopped run keeps every finished movie.
- A failed Bedrock call, such as a `ThrottlingException`, is retried up to 4 times with a wait of
  2, 4 and 8 seconds. If the last attempt fails, the procedure commits the movies it finished and
  raises an error that names the movie.
- The text embedded for a movie is its title, overview, keywords, genres and cast. The cast is cut
  to 5,000 characters, which keeps the text under the model's input limit.

From psql, one session at a time, the same work is:

```bash
psql -c "CALL movie.generate_movie_embeddings()"
```

#### Embed one movie yourself

Once every movie has an embedding, add a movie of your own. Write the title and the overview, and
add a few keywords:

```sql
INSERT INTO movie.movies (id, title, overview, keywords, genre_id)
SELECT max(id) + 1,
       'Your title here',
       'Your overview here, one or two sentences.',
       ARRAY['a keyword', 'another keyword'],
       ARRAY['Drama']
FROM movie.movies;
```

Run the procedure. The new row is the only one with no embedding, so it makes one Bedrock call, and
Aurora makes it:

```sql
CALL movie.generate_movie_embeddings();
```

Then find the five movies nearest to yours by cosine distance:

```sql
SELECT n.title, n.movie_embedding <=> t.movie_embedding AS distance
FROM movie.movies t
JOIN movie.movies n ON n.id <> t.id
WHERE t.id = (SELECT max(id) FROM movie.movies)
ORDER BY distance
LIMIT 5;
```

A small distance means a close match. Change the overview, set `movie_embedding` back to `NULL` for
your row, run the procedure again, and compare the neighbours.

### Try the SQL

```bash
psql -c "SELECT id, title FROM movie.get_top6_movies('a heist movie with a twist')"
psql -c "SELECT movie.get_reviews_summary(12)"
```

`get_reviews_summary` joins the movie's reviews, sends them to Claude with a request that holds only
`anthropic_version`, `max_tokens` and `messages`, and returns the text of the reply. The reply
holds several content blocks, so the function takes the text from the blocks whose `type` is
`text` instead of reading the first block. It returns a sentence saying so when the movie has no
reviews.

### Run the agent

```bash
uv run python 03-aurora-ml/agent.py "Suggest a heist movie with a twist and summarize its reviews"
uv run streamlit run 03-aurora-ml/app.py
```

The script prints the answer as the model writes it, then each tool call and its outcome. The
app streams the answer and shows each tool call in an expander with its input and result.

When Amazon Bedrock refuses the model call, the script prints `Amazon Bedrock in <Region>
refused the call to global.anthropic.claude-sonnet-5-5: ...` with the fix and exits with 1.
When Bedrock refuses a call that came after a tool call, Strands may print
`exception=<...> | event loop cycle failed` just before the message; the message is the line
to act on.

## How it works

### What runs where

| Step | Where it runs | How |
| --- | --- | --- |
| Embed each movie (title, overview, keywords, genres, cast) | Inside Aurora | `movie.generate_movie_embeddings()` calls `aws_bedrock.invoke_model_get_embeddings`; `fill_embeddings.py` runs it in several sessions |
| Embed a search phrase and rank movies | Inside Aurora | `movie.get_top6_movies(text)` and the `search_movies` query use `movie_embedding <=> ...` |
| Summarize a movie's reviews with Claude | Inside Aurora | `movie.get_reviews_summary(bigint)` calls `aws_bedrock.invoke_model` |
| Choose tools, call them, write the answer | Python (Strands agent) | `agent.py` and `app.py` call Claude through Bedrock |

The vectors are 1024 dimensions, stored in `movie.movies.movie_embedding` with an HNSW index for
cosine distance. The embedding model is `amazon.titan-embed-text-v2:0`; the review summaries use
`global.anthropic.claude-sonnet-5-5`.

### The tools

The tools are in `workshop_common/tools/auroraml.py`. Each runs a parameterized SQL statement and
returns a JSON dict.

| Tool | SQL | Returns |
| --- | --- | --- |
| `recommend_movies(query)` | `movie.get_top6_movies(query)` | `results`: six items with `id`, `title`, `poster`, `overview` (shortened to 300 characters) |
| `search_movies(query, k=5)` | One statement that embeds the query inside Aurora and orders by `movie_embedding <=>` | `results`: up to `k` items (clamped to 1 through 20) with `id`, `title`, `overview`, `poster`, `distance` |
| `summarize_reviews(movie_id)` | `movie.get_reviews_summary(movie_id)` | `movie_id`, `title`, `summary` |

When a prerequisite is missing, a tool returns `{"error": ..., "fix": ...}` and the `fix` names
Lab 3. The cases are: `PGHOST` unset, the database unreachable, a blank query, no `movie`
schema or table, no `aws_bedrock` functions (the `aws_ml` extension is not installed), no
embeddings yet, and, for `summarize_reviews`, an id that no movie has. Other errors raise. That
includes an error from Bedrock through the cluster, such as an AWS Marketplace subscription to
Claude that is not set up yet, a cluster role without `bedrock:InvokeModel`, or, on the account's
first call to Claude, a cluster role without the Marketplace statement. The agent reports the
message to the user.

### Check it on a cluster

Run these from the repository root in the same terminal you used for setup.

```bash
# 1. The extensions
psql -c "SELECT extname, extversion FROM pg_extension WHERE extname IN ('aws_ml', 'vector') ORDER BY 1"

# 2. SQL reaches Bedrock through the cluster role (expect 1024)
psql -c "SELECT array_length(aws_bedrock.invoke_model_get_embeddings(model_id := 'amazon.titan-embed-text-v2:0', content_type := 'application/json', json_key := 'embedding', model_input := '{\"inputText\": \"hello\", \"dimensions\": 1024, \"normalize\": true}'), 1)"

# 3. The embedding fill (expect 9985 embedded); run the filler if the count is lower
psql -c "SELECT count(movie_embedding) AS embedded, count(*) AS movies FROM movie.movies"
uv run python 03-aurora-ml/fill_embeddings.py --workers 4

# 4. Setup and the filler on a finished database change nothing and make no Bedrock call
psql -f 03-aurora-ml/setup.sql
uv run python 03-aurora-ml/fill_embeddings.py

# 5. The functions
psql -c "SELECT id, title FROM movie.get_top6_movies('a heist movie with a twist')"
psql -c "SELECT movie.get_reviews_summary(12)"

# 6. The index
psql -c "SELECT indexdef FROM pg_indexes WHERE indexname = 'movies_embedding_hnsw_idx'"

# 7. The agent calls the tools (expect a search tool, then summarize_reviews)
uv run python 03-aurora-ml/agent.py "Suggest a heist movie with a twist and summarize its reviews"
```

### Tests

```bash
uv run pytest tests/test_auroraml_tools.py tests/test_auroraml_app.py
```

Aurora machine learning exists only on Aurora, so the tests create a stand-in `aws_bedrock` schema
in a scratch PostgreSQL database. Its two functions have the documented signatures, log every call,
and reject a request that does not match what the lab sends. The tests load a 40-movie slice,
run the real `functions.sql` and the tools against it. They check that the search orders by
cosine distance, that `k` is clamped, that the summary uses the text blocks, that a second
embedding run changes no row, that two sessions embed every movie once, that a throttled call is
retried, and that setup runs twice without reloading anything. The stand-in is not part of the lab.

## Clean up

Nothing in this lab lives outside the stack. The `movie` schema, its embeddings and its
functions are in the Aurora cluster, and the IAM role that lets the cluster call Bedrock belongs
to the stack. Deleting the stack removes them. Outside the workshop, detach the role with
`aws rds remove-role-from-db-cluster` when you no longer need it.
