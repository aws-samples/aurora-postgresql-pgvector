# How the labs are built

The labs share these choices.

- Every vector column in Aurora is `vector(1024)` and holds a Titan Text Embeddings V2 embedding.
  Every vector index in Aurora is HNSW with cosine distance (`vector_cosine_ops`, queried with
  `<=>`). Lab 1 also builds a `halfvec(1024)` index with `halfvec_cosine_ops`.
- Python reaches PostgreSQL through psycopg 3.
- Agents call Claude through the Strands Agents `BedrockModel`, which uses the Bedrock
  ConverseStream API, and no agent sets sampling parameters. Python calls `InvokeModel` only to
  embed text. In Lab 3 the database calls Bedrock itself, through the `aws_bedrock` functions of
  the `aws_ml` extension.
- Python takes its model IDs from [`workshop_common/pins.py`](../workshop_common/pins.py), and
  Lab 3's SQL names the same IDs. [`scripts/check_pins.py`](../scripts/check_pins.py) fails on
  any other ID.

The root README's [Versions](../README.md#versions) table lists every pinned version and model ID.
