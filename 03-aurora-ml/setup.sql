-- Lab 3 setup: Aurora ML, the movie data, embeddings computed inside Aurora, and an HNSW index.
--
-- Run from the repository root, with the PG* variables loaded (source ~/.workshop/pg-env.sh):
--
--     psql -f 03-aurora-ml/setup.sql
--
-- Safe to run again. The data loads only when movie.movies does not exist, and the embedding
-- step embeds only the movies whose movie_embedding is still NULL, committing every 100 movies.
-- If a run is interrupted, run the file again to continue.
--
-- The embedding step makes one Amazon Bedrock call per movie (9,985 calls on a fresh load).

\set ON_ERROR_STOP on

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS aws_ml CASCADE;

-- The dump creates the schema and tables. It runs in its own psql, in one transaction, so a
-- failed load leaves nothing behind and its empty search_path does not reach this session.
SELECT to_regclass('movie.movies') IS NULL AS needs_load \gset
\if :needs_load
\! gunzip -c 03-aurora-ml/data/movies.sql.gz | psql -X -q -1 -v ON_ERROR_STOP=1
\endif

ALTER TABLE movie.movies ADD COLUMN IF NOT EXISTS movie_embedding vector(1024);

\i 03-aurora-ml/data/functions.sql

CALL movie.generate_movie_embeddings();

-- Build the index after the embeddings exist. If you change the embedding model, drop it and
-- recreate it.
CREATE INDEX IF NOT EXISTS movies_embedding_hnsw_idx
        ON movie.movies
        USING hnsw (movie_embedding vector_cosine_ops);
