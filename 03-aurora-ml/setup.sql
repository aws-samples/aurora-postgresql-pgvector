-- Lab 3 setup: Aurora ML, the movie data, the embedding column, the functions and an HNSW index.
--
-- Run from the repository root, with the PG* variables loaded (source ~/.workshop/pg-env.sh):
--
--     psql -f 03-aurora-ml/setup.sql
--
-- Safe to run again. The data loads only when movie.movies does not exist, and every other
-- statement is a no-op or a replacement that keeps the data.
--
-- This file does not embed the movies. That takes one Amazon Bedrock call per movie (9,985 on a
-- fresh load), so it runs separately and can run in the background:
--
--     uv run python 03-aurora-ml/fill_embeddings.py --workers 4
--
-- The README shows how to call the fill procedure from psql instead.

\set ON_ERROR_STOP on
-- The IF EXISTS and IF NOT EXISTS statements answer with a NOTICE ("... does not exist,
-- skipping") that is not an error. This session, the included files with it, shows only
-- warnings and errors.
SET client_min_messages = warning;

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS aws_ml CASCADE;

-- The dump creates the schema and tables. It runs in its own psql, in one transaction, so a
-- failed load leaves nothing behind and its empty search_path does not reach this session.
SELECT to_regclass('movie.movies') IS NULL AS needs_load \gset
\if :needs_load
-- A pipe reports the status of psql even if gunzip stopped early. Check the entire
-- archive first, then make a shell failure stop this parent psql session too.
\! gzip -t 03-aurora-ml/data/movies.sql.gz && gunzip -c 03-aurora-ml/data/movies.sql.gz | psql -X -q -1 -v ON_ERROR_STOP=1
\if :SHELL_ERROR
DO $$ BEGIN
    RAISE EXCEPTION 'Movie import failed. Check the archive and the preceding errors before retrying setup.';
END $$;
\endif
\endif

ALTER TABLE movie.movies ADD COLUMN IF NOT EXISTS movie_embedding vector(1024);

\i 03-aurora-ml/data/functions.sql

-- The index exists before the vectors do: HNSW skips NULL vectors and indexes each one as the
-- fill writes it. If you change the embedding model, drop the index and recreate it.
CREATE INDEX IF NOT EXISTS movies_embedding_hnsw_idx
        ON movie.movies
        USING hnsw (movie_embedding vector_cosine_ops);
