-- Lab 3 functions. Run by setup.sql, or by hand: psql -f 03-aurora-ml/data/functions.sql
-- They call Amazon Bedrock from inside Aurora with the aws_bedrock functions of the aws_ml
-- extension: invoke_model_get_embeddings (returns float8[]) and invoke_model (returns text).

-- Embeds the search text inside Aurora and returns the six nearest movies by cosine distance.
CREATE OR REPLACE FUNCTION movie.get_top6_movies(search_query text) RETURNS TABLE(
                id bigint,
                title text,
                poster text,
                overview text
        ) LANGUAGE plpgsql AS $$
DECLARE
v vector(1024);
BEGIN
EXECUTE $x$
SELECT aws_bedrock.invoke_model_get_embeddings(
                model_id := 'amazon.titan-embed-text-v2:0',
                content_type := 'application/json',
                json_key := 'embedding',
                model_input := $1::text
        ) $x$ INTO v USING jsonb_build_object('inputText', search_query, 'dimensions', 1024, 'normalize', true)::text;
RETURN QUERY
SELECT m.id,
        m.title,
        m.poster,
        m.overview
FROM movie.movies m
ORDER BY m.movie_embedding <=>v
LIMIT 6;
END $$;

-- Fills movie.movies.movie_embedding, one aws_bedrock call per movie that has none yet.
-- It commits after every batch, so an interrupted run keeps its finished batches and the next
-- CALL continues with the movies that are still NULL. Every movie is embedded, including those
-- with no credits or no overview.
DROP PROCEDURE IF EXISTS movie.generate_movie_embeddings(bigint);
CREATE OR REPLACE PROCEDURE movie.generate_movie_embeddings(p_batch_size integer DEFAULT 100)
LANGUAGE plpgsql AS $$
DECLARE r record;
v vector(1024);
v_done integer;
v_remaining bigint;
BEGIN
IF p_batch_size < 1 THEN
        RAISE EXCEPTION 'p_batch_size must be at least 1, got %', p_batch_size;
END IF;
LOOP
        v_done := 0;
        FOR r IN
        SELECT m.id,
                coalesce(
                        nullif(
                                btrim(
                                        regexp_replace(
                                                concat_ws(
                                                        ' ',
                                                        m.title,
                                                        m.overview,
                                                        array_to_string(m.keywords, ' '),
                                                        array_to_string(m.genre_id, ' '),
                                                        (
                                                                SELECT string_agg(c.person->>'name', ' , ' ORDER BY c.position)
                                                                FROM jsonb_array_elements(m.credits) WITH ORDINALITY AS c(person, position)
                                                        )
                                                ),
                                                '\s+',
                                                ' ',
                                                'g'
                                        )
                                ),
                                ''
                        ),
                        'Untitled movie'
                ) AS doc
        FROM movie.movies m
        WHERE m.movie_embedding IS NULL
        ORDER BY m.id
        LIMIT p_batch_size LOOP
                EXECUTE $x$
                SELECT aws_bedrock.invoke_model_get_embeddings(
                                model_id := 'amazon.titan-embed-text-v2:0',
                                content_type := 'application/json',
                                json_key := 'embedding',
                                model_input := $1::text
                        ) $x$ INTO v USING jsonb_build_object('inputText', r.doc, 'dimensions', 1024, 'normalize', true)::text;
                IF v IS NULL THEN
                        RAISE EXCEPTION 'aws_bedrock returned no embedding for movie %', r.id;
                END IF;
                UPDATE movie.movies SET movie_embedding = v WHERE id = r.id;
                v_done := v_done + 1;
        END LOOP;
        COMMIT;
        SELECT count(*) INTO v_remaining FROM movie.movies WHERE movie_embedding IS NULL;
        RAISE NOTICE 'embedded % movies in this batch, % left', v_done, v_remaining;
        EXIT WHEN v_done < p_batch_size;
END LOOP;
END $$;

-- Summarizes the reviews of one movie with Claude, inside Aurora, and returns the summary text.
-- The request carries only anthropic_version, max_tokens and messages. The reply holds content
-- blocks of several types, so the text is taken from the blocks whose type is 'text'.
DROP FUNCTION IF EXISTS movie.get_reviews_summary(bigint);
CREATE FUNCTION movie.get_reviews_summary(p_movieid bigint) RETURNS text AS $$
DECLARE v_response jsonb;
v_reviews text;
v_payload text;
v_text text;
BEGIN
SELECT regexp_replace(
                regexp_replace(
                        regexp_replace(string_agg(review, ' ' ORDER BY created, username), '\s+', ' ', 'g'),
                        '\s*/\s*10\y',
                        ' out of 10',
                        'g'
                ),
                '[^[:ascii:]]',
                '',
                'g'
        ) INTO v_reviews
FROM movie.reviews
WHERE id = p_movieid;
IF v_reviews IS NULL THEN
        RETURN 'No reviews are available for this movie.';
END IF;
v_payload := jsonb_build_object(
        'anthropic_version',
        'bedrock-2023-05-31',
        'max_tokens',
        4096,
        'messages',
        jsonb_build_array(
                jsonb_build_object(
                        'role',
                        'user',
                        'content',
                        'Please provide a summary of the following movie reviews: ' || v_reviews
                )
        )
)::text;
EXECUTE $q$
SELECT aws_bedrock.invoke_model(
                model_id := 'global.anthropic.claude-sonnet-5-5',
                content_type := 'application/json',
                accept_type := 'application/json',
                model_input := $1
        ) $q$ INTO v_response USING v_payload;
SELECT string_agg(b.block->>'text', E'\n\n' ORDER BY b.position) INTO v_text
FROM jsonb_array_elements(v_response->'content') WITH ORDINALITY AS b(block, position)
WHERE b.block->>'type' = 'text';
IF v_text IS NULL THEN
        RAISE EXCEPTION 'the model reply for movie % has no text block: %',
                p_movieid, left(v_response::text, 500);
END IF;
RETURN v_text;
END $$ LANGUAGE plpgsql;
