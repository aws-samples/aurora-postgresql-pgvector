"""Embed every movie inside Aurora, with several database sessions working at once.

Run from the repository root, after `source ~/.workshop/pg-env.sh` and `psql -f
03-aurora-ml/setup.sql`:

    uv run python 03-aurora-ml/fill_embeddings.py --workers 4

Each worker opens its own connection and calls `movie.generate_movie_embeddings`. The procedure
takes its movies with `FOR UPDATE SKIP LOCKED`, so workers never repeat or wait for each other,
and it only embeds movies whose `movie_embedding` is still NULL. Run the script again after an
interruption or a failure and it continues where it stopped; on a finished table it makes no
Bedrock call. Aurora calls Amazon Bedrock for every movie, so more workers finish sooner until
Bedrock throttles; the procedure retries a throttled call with a growing wait.

Ctrl-C stops the script at once with status 130. Each database session it started does not
see that until it reports progress at the end of a batch, so it still finishes and commits up to
two more batches of 25 movies (two over a network connection, one over a local socket).
"""

import argparse
import sys
import threading
import time

import psycopg

from workshop_common.db import connect
from workshop_common.redaction import redacted_error

DEFAULT_WORKERS = 4
MAX_WORKERS = 8
BATCH_SIZE = 25
MAX_ATTEMPTS = 4
BACKOFF_SECONDS = 2
PROGRESS_SECONDS = 5

PROCEDURE_SQL = (
    "SELECT to_regprocedure('movie.generate_movie_embeddings(integer,integer,double precision)')"
)
PROGRESS_SQL = "SELECT count(movie_embedding), count(*) FROM movie.movies"
FILL_SQL = "CALL movie.generate_movie_embeddings(%s, %s, %s)"
STOPPED = "Stopped. Finished movies are kept; run the script again to continue."


def _worker_count(text: str) -> int:
    try:
        workers = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if not 1 <= workers <= MAX_WORKERS:
        raise argparse.ArgumentTypeError(f"workers must be from 1 to {MAX_WORKERS}, got {workers}")
    return workers


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed the movies inside Aurora in parallel.")
    parser.add_argument(
        "--workers",
        type=_worker_count,
        default=DEFAULT_WORKERS,
        help=f"parallel database sessions, 1 to {MAX_WORKERS} (default {DEFAULT_WORKERS})",
    )
    return parser.parse_args(argv)


def _fill(failures: list[str]) -> None:
    """Run the fill procedure on its own connection and record a failure instead of raising."""
    try:
        with connect() as conn:
            conn.execute(FILL_SQL, (BATCH_SIZE, MAX_ATTEMPTS, BACKOFF_SECONDS))
    except psycopg.Error as error:
        failures.append(redacted_error(error).strip() or type(error).__name__)


def _report_progress(done: threading.Event, started: float) -> None:
    """Print embedded/total every few seconds until ``done`` is set, or say why it stopped.

    Only the progress lines stop: the workers go on, and the result follows when they finish.
    """
    try:
        with connect() as conn:
            while not done.wait(PROGRESS_SECONDS):
                embedded, total = conn.execute(PROGRESS_SQL).fetchone()
                elapsed = time.monotonic() - started
                print(f"embedded {embedded}/{total}  ({elapsed:.0f} s)", flush=True)
    except psycopg.Error as error:
        reason = redacted_error(error)
        print(f"progress stopped, but the fill goes on: {reason}", file=sys.stderr, flush=True)


def _run_workers(workers: int, started: float) -> list[str]:
    failures: list[str] = []
    done = threading.Event()
    reporter = threading.Thread(target=_report_progress, args=(done, started), daemon=True)
    threads = [
        threading.Thread(target=_fill, args=(failures,), daemon=True) for _ in range(workers)
    ]
    reporter.start()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    done.set()
    reporter.join()
    return failures


def main(argv: list[str] | None = None) -> int:
    """Fill the embeddings with the requested number of workers.

    Returns:
        0 when every movie has an embedding, 1 when a worker failed or movies are left, 130
        after Ctrl-C.
    """
    workers = _parse(argv).workers
    try:
        return _fill_all(workers)
    except KeyboardInterrupt:
        print(STOPPED, file=sys.stderr)
        return 130


def _fill_all(workers: int) -> int:
    """Run the workers, report the result and return the exit status ``main`` describes.

    The workers are daemon threads, so a Ctrl-C in ``main`` does not wait for their calls.
    """
    try:
        with connect() as conn:
            if not conn.execute(PROCEDURE_SQL).fetchone()[0]:
                print(
                    "movie.generate_movie_embeddings does not exist. "
                    "Run `psql -f 03-aurora-ml/setup.sql` first.",
                    file=sys.stderr,
                )
                return 1
            before = conn.execute(PROGRESS_SQL).fetchone()
        if not before[1]:
            print(
                "movie.movies is empty. Check the import in 03-aurora-ml/setup.sql "
                "before starting the workers.",
                file=sys.stderr,
            )
            return 1
        print(f"embedded {before[0]}/{before[1]} before this run; starting {workers} workers")
        started = time.monotonic()
        failures = _run_workers(workers, started)
        with connect() as conn:
            embedded, total = conn.execute(PROGRESS_SQL).fetchone()
    except (RuntimeError, psycopg.Error) as error:
        print(f"could not fill the embeddings: {redacted_error(error)}", file=sys.stderr)
        return 1
    elapsed = time.monotonic() - started
    print(f"embedded {embedded}/{total} in {elapsed:.1f} s with {workers} workers")
    for failure in failures:
        print(f"worker failed: {failure}", file=sys.stderr)
    if not total:
        print("movie.movies is empty. Check the movie import.", file=sys.stderr)
        return 1
    if failures or embedded < total:
        print(
            f"{total - embedded} movies have no embedding. Run this script again to continue.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
