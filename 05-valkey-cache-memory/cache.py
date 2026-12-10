"""A semantic cache in Valkey: answers are found by the meaning of the question, not its text.

``SemanticCache.store`` keeps a question, its answer and the question's Titan Text Embeddings V2
vector in a hash named ``cache:<hash of the question>``. ``SemanticCache.lookup`` embeds a new
question and asks the ``semantic_cache`` vector index for the nearest stored question. When that
question is similar enough, its answer is a hit and no model call is needed.

Vector search needs Amazon ElastiCache for Valkey 9.0 or later (or a Valkey with the search
module).
"""

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from valkey.exceptions import ResponseError

from workshop_common.bedrock import embed
from workshop_common.pins import EMBEDDING_DIMENSIONS

INDEX_NAME = "semantic_cache"
KEY_PREFIX = "cache:"
DEFAULT_THRESHOLD = 0.90
DEFAULT_TTL_SECONDS = 3600
MISSING_INDEX_MESSAGES = ("not found", "unknown index", "no such index")
KNN_QUERY = "*=>[KNN 1 @embedding $vec AS distance]"


@dataclass(frozen=True)
class CachedAnswer:
    """A cache hit: the stored question and answer, and how close the new question was."""

    question: str
    answer: str
    similarity: float


def _vector_bytes(vector: list[float]) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class SemanticCache:
    """A question and answer cache searched by embedding similarity.

    Creating the cache creates the ``semantic_cache`` index when it does not exist yet.

    Args:
        client: A ``valkey.Valkey`` client (not ``decode_responses=True``: vectors are bytes).
        threshold: The lowest cosine similarity, above 0 and at most 1, that counts as a hit.
        ttl_seconds: How long a stored answer lives.

    Raises:
        ValueError: If ``threshold`` is not above 0 and at most 1.
    """

    def __init__(
        self,
        client: Any,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ):
        if not 0 < threshold <= 1:
            raise ValueError(f"threshold must be above 0 and at most 1, got {threshold}")
        self.client = client
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self._last_embedding: tuple[str, bytes] | None = None
        self._ensure_index()

    def lookup(self, question: str) -> CachedAnswer | None:
        """Return the stored answer to the most similar question, or None for a miss.

        Raises:
            ValueError: If ``question`` is blank.
        """
        reply = self.client.execute_command(
            "FT.SEARCH",
            INDEX_NAME,
            KNN_QUERY,
            "PARAMS",
            "2",
            "vec",
            self._embedding(question),
            "RETURN",
            "3",
            "question",
            "answer",
            "distance",
            "DIALECT",
            "2",
        )
        found = self._nearest(reply)
        if found is None or found.similarity < self.threshold:
            return None
        return found

    def store(self, question: str, answer: str) -> str:
        """Store an answer for ``question`` and return its key.

        Storing the same question again replaces the earlier answer.

        Raises:
            ValueError: If ``question`` is blank.
        """
        key = KEY_PREFIX + hashlib.sha256(question.encode()).hexdigest()
        pipeline = self.client.pipeline(transaction=False)
        pipeline.hset(
            key,
            mapping={
                "question": question,
                "answer": answer,
                "embedding": self._embedding(question),
            },
        )
        pipeline.expire(key, self.ttl_seconds)
        pipeline.execute()
        return key

    def _embedding(self, question: str) -> bytes:
        """Return the question's vector, reusing it for the lookup-then-store sequence."""
        if self._last_embedding and self._last_embedding[0] == question:
            return self._last_embedding[1]
        vector = _vector_bytes(embed(question))
        self._last_embedding = (question, vector)
        return vector

    def _nearest(self, reply: list) -> CachedAnswer | None:
        """Turn an ``FT.SEARCH`` reply (count, key, fields, ...) into the nearest hit."""
        if not reply or reply[0] == 0:
            return None
        fields = reply[2]
        values = {_text(fields[n]): _text(fields[n + 1]) for n in range(0, len(fields), 2)}
        similarity = min(1.0, round(1.0 - float(values["distance"]), 6))
        return CachedAnswer(values["question"], values["answer"], similarity)

    def _ensure_index(self) -> None:
        """Create the vector index unless it exists."""
        try:
            self.client.execute_command("FT.INFO", INDEX_NAME)
            return
        except ResponseError as error:
            if not any(text in str(error).lower() for text in MISSING_INDEX_MESSAGES):
                raise
        try:
            self.client.execute_command(
                "FT.CREATE", INDEX_NAME, "ON", "HASH", "PREFIX", "1", KEY_PREFIX,
                "SCHEMA", "question", "TEXT", "answer", "TEXT",
                "embedding", "VECTOR", "HNSW", "6", "TYPE", "FLOAT32",
                "DIM", str(EMBEDDING_DIMENSIONS), "DISTANCE_METRIC", "COSINE",
            )
        except ResponseError as error:
            if "already exists" not in str(error).lower():
                raise
