"""The ``retrieve_from_knowledge_base`` agent tool: search an Amazon Bedrock Knowledge Base.

The Knowledge Base manages ingestion, chunking and the vector index itself. This tool only sends
the question to the ``Retrieve`` API of the Knowledge Base named by ``KB_ID`` and maps the
passages it returns.
"""

import functools
import os
from typing import Any

import boto3
from botocore.exceptions import ClientError
from strands import tool

from workshop_common.bedrock import client_config, region
from workshop_common.db import AGENT_TERMINAL

MIN_RESULTS = 1
MAX_RESULTS = 10
NO_KB_ID = "KB_ID is not set, so no Knowledge Base is selected"
KB_NAME = "aurora-pg-demo-kb"
EXPORT_KB_ID = (
    "export KB_ID=$(aws bedrock-agent list-knowledge-bases --output text --query "
    f"\"knowledgeBaseSummaries[?name=='{KB_NAME}'].knowledgeBaseId | [0]\")"
)
UNSET_KB_FIX = (
    f"Create the Knowledge Base in Lab 2, task 3, then run `{EXPORT_KB_ID}` in {AGENT_TERMINAL}."
)


def kb_problem() -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` when ``KB_ID`` is not set, else None."""
    if os.environ.get("KB_ID"):
        return None
    return {"error": NO_KB_ID, "fix": UNSET_KB_FIX}


@functools.cache
def agent_runtime_client():
    """Return the shared bedrock-agent-runtime client in the model's Region."""
    return boto3.client("bedrock-agent-runtime", region_name=region(), config=client_config())


def _source_uri(location: dict[str, Any]) -> str | None:
    """Return the document URI or URL from a retrieval ``location``, or None if it has none."""
    for key in ("s3Location", "webLocation"):
        details = location.get(key) or {}
        uri = details.get("uri") or details.get("url")
        if uri:
            return uri
    return None


@tool
def retrieve_from_knowledge_base(query: str, k: int = 5) -> dict:
    """Search the Amazon Bedrock Knowledge Base by meaning.

    Use this for questions about the documents stored in the Knowledge Base's data source. Each
    result is a passage with the document it came from (``source_uri``) and a relevance
    ``score`` (higher is closer). Search again with different words when the results do not
    answer the question.

    Args:
        query: The question or topic to look for, in plain words.
        k: How many passages to return, clamped to 1 through 10.

    Returns:
        A dict with ``results``, a list of items with ``content``, ``source_uri`` and ``score``,
        plus ``skipped_non_text`` (a count) when some hits had no text, such as images; or
        ``error`` and ``fix`` when the query is blank, ``KB_ID`` is not set, or the Knowledge
        Base does not exist.
    """
    if not query.strip():
        return {"error": "the query is blank", "fix": "Pass a non-empty search phrase."}
    problem = kb_problem()
    if problem:
        return problem
    knowledge_base_id = os.environ["KB_ID"]
    limit = max(MIN_RESULTS, min(MAX_RESULTS, int(k)))
    try:
        response = agent_runtime_client().retrieve(
            knowledgeBaseId=knowledge_base_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": limit}},
        )
    except ClientError as error:
        if error.response["Error"]["Code"] != "ResourceNotFoundException":
            raise
        return {
            "error": f"the Knowledge Base {knowledge_base_id} was not found in this Region",
            "fix": UNSET_KB_FIX,
        }
    hits = response["retrievalResults"]
    text_hits = [hit for hit in hits if hit.get("content", {}).get("text")]
    result: dict[str, Any] = {
        "results": [
            {
                "content": hit["content"]["text"],
                "source_uri": _source_uri(hit.get("location", {})),
                "score": hit.get("score"),
            }
            for hit in text_hits
        ]
    }
    if len(text_hits) < len(hits):
        result["skipped_non_text"] = len(hits) - len(text_hits)
    return result
