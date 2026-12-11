"""The ``retrieve_from_knowledge_base`` agent tool: search an Amazon Bedrock Knowledge Base.

The Knowledge Base manages ingestion, chunking and the vector index itself. This tool only sends
the question to the ``Retrieve`` API of the Knowledge Base named by ``KB_ID`` and maps the
passages it returns.
"""

import functools
import os
import re
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from strands import tool

from workshop_common.bedrock import (
    BUSY_FIX,
    CREDENTIAL_CODES,
    CREDENTIAL_ERRORS,
    CREDENTIALS_FIX,
    NETWORK_ERRORS,
    NETWORK_FIX,
    NO_REGION_FIX,
    OTHER_FIX,
    client_config,
    region,
    region_or_unknown,
)
from workshop_common.restart import RESTART_WITH

MIN_RESULTS = 1
MAX_RESULTS = 10
NO_KB_ID = "KB_ID is not set, so no Knowledge Base is selected"
KB_NAME = "aurora-pg-demo-kb"
EXPORT_KB_ID = (
    "export KB_ID=$(aws bedrock-agent list-knowledge-bases --output text --query "
    f"\"knowledgeBaseSummaries[?name=='{KB_NAME}'].knowledgeBaseId | [0]\")"
)
# The page section that sets KB_ID for a Knowledge Base that already exists.
SET_KB_ID_SECTION = "Lab 2, task 3, section 4 (Set `KB_ID` in a new terminal)"
LISTING_PERMISSION_FIX = (
    "Allow the AWS identity in use to call bedrock:ListKnowledgeBases, then try again. If it "
    "uses temporary credentials, they may have expired. " + CREDENTIALS_FIX
)
# The fix for each error code AWS can return when it refuses to list the Knowledge Bases.
LISTING_FIX_BY_CODE = {
    **dict.fromkeys(CREDENTIAL_CODES, CREDENTIALS_FIX),
    "AccessDeniedException": LISTING_PERMISSION_FIX,
    "ThrottlingException": BUSY_FIX,
}
# The lookup prints None when no Knowledge Base has that name, so KB_ID can be "None".
NOT_SET = frozenset({"", "None"})
# The knowledgeBaseId the Retrieve API accepts: an ID or a Knowledge Base ARN. Botocore checks
# only its length, so a value it does not match would fail at AWS, not here.
KB_ID_PATTERN = re.compile(
    r"^[0-9a-zA-Z]{10}$|^arn:aws(-[^:]+)?:bedrock:[a-z0-9-]{1,20}:[0-9]{12}"
    r":knowledge-base/[0-9a-zA-Z]{10}$"
)


def lookup_fix() -> str:
    """Return the fix for a missing or wrong ``KB_ID``: the lookup command, with the Region."""
    where = region_or_unknown()
    return (
        f"In Lab 2, task 3, create the Knowledge Base {KB_NAME} in {where}. Then, "
        + RESTART_WITH.format(command=f"`{EXPORT_KB_ID}`")
        + f". The lookup sets KB_ID to None when {where} has no Knowledge Base of that name."
    )


def not_set_here_problem() -> dict[str, str]:
    """Return the ``{"error", "fix"}`` for a Knowledge Base that exists while ``KB_ID`` is unset.

    The lookup found the Knowledge Base, so the fix sets ``KB_ID`` in this terminal, as the page
    section ``SET_KB_ID_SECTION`` does, and does not say to create it.

    Returns:
        The error, which names the Knowledge Base and the Region, and the fix.
    """
    where = region_or_unknown()
    return {
        "error": f"the Knowledge Base {KB_NAME} exists in {where}, but KB_ID is not set in this "
        "terminal",
        "fix": f"Set it as {SET_KB_ID_SECTION} shows: "
        + RESTART_WITH.format(command=f"`{EXPORT_KB_ID}`")
        + ".",
    }


def kb_problem() -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` when ``KB_ID`` is not a usable ID, else None.

    An unset, empty or "None" ``KB_ID`` is not set. Any other value must be an ID or ARN that
    the Retrieve API accepts (``KB_ID_PATTERN``).
    """
    kb_id = os.environ.get("KB_ID", "").strip()
    if kb_id in NOT_SET:
        return {"error": NO_KB_ID, "fix": lookup_fix()}
    if not KB_ID_PATTERN.match(kb_id):
        error = f"KB_ID is '{kb_id}', which is not a Knowledge Base ID"
        return {"error": error, "fix": lookup_fix()}
    return None


@functools.cache
def agent_runtime_client():
    """Return the shared bedrock-agent-runtime client in the model's Region."""
    return boto3.client("bedrock-agent-runtime", region_name=region(), config=client_config())


@functools.cache
def agent_client():
    """Return the shared bedrock-agent client in the model's Region."""
    return boto3.client("bedrock-agent", region_name=region(), config=client_config())


def knowledge_base_exists() -> bool:
    """Return True when the Region has a Knowledge Base named ``KB_NAME``.

    It lists every page of the Region's Knowledge Bases, as the lookup in ``EXPORT_KB_ID`` does.

    Returns:
        Whether one of them is named ``KB_NAME``.

    Raises:
        RuntimeError: If no AWS Region is set.
        botocore.exceptions.BotoCoreError: If the call cannot be made, such as without
            credentials.
        botocore.exceptions.ClientError: If AWS refuses the call, such as without
            ``bedrock:ListKnowledgeBases``.
    """
    pages = agent_client().get_paginator("list_knowledge_bases").paginate()
    return any(
        summary["name"] == KB_NAME for page in pages for summary in page["knowledgeBaseSummaries"]
    )


def listing_problem(error: RuntimeError | BotoCoreError | ClientError) -> dict[str, str]:
    """Return the ``{"error", "fix"}`` for a failed ``knowledge_base_exists`` call.

    The error names the lookup and keeps the AWS error code and message. The fix is the one for
    that failure: the Region, the credentials, the permission, the network or a busy service. It
    never says to create the Knowledge Base, because the lookup did not show that it is missing.

    Args:
        error: What ``knowledge_base_exists`` raised.

    Returns:
        The error and the fix.
    """
    if isinstance(error, RuntimeError):
        return {
            "error": "KB_ID is not set, and the Knowledge Bases cannot be listed without an AWS "
            "Region",
            "fix": NO_REGION_FIX,
        }
    if isinstance(error, ClientError):
        details = error.response.get("Error", {})
        code = str(details.get("Code") or "no error code")
        message = str(details.get("Message") or "").strip().rstrip(".")
        detail = f"{code}: {message}" if message else code
        fix = LISTING_FIX_BY_CODE.get(code, OTHER_FIX)
    else:
        detail = f"{type(error).__name__}: {str(error).strip().rstrip('.')}"
        fix = _sdk_fix(error)
    where = region_or_unknown()
    return {
        "error": f"KB_ID is not set, and listing the Knowledge Bases in {where} to find {KB_NAME} "
        f"failed ({detail})",
        "fix": fix,
    }


def _sdk_fix(error: BotoCoreError) -> str:
    """Return the fix for a botocore error raised before AWS answered."""
    if isinstance(error, CREDENTIAL_ERRORS):
        return CREDENTIALS_FIX
    if isinstance(error, NETWORK_ERRORS):
        return NETWORK_FIX
    return OTHER_FIX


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
        ``error`` and ``fix`` when the query is blank, ``KB_ID`` is not set or not an ID, or the
        Knowledge Base does not exist.
    """
    if not query.strip():
        return {"error": "the query is blank", "fix": "Pass a non-empty search phrase."}
    problem = kb_problem()
    if problem:
        return problem
    knowledge_base_id = os.environ["KB_ID"].strip()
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
            "fix": lookup_fix(),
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
