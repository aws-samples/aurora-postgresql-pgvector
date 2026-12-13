"""The ``retrieve_from_knowledge_base`` agent tool: search an Amazon Bedrock Knowledge Base.

The Knowledge Base manages ingestion, chunking and the vector index itself. This tool only sends
the question to the ``Retrieve`` API of the Knowledge Base named by ``KB_ID`` and maps the
passages it returns.

``kb_problem`` checks only that ``KB_ID`` looks like an ID, so the lab check stays cheap. After
the sync in Lab 2, task 3, run the separate retrieval check from the repository root:

    uv run python -m workshop_common.tools.kb

It proves, in order, that exactly one Knowledge Base has the lab's name and ``KB_ID`` selects it,
that it uses this stack's service role, Aurora cluster and table, that the latest sync of its data
source completed with no failed document, and that the lab's question retrieves a passage from
the PostgreSQL 16 release notes in this stack's bucket that names a VACUUM option new in
PostgreSQL 16. It stops at the first step that fails and prints the fix. It only reads: it calls
``ListKnowledgeBases``, ``GetKnowledgeBase``, ``ListDataSources``, ``ListIngestionJobs`` and
``Retrieve``.
"""

import functools
import os
import re
import sys
from collections.abc import Callable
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
from workshop_common.restart import REFRESH_SETTINGS, RESTART_WITH, restart_with

MIN_RESULTS = 1
MAX_RESULTS = 10
NO_KB_ID = "KB_ID is not set, so no Knowledge Base is selected"
KB_NAME = "aurora-pg-demo-kb"
EXPORT_KB_ID = (
    "export KB_ID=$(aws bedrock-agent list-knowledge-bases --output json --query "
    f"\"knowledgeBaseSummaries[?name=='{KB_NAME}'].knowledgeBaseId\" | "
    "jq -er 'if length > 1 then error(\"Duplicate names\") else .[0] // \"None\" end')"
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
# What the retrieval check expects of the lab's Knowledge Base (Lab 2, tasks 2 and 3).
LAB2_QUESTION = "Which VACUUM options are new in PostgreSQL 16?"
RELEASE_NOTES = "postgresql-16-US.pdf"
KB_ROLE_NAME = "AmazonBedrockExecutionRoleForKnowledgeBase_pgvector"
KB_TABLE = "public.bedrock_kb"
DATA_SOURCE_NAME = "kb-s3-data-source"
# The VACUUM options that the PostgreSQL 16 release notes name as new; a test reads each one from
# the PDF in 02-agentic-rag/data.
NEW_VACUUM_OPTIONS = (
    "BUFFER_USAGE_LIMIT", "PROCESS_MAIN", "SKIP_DATABASE_STATS", "ONLY_DATABASE_STATS",
)  # fmt: skip
VERIFY_RESULTS = 5
STACK_CLUSTER_ARN = re.compile(r"^arn:aws[\w-]*:rds:[a-z0-9-]+:(?P<account>\d{12}):cluster:[\w-]+$")
OPTION_PATTERN = re.compile(r"\b(" + "|".join(NEW_VACUUM_OPTIONS) + r")\b")
PASS = "\u2705"
FAIL = "\u274c"
RUNNING_SYNC = frozenset({"STARTING", "IN_PROGRESS", "STOPPING"})
CLUSTER_FIX = (
    "The workshop stack creates the cluster, and `workshop-refresh-env` writes its ARN to "
    "~/.workshop/pg-env.sh. " + restart_with(REFRESH_SETTINGS)
)
NOT_THIS_STACK_FIX = (
    "Do not reuse it: it belongs to another stack or project. Check that this terminal uses the "
    "workshop's account and Region. Delete or rename that Knowledge Base only if it is yours, "
    "then create aurora-pg-demo-kb again in Lab 2, task 3, section 1."
)
SYNC_FIX = (
    "In the Amazon Bedrock console, open aurora-pg-demo-kb, then the data source "
    "kb-s3-data-source. In Sync history, choose View warnings and fix what they name, then choose "
    "Sync and run this check again when the sync is Complete."
)
NO_PASSAGE_FIX = (
    "Check that Lab 2, task 2 uploaded postgresql-16-US.pdf to the stack's bucket and that the "
    "sync in task 3 scanned it, then run this check again."
)
NO_OPTION_FIX = (
    "The upload and the sync worked, because the passages came from the release notes, but none "
    "of the best five names an option. Check that the Knowledge Base embeds with Titan Text "
    "Embeddings V2 at 1024 dimensions and that kb-s3-data-source keeps the default chunking, as "
    "Lab 2, task 3, section 1 sets them. Then sync it again and run this check again."
)
KB_NOT_READY = ("CREATING", "UPDATING")
KB_NOT_READY_FIX = "Wait until it is ACTIVE, then run this check again."
KB_FAILED_FIX = (
    "It cannot answer in this state. Open aurora-pg-demo-kb in the Amazon Bedrock console and "
    "read the failure details. If it is yours, delete it and create it again in Lab 2, task 3, "
    "section 1, which sets KB_ID again, then run this check again."
)
WRONG_SOURCE_FIX = (
    "Point kb-s3-data-source at the bucket the stack created (Lab 2, task 3, section 1, step 3), "
    "upload postgresql-16-US.pdf to it (task 2, section 3), sync again and run this check again."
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


Step = tuple[str, str | dict[str, str]]


def _aws_problem(call: str, error: BotoCoreError | ClientError) -> dict[str, str]:
    """Return the ``{"error", "fix"}`` for an AWS call the retrieval check made that failed.

    A refusal names the operation AWS reports; an error before AWS answered names ``call``.
    """
    if isinstance(error, ClientError):
        call = error.operation_name or call
        details = error.response.get("Error", {})
        code = str(details.get("Code") or "no error code")
        message = str(details.get("Message") or "").strip().rstrip(".")
        detail = f"{code}: {message}" if message else code
        permission = (
            f"Allow the AWS identity in use to call bedrock:{call}, then try again. If it uses "
            "temporary credentials, they may have expired. " + CREDENTIALS_FIX
        )
        fix = {**LISTING_FIX_BY_CODE, "AccessDeniedException": permission}.get(code, OTHER_FIX)
    else:
        detail = f"{type(error).__name__}: {str(error).strip().rstrip('.')}"
        fix = _sdk_fix(error)
    return {"error": f"the {call} call in {region_or_unknown()} failed ({detail})", "fix": fix}


def _stack() -> dict[str, str] | None:
    """Return the cluster ARN and account of this stack, from ``DB_CLUSTER_ARN``."""
    cluster_arn = os.environ.get("DB_CLUSTER_ARN", "").strip()
    match = STACK_CLUSTER_ARN.match(cluster_arn)
    return {"cluster_arn": cluster_arn, **match.groupdict()} if match else None


def _bare_id(kb_id: str) -> str:
    return kb_id.rsplit("/", 1)[-1]


def find_knowledge_base() -> Step:
    """Return the Knowledge Base step: exactly one has the lab's name, and ``KB_ID`` selects it."""
    problem = kb_problem()
    if problem:
        return "Knowledge Base", problem
    kb_id = _bare_id(os.environ["KB_ID"].strip())
    pages = agent_client().get_paginator("list_knowledge_bases").paginate()
    named = [s["knowledgeBaseId"] for page in pages for s in page["knowledgeBaseSummaries"]
             if s["name"] == KB_NAME]  # fmt: skip
    where = region_or_unknown()
    if len(named) > 1:
        error = f"{len(named)} Knowledge Bases in {where} are named {KB_NAME}"
        return "Knowledge Base", {"error": error, "fix": NOT_THIS_STACK_FIX}
    if named != [kb_id]:
        found = f"it is {named[0]}" if named else f"{where} has none of that name"
        error = f"KB_ID is {kb_id}, but {found}"
        return "Knowledge Base", {"error": error, "fix": lookup_fix()}
    return "Knowledge Base", f"{KB_NAME} is KB_ID {kb_id}"


def _ownership_errors(knowledge_base: dict[str, Any], stack: dict[str, str]) -> list[str]:
    role_arn = knowledge_base.get("roleArn", "")
    rds = knowledge_base.get("storageConfiguration", {}).get("rdsConfiguration", {})
    errors = []
    if role_arn.split(":")[4:5] != [stack["account"]] or not role_arn.endswith(f"/{KB_ROLE_NAME}"):
        errors.append(f"its service role is {role_arn or 'not set'}, not {KB_ROLE_NAME}")
    if rds.get("resourceArn") != stack["cluster_arn"]:
        errors.append(f"it stores vectors in {rds.get('resourceArn') or 'no Aurora cluster'}")
    if rds.get("tableName") != KB_TABLE:
        errors.append(f"its table is {rds.get('tableName') or 'not set'}, not {KB_TABLE}")
    return errors


def check_ownership(kb_id: str, stack: dict[str, str] | None) -> Step:
    """Return the owner step: it is active and uses this stack's role, cluster and table."""
    if stack is None:
        error = "DB_CLUSTER_ARN is not set to an Aurora cluster ARN, so this stack is unknown"
        return "Owner", {"error": error, "fix": CLUSTER_FIX}
    knowledge_base = agent_client().get_knowledge_base(knowledgeBaseId=kb_id)["knowledgeBase"]
    status = knowledge_base["status"]
    if status != "ACTIVE":
        fix = KB_NOT_READY_FIX if status in KB_NOT_READY else KB_FAILED_FIX
        return "Owner", {"error": f"{KB_NAME} is {status}, not ACTIVE", "fix": fix}
    errors = _ownership_errors(knowledge_base, stack)
    if errors:
        error = f"{KB_NAME} is not this stack's: " + "; ".join(errors)
        return "Owner", {"error": error, "fix": NOT_THIS_STACK_FIX}
    return "Owner", (
        f"it uses this stack's service role, the cluster in DB_CLUSTER_ARN and {KB_TABLE}"
    )


def _sync_problem(job: dict[str, Any]) -> dict[str, str] | None:
    status = job["status"]
    stats = job.get("statistics", {})
    failed = stats.get("numberOfDocumentsFailed", 0)
    if status in RUNNING_SYNC:
        error = f"the latest sync of {DATA_SOURCE_NAME} is {status}"
        return {"error": error, "fix": "Wait until it is COMPLETE, then run this check again."}
    if status != "COMPLETE" or failed:
        documents = f"{failed} failed document" + ("" if failed == 1 else "s")
        error = f"the latest sync of {DATA_SOURCE_NAME} is {status}, with {documents}"
        return {"error": error, "fix": SYNC_FIX}
    if not stats.get("numberOfDocumentsScanned"):
        error = f"the latest sync of {DATA_SOURCE_NAME} scanned no document"
        return {"error": error, "fix": NO_PASSAGE_FIX}
    return None


def check_sync(kb_id: str) -> Step:
    """Return the sync step: the data source's latest sync completed with no failed document."""
    pages = agent_client().get_paginator("list_data_sources").paginate(knowledgeBaseId=kb_id)
    sources = [s["dataSourceId"] for page in pages for s in page["dataSourceSummaries"]
               if s["name"] == DATA_SOURCE_NAME]  # fmt: skip
    if len(sources) != 1:
        error = f"{KB_NAME} has {len(sources)} data sources named {DATA_SOURCE_NAME}, not one"
        return "Sync", {"error": error, "fix": WRONG_SOURCE_FIX}
    jobs = agent_client().list_ingestion_jobs(
        knowledgeBaseId=kb_id,
        dataSourceId=sources[0],
        sortBy={"attribute": "STARTED_AT", "order": "DESCENDING"},
        maxResults=1,
    )["ingestionJobSummaries"]
    if not jobs:
        error = f"{DATA_SOURCE_NAME} has never been synced"
        return "Sync", {"error": error, "fix": SYNC_FIX}
    problem = _sync_problem(jobs[0])
    if problem:
        return "Sync", problem
    scanned = jobs[0]["statistics"]["numberOfDocumentsScanned"]
    return "Sync", f"the latest sync of {DATA_SOURCE_NAME} is COMPLETE: {scanned} scanned, 0 failed"


def check_retrieval(kb_id: str, stack: dict[str, str]) -> Step:
    """Return the retrieval step: the lab's question finds a release-notes passage with an option.

    The passage must come from ``RELEASE_NOTES`` in this stack's bucket,
    ``knowledgebase-<account>``, and name one of ``NEW_VACUUM_OPTIONS``.
    """
    response = agent_runtime_client().retrieve(
        knowledgeBaseId=kb_id,
        retrievalQuery={"text": LAB2_QUESTION},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": VERIFY_RESULTS}},
    )
    hits = [hit for hit in response["retrievalResults"] if hit.get("content", {}).get("text")]
    if not hits:
        error = "the question returned no passages"
        return "Retrieval", {"error": error, "fix": NO_PASSAGE_FIX}
    expected = f"s3://knowledgebase-{stack['account']}/{RELEASE_NOTES}"
    sources = sorted({_source_uri(hit.get("location", {})) or "no source" for hit in hits})
    if expected not in sources:
        error = f"no passage came from {expected}, only from {', '.join(sources)}"
        return "Retrieval", {"error": error, "fix": WRONG_SOURCE_FIX}
    for hit in hits:
        found = OPTION_PATTERN.search(hit["content"]["text"])
        if found and _source_uri(hit.get("location", {})) == expected:
            return "Retrieval", f"a passage from {expected} names {found.group(1)}"
    error = f"the passages from {expected} name none of {', '.join(NEW_VACUUM_OPTIONS)}"
    return "Retrieval", {"error": error, "fix": NO_OPTION_FIX}


def _guarded(call: str, step: Callable[[], Step], label: str) -> Step:
    try:
        return step()
    except (BotoCoreError, ClientError) as error:
        return label, _aws_problem(call, error)


def verify_retrieval() -> list[Step]:
    """Run the retrieval check's steps in order and stop after the first that fails.

    Returns:
        ``(label, outcome)`` for each step that ran: a string when it passed, or the
        ``{"error", "fix"}`` of the step that failed, which is the last one.
    """
    stack = _stack()
    kb_id = _bare_id(os.environ.get("KB_ID", "").strip())
    steps = [
        ("ListKnowledgeBases", find_knowledge_base, "Knowledge Base"),
        ("GetKnowledgeBase", lambda: check_ownership(kb_id, stack), "Owner"),
        ("ListIngestionJobs", lambda: check_sync(kb_id), "Sync"),
        ("Retrieve", lambda: check_retrieval(kb_id, stack), "Retrieval"),
    ]
    done: list[Step] = []
    for call, step, label in steps:
        done.append(_guarded(call, step, label))
        if not isinstance(done[-1][1], str):
            break
    return done


def main() -> int:
    """Print one line per step of the retrieval check; return 0 when every step passed, else 1."""
    try:
        where = region()
    except RuntimeError:
        print(f"{FAIL} AWS Region: no AWS Region is set. Fix: {NO_REGION_FIX}")
        return 1
    print(f'Checking {KB_NAME} in {where} with the Lab 2 question "{LAB2_QUESTION}"')
    steps = verify_retrieval()
    for label, outcome in steps:
        if isinstance(outcome, str):
            print(f"{PASS} {label}: {outcome}.")
        else:
            print(f"{FAIL} {label}: {outcome['error']}. Fix: {outcome['fix']}")
    if isinstance(steps[-1][1], str) and len(steps) == 4:
        print("The Knowledge Base answers the Lab 2 question from the PostgreSQL 16 release notes.")
        return 0
    print(f"Not verified. Fix the {FAIL} line, then run this check again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
