"""Tests for the retrieve_from_knowledge_base tool and the lab 2 agent's tool list."""

import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import boto3
import botocore.session
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber
from pypdf import PdfReader

from workshop_common.tools import kb
from workshop_common.tools.kb import retrieve_from_knowledge_base

KB_ID = "ABCDEFGHIJ"
EXPORT_KB_ID = (
    "export KB_ID=$(aws bedrock-agent list-knowledge-bases --output json --query "
    "\"knowledgeBaseSummaries[?name=='aurora-pg-demo-kb'].knowledgeBaseId\" | "
    "jq -er 'if length > 1 then error(\"Duplicate names\") else .[0] // \"None\" end')"
)
LAB = "02-agentic-rag"
LOOKUP_FIX = (
    "In Lab 2, task 3, create the Knowledge Base aurora-pg-demo-kb in us-west-2. Then, in the "
    f"terminal that started this command or app, stop it, run `{EXPORT_KB_ID}`, then start it "
    "again. The lookup sets KB_ID to None when us-west-2 has no Knowledge Base of that name."
)


def _request(query: str, number: int) -> dict:
    return {
        "knowledgeBaseId": KB_ID,
        "retrievalQuery": {"text": query},
        "retrievalConfiguration": {"vectorSearchConfiguration": {"numberOfResults": number}},
    }


def _hit(text: str, location: dict, score: float) -> dict:
    return {"content": {"type": "TEXT", "text": text}, "location": location, "score": score}


S3 = {"type": "S3", "s3Location": {"uri": "s3://bucket/postgresql-16-US.pdf"}}


@pytest.fixture
def agent_runtime(monkeypatch):
    """Point the tool at a stubbed bedrock-agent-runtime client and set KB_ID."""
    client = boto3.client(
        "bedrock-agent-runtime",
        region_name="us-west-2",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    monkeypatch.setattr(kb, "agent_runtime_client", lambda: client)
    monkeypatch.setenv("KB_ID", KB_ID)
    with Stubber(client) as stubber:
        yield stubber


def test_retrieve_sends_the_exact_request_and_maps_the_response(agent_runtime):
    agent_runtime.add_response(
        "retrieve",
        {"retrievalResults": [_hit("VACUUM reclaims storage.", S3, 0.83)]},
        _request("Which VACUUM options are new in PostgreSQL 16?", 5),
    )
    result = retrieve_from_knowledge_base("Which VACUUM options are new in PostgreSQL 16?")

    assert result == {
        "results": [
            {
                "content": "VACUUM reclaims storage.",
                "source_uri": "s3://bucket/postgresql-16-US.pdf",
                "score": 0.83,
            }
        ]
    }
    agent_runtime.assert_no_pending_responses()
    json.dumps(result)


@pytest.mark.parametrize(("requested", "sent"), [(50, 10), (0, 1), (-1, 1), (3, 3)])
def test_k_is_clamped_between_1_and_10(agent_runtime, requested, sent):
    agent_runtime.add_response("retrieve", {"retrievalResults": []}, _request("q", sent))

    assert retrieve_from_knowledge_base("q", k=requested) == {"results": []}
    agent_runtime.assert_no_pending_responses()


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ({"type": "WEB", "webLocation": {"url": "https://a.example/doc"}}, "https://a.example/doc"),
        ({"type": "CUSTOM", "customDocumentLocation": {"id": "doc-7"}}, None),
    ],
)
def test_source_uri_follows_the_location_type(agent_runtime, location, expected):
    agent_runtime.add_response(
        "retrieve", {"retrievalResults": [_hit("text", location, 0.5)]}, _request("q", 5)
    )

    assert retrieve_from_knowledge_base("q")["results"][0]["source_uri"] == expected


def test_hits_without_text_are_skipped_and_counted(agent_runtime):
    image = {"content": {"type": "IMAGE", "byteContent": "AAAA"}, "location": S3, "score": 0.9}
    agent_runtime.add_response(
        "retrieve", {"retrievalResults": [image, _hit("kept", S3, 0.5)]}, _request("q", 5)
    )
    result = retrieve_from_knowledge_base("q")

    assert [item["content"] for item in result["results"]] == ["kept"]
    assert result["skipped_non_text"] == 1


def test_agent_runtime_client_uses_the_workshop_region(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    kb.agent_runtime_client.cache_clear()
    try:
        client = kb.agent_runtime_client()
    finally:
        kb.agent_runtime_client.cache_clear()

    assert client.meta.region_name == "eu-west-1"


@pytest.fixture
def no_client(monkeypatch):
    """Fail the test if the tool builds a bedrock-agent-runtime client."""

    def fail():
        raise AssertionError("no client may be built for this KB_ID")

    monkeypatch.setattr(kb, "agent_runtime_client", fail)


@pytest.mark.parametrize("value", [None, "", "   ", "None"])
@pytest.mark.usefixtures("no_client")
def test_an_unset_empty_or_none_kb_id_is_not_set_and_names_the_kb_and_the_region(
    monkeypatch, value
):
    """The lookup command prints None when no Knowledge Base of that name exists."""
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    if value is None:
        monkeypatch.delenv("KB_ID", raising=False)
    else:
        monkeypatch.setenv("KB_ID", value)

    result = retrieve_from_knowledge_base("anything")

    assert result == {
        "error": "KB_ID is not set, so no Knowledge Base is selected",
        "fix": LOOKUP_FIX,
    }


@pytest.mark.parametrize("value", ["kb-123", "ABCDEFGHI", "<your knowledge base id>"])
@pytest.mark.usefixtures("no_client")
def test_a_kb_id_that_is_not_an_id_returns_the_error_dict_before_botocore(monkeypatch, value):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("KB_ID", value)

    result = retrieve_from_knowledge_base("anything")

    assert result == {
        "error": f"KB_ID is '{value}', which is not a Knowledge Base ID",
        "fix": LOOKUP_FIX,
    }


@pytest.mark.parametrize("value", [
    "ABCDEFGHIJ",
    "arn:aws:bedrock:us-west-2:123456789012:knowledge-base/ABCDEFGHIJ",
])
def test_a_kb_id_or_arn_the_retrieve_api_accepts_is_set(monkeypatch, value):
    monkeypatch.setenv("KB_ID", value)

    assert kb.kb_problem() is None


def test_the_kb_id_pattern_is_the_retrieve_apis_own():
    model = botocore.session.get_session().get_service_model("bedrock-agent-runtime")
    shape = model.operation_model("Retrieve").input_shape.members["knowledgeBaseId"]

    assert kb.KB_ID_PATTERN.pattern == shape.metadata["pattern"]


def test_without_a_region_the_fix_says_your_region(monkeypatch, tmp_path):
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE", "KB_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))

    assert "aurora-pg-demo-kb in your Region" in kb.kb_problem()["fix"]


def test_the_lab_2_readme_exports_kb_id_with_the_same_command():
    readme = (Path(__file__).resolve().parent.parent / LAB / "README.md").read_text("utf-8")

    assert f"\n{EXPORT_KB_ID}\n" in readme
    assert "<your knowledge base id>" not in readme


def test_blank_query_returns_the_error_dict(agent_runtime):
    result = retrieve_from_knowledge_base("  ")

    assert "blank" in result["error"]


def test_unknown_knowledge_base_returns_the_error_dict(agent_runtime):
    agent_runtime.add_client_error(
        "retrieve", service_error_code="ResourceNotFoundException", http_status_code=404
    )
    result = retrieve_from_knowledge_base("anything")

    assert KB_ID in result["error"]
    assert result["fix"] == LOOKUP_FIX


def test_other_service_errors_are_raised(agent_runtime):
    agent_runtime.add_client_error(
        "retrieve", service_error_code="AccessDeniedException", http_status_code=403
    )
    with pytest.raises(ClientError, match="AccessDenied"):
        retrieve_from_knowledge_base("anything")


@pytest.mark.parametrize(
    ("with_kb", "expected"),
    [
        (False, ["search_documents"]),
        (True, ["search_documents", "retrieve_from_knowledge_base"]),
    ],
)
def test_agent_exposes_the_tools_for_each_mode(load_lab_module, with_kb, expected):
    agent = load_lab_module(LAB, "agent").build_agent(with_kb=with_kb)

    assert agent.tool_names == expected


def test_result_helpers_read_tool_blocks_and_describe_the_outcome(load_lab_module):
    agent = load_lab_module(LAB, "agent")
    use = {"toolUseId": "t1", "name": "x", "input": {}}
    call = {"role": "assistant", "content": [{"toolUse": use}]}
    done = {"toolUseId": "t1", "content": [{"text": json.dumps({"results": [1, 2]})}]}
    failed = {"toolUseId": "t2", "content": [{"text": json.dumps({"error": "no table"})}]}
    garbled = {"toolUseId": "t3", "content": [{"text": "boom"}]}

    assert agent.tool_uses(call)[0]["name"] == "x"
    assert agent.tool_results({"role": "user", "content": [{"toolResult": done}]}) == [done]
    assert agent.describe_result(agent.parse_result(done)) == "2 results"
    assert agent.describe_result(agent.parse_result(failed)) == "error: no table"
    assert agent.describe_result(agent.parse_result(garbled)) == "error: boom"


def test_system_prompt_caps_reformulated_searches_at_two(load_lab_module):
    prompt = load_lab_module(LAB, "agent").SYSTEM_PROMPT

    assert "at most two" in prompt


# The separate retrieval check, `uv run python -m workshop_common.tools.kb`, after the sync.

ACCOUNT = "123456789012"
CLUSTER_ARN = f"arn:aws:rds:us-west-2:{ACCOUNT}:cluster:apg-pgvector"
ROLE_ARN = (
    f"arn:aws:iam::{ACCOUNT}:role/service-role/AmazonBedrockExecutionRoleForKnowledgeBase_pgvector"
)
NOTES_URI = f"s3://knowledgebase-{ACCOUNT}/postgresql-16-US.pdf"
DS_ID = "DSABCDEFGH"
WHEN = datetime(2026, 12, 12, tzinfo=UTC)
OPTION_PASSAGE = (
    "Add VACUUM options to skip or update all frozen statistics (Tom Lane, Nathan Bossart) The "
    "options are SKIP_DATABASE_STATS and ONLY_DATABASE_STATS."
)
OTHER_PASSAGE = "Allow logical replication from standby servers (Bertrand Drouvot)."


def _s3_hit(text: str, uri: str, score: float = 0.7) -> dict:
    return _hit(text, {"type": "S3", "s3Location": {"uri": uri}}, score)


class Bedrock:
    """Stubbed bedrock-agent and bedrock-agent-runtime clients that answer the check's calls."""

    def __init__(self, agent: Stubber, runtime: Stubber) -> None:
        self.agent, self.runtime = agent, runtime

    def listed(self, *ids: str) -> "Bedrock":
        summaries = [
            {"knowledgeBaseId": kb_id, "name": "aurora-pg-demo-kb", "status": "ACTIVE",
             "updatedAt": WHEN}
            for kb_id in ids
        ]  # fmt: skip
        self.agent.add_response("list_knowledge_bases", {"knowledgeBaseSummaries": summaries}, {})
        return self

    def described(self, *, role=ROLE_ARN, cluster=CLUSTER_ARN, table="public.bedrock_kb",
                  status="ACTIVE") -> "Bedrock":  # fmt: skip
        knowledge_base = {
            "knowledgeBaseId": KB_ID,
            "name": "aurora-pg-demo-kb",
            "knowledgeBaseArn": f"arn:aws:bedrock:us-west-2:{ACCOUNT}:knowledge-base/{KB_ID}",
            "roleArn": role,
            "knowledgeBaseConfiguration": {"type": "VECTOR"},
            "storageConfiguration": {
                "type": "RDS",
                "rdsConfiguration": {
                    "resourceArn": cluster,
                    "credentialsSecretArn": f"arn:aws:secretsmanager:us-west-2:{ACCOUNT}:secret:db",
                    "databaseName": "postgres",
                    "tableName": table,
                    "fieldMapping": {
                        "primaryKeyField": "id", "vectorField": "embedding",
                        "textField": "chunks", "metadataField": "metadata",
                    },  # fmt: skip
                },
            },
            "status": status,
            "createdAt": WHEN,
            "updatedAt": WHEN,
        }
        self.agent.add_response(
            "get_knowledge_base", {"knowledgeBase": knowledge_base}, {"knowledgeBaseId": KB_ID}
        )
        return self

    def synced(self, status="COMPLETE", *, scanned=1, failed=0, names=("kb-s3-data-source",),
               jobs=True) -> "Bedrock":  # fmt: skip
        sources = [
            {"knowledgeBaseId": KB_ID, "dataSourceId": DS_ID, "name": name, "status": "AVAILABLE",
             "updatedAt": WHEN}
            for name in names
        ]  # fmt: skip
        self.agent.add_response(
            "list_data_sources", {"dataSourceSummaries": sources}, {"knowledgeBaseId": KB_ID}
        )
        if len(names) != 1:
            return self
        summary = {
            "knowledgeBaseId": KB_ID, "dataSourceId": DS_ID, "ingestionJobId": "JOB0000001",
            "status": status, "startedAt": WHEN, "updatedAt": WHEN,
            "statistics": {"numberOfDocumentsScanned": scanned, "numberOfDocumentsFailed": failed},
        }  # fmt: skip
        expected = {
            "knowledgeBaseId": KB_ID,
            "dataSourceId": DS_ID,
            "sortBy": {"attribute": "STARTED_AT", "order": "DESCENDING"},
            "maxResults": 1,
        }
        response = {"ingestionJobSummaries": [summary] if jobs else []}
        self.agent.add_response("list_ingestion_jobs", response, expected)
        return self

    def retrieved(self, *hits: dict) -> "Bedrock":
        self.runtime.add_response(
            "retrieve", {"retrievalResults": list(hits)}, _request(kb.LAB2_QUESTION, 5)
        )
        return self

    def all_answered(self) -> None:
        self.agent.assert_no_pending_responses()
        self.runtime.assert_no_pending_responses()


@pytest.fixture
def bedrock(monkeypatch):
    """Answer the retrieval check's calls with stubs; any call without a stubbed answer fails."""
    def client(service):
        return boto3.client(
            service, region_name="us-west-2", aws_access_key_id="test", aws_secret_access_key="test"
        )

    agent, runtime = client("bedrock-agent"), client("bedrock-agent-runtime")
    monkeypatch.setattr(kb, "agent_client", lambda: agent)
    monkeypatch.setattr(kb, "agent_runtime_client", lambda: runtime)
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("KB_ID", KB_ID)
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    with Stubber(agent) as agent_stub, Stubber(runtime) as runtime_stub:
        yield Bedrock(agent_stub, runtime_stub)


def verified(capsys) -> tuple[int, list[str]]:
    code = kb.main()
    return code, capsys.readouterr().out.splitlines()


def test_the_retrieval_check_passes_with_a_release_notes_passage_that_names_an_option(
    bedrock, capsys
):
    bedrock.listed(KB_ID).described().synced().retrieved(
        _s3_hit(OTHER_PASSAGE, NOTES_URI, 0.8), _s3_hit(OPTION_PASSAGE, NOTES_URI, 0.7)
    )

    code, lines = verified(capsys)

    assert code == 0
    assert lines == [
        'Checking aurora-pg-demo-kb in us-west-2 with the Lab 2 question "Which VACUUM options '
        'are new in PostgreSQL 16?"',
        f"✅ Knowledge Base: aurora-pg-demo-kb is KB_ID {KB_ID}.",
        "✅ Owner: it uses this stack's service role, the cluster in DB_CLUSTER_ARN and "
        "public.bedrock_kb.",
        "✅ Sync: the latest sync of kb-s3-data-source is COMPLETE: 1 scanned, 0 failed.",
        f"✅ Retrieval: a passage from {NOTES_URI} names SKIP_DATABASE_STATS.",
        "The Knowledge Base answers the Lab 2 question from the PostgreSQL 16 release notes.",
    ]
    bedrock.all_answered()


def failed_line(code: int, lines: list[str], label: str) -> str:
    """Assert the check stopped at ``label`` and return that line without its mark and label."""
    assert code == 1
    assert lines[-1] == "Not verified. Fix the ❌ line, then run this check again."
    assert lines[-2].startswith(f"❌ {label}: "), lines
    return lines[-2].removeprefix(f"❌ {label}: ")


RETRIEVAL_FAILURES = {
    "empty results": ((), "the question returned no passages", kb.NO_PASSAGE_FIX),
    "wrong sources": (
        (
            _s3_hit(OPTION_PASSAGE, "s3://someone-elses-bucket/postgresql-16-US.pdf"),
            _s3_hit("Aurora keeps six copies.", f"s3://knowledgebase-{ACCOUNT}/aurora-faq.pdf"),
        ),
        f"no passage came from {NOTES_URI}, only from s3://knowledgebase-{ACCOUNT}/aurora-faq.pdf"
        ", s3://someone-elses-bucket/postgresql-16-US.pdf",
        kb.WRONG_SOURCE_FIX,
    ),
    "release notes without an option": (
        (_s3_hit(OTHER_PASSAGE, NOTES_URI),),
        f"the passages from {NOTES_URI} name none of BUFFER_USAGE_LIMIT, PROCESS_MAIN, "
        "SKIP_DATABASE_STATS, ONLY_DATABASE_STATS",
        kb.NO_OPTION_FIX,
    ),
    "the option only in another source": (
        (
            _s3_hit(OTHER_PASSAGE, NOTES_URI),
            _s3_hit(OPTION_PASSAGE, f"s3://knowledgebase-{ACCOUNT}/notes-copy.pdf"),
        ),
        f"the passages from {NOTES_URI} name none of BUFFER_USAGE_LIMIT, PROCESS_MAIN, "
        "SKIP_DATABASE_STATS, ONLY_DATABASE_STATS",
        kb.NO_OPTION_FIX,
    ),
}


@pytest.mark.parametrize("failure", RETRIEVAL_FAILURES.values(), ids=RETRIEVAL_FAILURES)
def test_retrieval_without_a_supporting_release_notes_passage_fails(bedrock, capsys, failure):
    hits, error, fix = failure
    bedrock.listed(KB_ID).described().synced().retrieved(*hits)

    line = failed_line(*verified(capsys), "Retrieval")

    assert line == f"{error}. Fix: {fix}"
    bedrock.all_answered()


SYNC_FAILURES = {
    "failed": (
        {"status": "FAILED", "failed": 0}, "is FAILED, with 0 failed documents", kb.SYNC_FIX
    ),
    "complete with a failed document": (
        {"failed": 1}, "is COMPLETE, with 1 failed document", kb.SYNC_FIX
    ),
    "still running": (
        {"status": "IN_PROGRESS"},
        "is IN_PROGRESS",
        "Wait until it is COMPLETE, then run this check again.",
    ),
    "nothing scanned": ({"scanned": 0}, "scanned no document", kb.NO_PASSAGE_FIX),
}


@pytest.mark.parametrize("failure", SYNC_FAILURES.values(), ids=SYNC_FAILURES)
def test_a_sync_that_did_not_complete_cleanly_stops_before_retrieval(bedrock, capsys, failure):
    settings, error, fix = failure
    bedrock.listed(KB_ID).described().synced(**settings)

    line = failed_line(*verified(capsys), "Sync")

    assert line == f"the latest sync of kb-s3-data-source {error}. Fix: {fix}"
    bedrock.all_answered()


def test_a_data_source_that_was_never_synced_says_so(bedrock, capsys):
    bedrock.listed(KB_ID).described().synced(jobs=False)

    line = failed_line(*verified(capsys), "Sync")

    assert line == f"kb-s3-data-source has never been synced. Fix: {kb.SYNC_FIX}"


def test_a_missing_data_source_says_how_to_add_it(bedrock, capsys):
    bedrock.listed(KB_ID).described().synced(names=("another-source",))

    line = failed_line(*verified(capsys), "Sync")

    assert line.startswith("aurora-pg-demo-kb has 0 data sources named kb-s3-data-source")


NOT_THIS_STACK = {
    "another account's role": (
        {"role": ROLE_ARN.replace(ACCOUNT, "210987654321")},
        "its service role is "
        + ROLE_ARN.replace(ACCOUNT, "210987654321")
        + ", not AmazonBedrockExecutionRoleForKnowledgeBase_pgvector",
    ),
    "another role": (
        {"role": f"arn:aws:iam::{ACCOUNT}:role/MyKbRole"},
        f"its service role is arn:aws:iam::{ACCOUNT}:role/MyKbRole, not "
        "AmazonBedrockExecutionRoleForKnowledgeBase_pgvector",
    ),
    "another cluster": (
        {"cluster": CLUSTER_ARN.replace("apg-pgvector", "other-app")},
        "it stores vectors in " + CLUSTER_ARN.replace("apg-pgvector", "other-app"),
    ),
    "another table": (
        {"table": "public.kb_vectors"},
        "its table is public.kb_vectors, not public.bedrock_kb",
    ),
}


@pytest.mark.parametrize("other", NOT_THIS_STACK.values(), ids=NOT_THIS_STACK)
def test_a_knowledge_base_of_that_name_from_elsewhere_is_not_reused(bedrock, capsys, other):
    settings, error = other
    bedrock.listed(KB_ID).described(**settings)

    line = failed_line(*verified(capsys), "Owner")

    assert line == f"aurora-pg-demo-kb is not this stack's: {error}. Fix: {kb.NOT_THIS_STACK_FIX}"
    bedrock.all_answered()


@pytest.mark.parametrize(
    ("status", "fix"),
    [
        ("CREATING", "Wait until it is ACTIVE, then run this check again."),
        ("UPDATING", "Wait until it is ACTIVE, then run this check again."),
        ("FAILED", kb.KB_FAILED_FIX),
        ("DELETING", kb.KB_FAILED_FIX),
        ("DELETE_UNSUCCESSFUL", kb.KB_FAILED_FIX),
    ],
)
def test_a_knowledge_base_that_is_not_active_stops_the_check_with_a_fix_for_its_state(
    bedrock, capsys, status, fix
):
    bedrock.listed(KB_ID).described(status=status)

    line = failed_line(*verified(capsys), "Owner")

    assert line == f"aurora-pg-demo-kb is {status}, not ACTIVE. Fix: {fix}"
    assert kb.SYNC_FIX not in line


def test_the_fix_for_passages_without_an_option_does_not_send_you_back_to_the_upload():
    assert kb.NO_OPTION_FIX.startswith("The upload and the sync worked")
    assert "Check that Lab 2, task 2 uploaded" not in kb.NO_OPTION_FIX
    assert "Titan Text Embeddings V2" in kb.NO_OPTION_FIX


@pytest.mark.parametrize(
    ("ids", "error"),
    [
        ((KB_ID, "KLMNOPQRST"), "2 Knowledge Bases in us-west-2 are named aurora-pg-demo-kb"),
        (("KLMNOPQRST",), f"KB_ID is {KB_ID}, but it is KLMNOPQRST"),
        ((), f"KB_ID is {KB_ID}, but us-west-2 has none of that name"),
    ],
    ids=["two of that name", "another id", "none of that name"],
)
def test_the_name_must_pick_exactly_the_knowledge_base_in_kb_id(bedrock, capsys, ids, error):
    bedrock.listed(*ids)

    line = failed_line(*verified(capsys), "Knowledge Base")

    assert line.startswith(f"{error}. Fix: ")
    bedrock.all_answered()


def test_without_kb_id_the_check_makes_no_aws_call(bedrock, monkeypatch, capsys):
    monkeypatch.delenv("KB_ID")

    line = failed_line(*verified(capsys), "Knowledge Base")

    assert line == f"KB_ID is not set, so no Knowledge Base is selected. Fix: {LOOKUP_FIX}"
    bedrock.all_answered()


def test_without_the_cluster_arn_the_owner_is_unknown(bedrock, monkeypatch, capsys):
    monkeypatch.delenv("DB_CLUSTER_ARN")
    bedrock.listed(KB_ID)

    line = failed_line(*verified(capsys), "Owner")

    assert line == (
        "DB_CLUSTER_ARN is not set to an Aurora cluster ARN, so this stack is unknown. Fix: "
        f"{kb.CLUSTER_FIX}"
    )


def test_a_refused_call_names_the_permission_and_prints_no_traceback(bedrock, capsys):
    bedrock.listed(KB_ID).described().synced()
    bedrock.runtime.add_client_error(
        "retrieve", "AccessDeniedException", "not authorized", http_status_code=403
    )

    line = failed_line(*verified(capsys), "Retrieval")

    assert line.startswith(
        "the Retrieve call in us-west-2 failed (AccessDeniedException: not authorized). Fix: "
        "Allow the AWS identity in use to call bedrock:Retrieve, then try again."
    )


def test_the_cheap_kb_id_check_still_makes_no_aws_call(monkeypatch):
    monkeypatch.setenv("KB_ID", KB_ID)
    monkeypatch.setattr(kb, "agent_client", lambda: pytest.fail("listed Knowledge Bases"))
    monkeypatch.setattr(kb, "agent_runtime_client", lambda: pytest.fail("called Retrieve"))

    assert kb.kb_problem() is None


def test_the_check_asks_the_question_both_lab_2_runs_ask():
    readme = (Path(__file__).resolve().parent.parent / LAB / "README.md").read_text("utf-8")

    assert f'agent.py --kb "{kb.LAB2_QUESTION}"' in readme
    assert "python -m workshop_common.tools.kb" in readme


def test_each_new_vacuum_option_the_check_accepts_is_in_the_release_notes():
    pdf = Path(__file__).resolve().parent.parent / LAB / "data" / kb.RELEASE_NOTES
    text = " ".join(" ".join(page.extract_text() or "" for page in PdfReader(pdf).pages).split())

    for option in kb.NEW_VACUUM_OPTIONS:
        sentences = [s for s in re.split(r"(?<=\.) ", text) if option in s]
        assert any("VACUUM" in s for s in sentences), option


def test_the_module_runs_as_the_retrieval_check_without_a_warning(tmp_path):
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("AWS_")
    }
    environment["AWS_CONFIG_FILE"] = str(tmp_path / "no-config")
    done = subprocess.run(
        [sys.executable, "-m", "workshop_common.tools.kb"],
        capture_output=True, text=True, check=False, env=environment,
    )  # fmt: skip

    assert done.returncode == 1
    assert done.stdout.startswith("❌ AWS Region: no AWS Region is set. Fix: ")
    assert "Warning" not in done.stderr
