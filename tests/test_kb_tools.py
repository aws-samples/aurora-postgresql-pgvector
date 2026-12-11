"""Tests for the retrieve_from_knowledge_base tool and the lab 2 agent's tool list."""

import json
from pathlib import Path

import boto3
import botocore.session
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from workshop_common.tools import kb
from workshop_common.tools.kb import retrieve_from_knowledge_base

KB_ID = "ABCDEFGHIJ"
EXPORT_KB_ID = (
    "export KB_ID=$(aws bedrock-agent list-knowledge-bases --output text --query "
    "\"knowledgeBaseSummaries[?name=='aurora-pg-demo-kb'].knowledgeBaseId | [0]\")"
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
