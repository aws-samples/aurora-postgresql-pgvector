"""Tests for workshop_common.bedrock: Titan embeddings and the retrying Strands model."""

import asyncio
import io
import json

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber
from strands.models import BedrockModel
from strands.types.exceptions import ModelThrottledException

from workshop_common import bedrock
from workshop_common.pins import CLAUDE_SONNET, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL


@pytest.fixture
def runtime_stub(monkeypatch):
    """Replace the bedrock-runtime client with a stubbed one and yield its Stubber."""
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-west-2",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    monkeypatch.setattr(bedrock, "runtime_client", lambda: client)
    with Stubber(client) as stubber:
        yield stubber


def titan_response(vector):
    body = io.BytesIO(json.dumps({"embedding": vector, "inputTextTokenCount": 1}).encode())
    return {"body": _Body(body), "contentType": "application/json"}


class _Body:
    """A StreamingBody stand-in: the Stubber validates the shape, embed() only calls read()."""

    def __init__(self, raw):
        self._raw = raw

    def read(self):
        return self._raw.getvalue()


def test_embed_sends_titan_v2_request_and_returns_the_vector(runtime_stub):
    vector = [0.25] * EMBEDDING_DIMENSIONS
    expected = {
        "modelId": EMBEDDING_MODEL,
        "body": json.dumps({"inputText": "hello", "dimensions": 1024, "normalize": True}),
        "contentType": "application/json",
        "accept": "application/json",
    }
    runtime_stub.add_response("invoke_model", titan_response(vector), expected)
    assert bedrock.embed("hello") == vector
    runtime_stub.assert_no_pending_responses()


@pytest.mark.parametrize("text", ["", "  ", "\n\t"])
def test_embed_rejects_blank_text_without_calling_bedrock(runtime_stub, text):
    with pytest.raises(ValueError, match="blank"):
        bedrock.embed(text)
    runtime_stub.assert_no_pending_responses()


def test_agent_model_uses_the_pinned_model_and_no_sampling_keys():
    config = bedrock.agent_model().config
    assert config["model_id"] == CLAUDE_SONNET
    assert config["max_tokens"] == 16000
    assert config["cache_config"].strategy == "auto"
    assert not {"temperature", "top_p", "top_k", "additional_request_fields"} & set(config)


def test_agent_model_accepts_another_model_id():
    assert bedrock.agent_model("global.anthropic.claude-haiku-5-5").config["model_id"] == (
        "global.anthropic.claude-haiku-5-5"
    )


def test_client_config_uses_adaptive_retries_and_bounded_timeouts():
    config = bedrock.client_config()
    assert config.retries == {"total_max_attempts": 5, "mode": "adaptive"}
    assert config.connect_timeout == 5
    assert config.read_timeout == 60


def client_error(code):
    return ClientError({"Error": {"Code": code, "Message": "boom"}}, "ConverseStream")


def drain(model):
    async def collect():
        messages = [{"role": "user", "content": [{"text": "hi"}]}]
        return [event async for event in model.stream(messages)]

    return asyncio.run(collect())


@pytest.fixture
def failing_stream(monkeypatch):
    def install(code):
        async def stream(self, *args, **kwargs):
            raise client_error(code)
            yield

        monkeypatch.setattr(BedrockModel, "stream", stream)

    return install


@pytest.mark.parametrize(
    "code",
    ["ServiceUnavailableException", "serviceUnavailableException", "ModelStreamErrorException",
     "InternalServerException"],
)
def test_transient_stream_errors_become_model_throttled(failing_stream, code):
    failing_stream(code)
    with pytest.raises(ModelThrottledException):
        drain(bedrock.agent_model())


def test_other_client_errors_surface_unchanged(failing_stream):
    failing_stream("ValidationException")
    with pytest.raises(ClientError) as raised:
        drain(bedrock.agent_model())
    assert raised.value.response["Error"]["Code"] == "ValidationException"


# --- Region -----------------------------------------------------------------------------------

@pytest.fixture
def no_region(monkeypatch, tmp_path):
    """Remove every Region source: the two variables and the AWS configuration file."""
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "config"
    config.write_text("")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    bedrock.runtime_client.cache_clear()
    yield config
    bedrock.runtime_client.cache_clear()


def test_aws_region_comes_first(no_region, monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    no_region.write_text("[default]\nregion = ap-south-1\n")

    assert bedrock.region() == "us-east-1"


def test_the_aws_configuration_names_the_region_when_aws_region_is_unset(no_region):
    no_region.write_text("[default]\nregion = us-east-1\n")

    assert bedrock.region() == "us-east-1"


def test_aws_default_region_also_counts(no_region, monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    assert bedrock.region() == "us-east-1"


def test_no_region_fails_with_the_fix_instead_of_guessing(no_region):
    with pytest.raises(RuntimeError) as raised:
        bedrock.region()

    message = str(raised.value)
    assert message.startswith("No AWS Region is set")
    assert "aws configure set region" in message and "export AWS_REGION" in message


def test_the_agent_model_never_falls_back_to_a_region(no_region):
    with pytest.raises(RuntimeError, match="No AWS Region is set"):
        bedrock.agent_model()


def test_the_agent_model_and_runtime_client_use_the_resolved_region(no_region):
    no_region.write_text("[default]\nregion = us-east-1\n")

    assert bedrock.agent_model().client.meta.region_name == "us-east-1"
    assert bedrock.runtime_client().meta.region_name == "us-east-1"


def test_no_module_reads_a_region_at_import_time():
    assert not hasattr(bedrock, "REGION")
