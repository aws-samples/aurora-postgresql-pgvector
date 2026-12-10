"""Amazon Bedrock helpers: the Strands agent model and Titan text embeddings."""

import functools
import json
import os
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from strands.models import BedrockModel, CacheConfig
from strands.types.exceptions import ModelThrottledException

from workshop_common.pins import CLAUDE_SONNET, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL

NO_REGION_ERROR = "No AWS Region is set, so the labs do not know where to call Amazon Bedrock"
NO_REGION_FIX = (
    "Run `aws configure set region us-west-2` (or us-east-1), or `export AWS_REGION=us-west-2` "
    "in this terminal, with the Region your workshop resources are in. Then run this again."
)
NO_REGION = f"{NO_REGION_ERROR}. {NO_REGION_FIX}"
MAX_ATTEMPTS = 5
CONNECT_TIMEOUT_SECONDS = 5
READ_TIMEOUT_SECONDS = 60
MAX_TOKENS = 16_000

# Bedrock reports a moment without capacity inside the ConverseStream response with these
# codes. Strands retries only throttlingException, so these are reported as throttling.
_TRANSIENT_STREAM_ERRORS = frozenset(
    {
        "serviceUnavailableException",
        "ServiceUnavailableException",
        "modelStreamErrorException",
        "ModelStreamErrorException",
        "internalServerException",
        "InternalServerException",
    }
)


def region() -> str:
    """Return the Region the labs call: ``AWS_REGION``, else the AWS configuration's Region.

    The AWS configuration covers ``AWS_DEFAULT_REGION`` and the ``region`` of the active
    profile in ``~/.aws/config``, which the workshop environment writes. The Region is read on
    each call, never guessed.

    Raises:
        RuntimeError: If neither names a Region.
    """
    found = os.environ.get("AWS_REGION") or boto3.session.Session().region_name
    if not found:
        raise RuntimeError(NO_REGION)
    return found


def client_config() -> Config:
    """Return the Bedrock client settings: adaptive retries and bounded timeouts."""
    return Config(
        retries={"total_max_attempts": MAX_ATTEMPTS, "mode": "adaptive"},
        connect_timeout=CONNECT_TIMEOUT_SECONDS,
        read_timeout=READ_TIMEOUT_SECONDS,
        max_pool_connections=50,
    )


class RetryingBedrockModel(BedrockModel):
    """A BedrockModel whose transient stream failures reach Strands' retry strategy.

    The Agent keeps Strands' default retry strategy, which backs off and retries only on
    ``ModelThrottledException``, so this model reports capacity failures as throttling.
    """

    async def stream(self, *args: Any, **kwargs: Any):
        """Stream a response, turning transient ClientErrors into ModelThrottledException."""
        try:
            async for event in super().stream(*args, **kwargs):
                yield event
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in _TRANSIENT_STREAM_ERRORS:
                raise ModelThrottledException(str(error)) from error
            raise


def agent_model(model_id: str = CLAUDE_SONNET) -> RetryingBedrockModel:
    """Build the model every lab agent uses.

    No sampling parameters are set: Claude Sonnet 5.5 manages them itself.
    """
    return RetryingBedrockModel(
        model_id=model_id,
        region_name=region(),
        boto_client_config=client_config(),
        max_tokens=MAX_TOKENS,
        cache_config=CacheConfig(strategy="auto"),
    )


@functools.cache
def runtime_client():
    """Return the shared bedrock-runtime client."""
    return boto3.client("bedrock-runtime", region_name=region(), config=client_config())


def embed(text: str) -> list[float]:
    """Return the Titan Text Embeddings V2 vector (1024 floats, normalized) for ``text``.

    Raises:
        ValueError: If ``text`` is blank.
    """
    if not text.strip():
        raise ValueError("cannot embed blank text; pass a non-empty string")
    response = runtime_client().invoke_model(
        modelId=EMBEDDING_MODEL,
        body=json.dumps(
            {"inputText": text, "dimensions": EMBEDDING_DIMENSIONS, "normalize": True}
        ),
        contentType="application/json",
        accept="application/json",
    )
    return json.loads(response["body"].read())["embedding"]
