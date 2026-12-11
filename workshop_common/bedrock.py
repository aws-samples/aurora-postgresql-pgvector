"""Amazon Bedrock helpers: the Strands agent model, Titan text embeddings and failure messages."""

import functools
import json
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    CredentialRetrievalError,
    HTTPClientError,
    NoCredentialsError,
    PartialCredentialsError,
    SSOError,
    TokenRetrievalError,
)
from botocore.exceptions import ConnectionError as BotoConnectionError
from strands.models import BedrockModel, CacheConfig
from strands.types.exceptions import ModelThrottledException

from workshop_common.pins import CLAUDE_SONNET, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL

# A running command or app keeps the environment it started with, so a changed variable takes
# effect only after a restart from the terminal that started it. Each fix says so in these words.
RESTART_WITH = (
    "in the terminal that started this command or app, stop it, run {command}, then start it again"
)
NO_REGION_ERROR = "No AWS Region is set, so the labs do not know where to call Amazon Bedrock"
# region() reads the AWS configuration on every call, so an app sees a new configured Region at
# its next page load, without a restart.
NO_REGION_FIX = (
    "Run `aws configure set region us-west-2` (or us-east-1), with the Region your workshop "
    "resources are in, then try again; an app picks it up when you reload the page. Or, "
    + RESTART_WITH.format(command="`export AWS_REGION=us-west-2`")
    + "."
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

# The workshop box takes its credentials from the instance role, so expired or unknown ones
# there come from keys or a profile exported in the terminal that started the command or app.
CREDENTIALS_FIX = (
    "On the workshop box, the instance role supplies the credentials: "
    + RESTART_WITH.format(
        command="`unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE`"
    )
    + ". On your own computer, refresh your AWS credentials, then start it again the same way."
)
# The refusals AWS's "Troubleshooting Amazon Bedrock API Error Codes" page describes. They are
# told apart by message, because the code varies: a missing use case form is FTUFormNotFilled
# (HTTP 404), which botocore can raise as ResourceNotFoundException.
USE_CASE_DETAILS = "use case details"
MARKETPLACE = "aws marketplace"
# An identity that may not subscribe the account to a model: "not authorized to perform the
# required AWS Marketplace actions", or "not authorized to perform: aws-marketplace:Subscribe".
MARKETPLACE_PERMISSIONS = ("marketplace actions", "aws-marketplace:")
# AWS's guide ("Request access to models") asks for Anthropic's one-time use case form only for
# older Anthropic models, not for Claude Sonnet 5.5 or Claude Haiku 5.5. Bedrock can still answer
# FTUFormNotFilled, so the fix says what to do then. The model catalog lists models by name.
USE_CASE_FORM_FIX = (
    "Amazon Bedrock asks for Anthropic's one-time use case form for this account. Submit it from "
    "the model catalog: in the Amazon Bedrock console, open {model_name} in the playground and "
    "submit the form. Then try again."
)
# MPAgreementBeingCreated, or an agreement that is pending or failed (HTTP 403). The first call to
# a model sold through AWS Marketplace starts the subscription, whose setup takes up to 15 minutes.
SUBSCRIPTION_FIX = (
    "The model's AWS Marketplace subscription may still be in progress: wait up to 15 minutes, "
    "then try again. If it still fails, fix what the AWS message names, such as the "
    "account's payment method."
)
# The first call to a model sold through AWS Marketplace subscribes the account, so that caller
# needs these actions through Bedrock. After that, any role in the account can call the model.
MARKETPLACE_PERMISSION_FIX = (
    "The first call to {model} in an account subscribes the account to it in AWS Marketplace. "
    "Allow the IAM role or user in use aws-marketplace:Subscribe, "
    "aws-marketplace:ViewSubscriptions and aws-marketplace:Unsubscribe when called through "
    "Amazon Bedrock (the AmazonBedrockFullAccess managed policy grants them), or have someone "
    "with those permissions make the first call to {model} in this account. Then try again; "
    "the subscription can take up to 2 minutes."
)
# Any other AccessDeniedException: IAM permissions, or expired temporary credentials.
PERMISSION_FIX = (
    "Allow the IAM role or user in use to invoke {model} in {region}, then try again. If it "
    "uses temporary credentials, they may have expired. "
    + CREDENTIALS_FIX
)
REGION_FIX = (
    "Check the model ID and AWS_REGION. To use another Region, "
    + RESTART_WITH.format(command="`export AWS_REGION=<Region>`")
    + "."
)
INFERENCE_PROFILE_FIX = (
    "Call it with its inference profile ID, which starts with `global.` or a Regional prefix "
    "such as `us.`, not {model}. Then try again."
)
WAIT_FIX = (
    "Wait a minute, then try again. If it keeps failing, ask for a higher Amazon Bedrock "
    "quota for {model} in the Service Quotas console."
)
BUSY_FIX = "Wait a minute, then try again."
OTHER_FIX = "Correct what the AWS message names, then try again."
NETWORK_FIX = "Check this machine's network connection, then try again."
UNKNOWN_REGION = "your Region"
UNKNOWN_MODEL = "the model"
UNKNOWN_CLAUDE = "a Claude model"
# A Claude inference profile or model ID, such as global.anthropic.claude-sonnet-5-5.
CLAUDE_ID = re.compile(r"anthropic\.claude-(?P<family>[a-z]+)-(?P<major>\d+)-(?P<minor>\d+)$")
# What a ValidationException says when the model cannot be called as asked. Bedrock writes
# "isn't" in the on-demand message with U+2019, so only the words before it are matched.
UNKNOWN_MODEL_ID = "The provided model identifier is invalid"
ON_DEMAND = "with on-demand throughput isn"
# What each kind of refusal means for the participant: (reason, fix).
_REFUSALS = {
    "credentials": ("the AWS credentials in use have expired or are not valid", CREDENTIALS_FIX),
    "form": ("the account has not submitted Anthropic's use case details", USE_CASE_FORM_FIX),
    "subscription": (
        "the account's AWS Marketplace subscription to the model is not complete",
        SUBSCRIPTION_FIX,
    ),
    "marketplace permission": (
        "the AWS identity in use may not subscribe the account to the model in AWS Marketplace",
        MARKETPLACE_PERMISSION_FIX,
    ),
    "permission": (
        "the AWS identity in use is not allowed to call it, or its credentials have expired",
        PERMISSION_FIX,
    ),
    "unavailable": ("the model is not available in {region}", REGION_FIX),
    "profile": ("the model can be called only through an inference profile", INFERENCE_PROFILE_FIX),
    "throttled": ("requests were throttled", WAIT_FIX),
    "quota": ("a service quota is used up", WAIT_FIX),
    "busy": ("the model was busy", BUSY_FIX),
    "other": ("", OTHER_FIX),
}
# The reason when the call was retried before it failed: by botocore (``RetryAttempts`` in the
# error's response metadata) or by Strands, whose retry strategy retries a
# ModelThrottledException. Every lab agent keeps Strands' default strategy, six attempts, and
# tests/test_bedrock_failures.py holds both.
_AFTER_RETRIES = {
    "throttled": "requests were still throttled after retries",
    "busy": "the model was busy, even after retries",
}
_REFUSAL_BY_CODE = {
    "ExpiredToken": "credentials",
    "ExpiredTokenException": "credentials",
    "InvalidClientTokenId": "credentials",
    "UnrecognizedClientException": "credentials",
    "ThrottlingException": "throttled",
    "throttlingException": "throttled",
    "ServiceQuotaExceededException": "quota",
    **dict.fromkeys(_TRANSIENT_STREAM_ERRORS, "busy"),
}
_CREDENTIAL_ERRORS = (
    NoCredentialsError,
    PartialCredentialsError,
    CredentialRetrievalError,
    TokenRetrievalError,
    SSOError,
)
_NETWORK_ERRORS = (BotoConnectionError, HTTPClientError)


class AwsFailure(RuntimeError):
    """An Amazon Bedrock or AWS failure already put in words, from ``aws_failure``.

    Raise it from the botocore error when that call was not to the model that the caller of
    ``bedrock_problem`` names, such as Lab 5's cache embedding the question at the start of an
    agent's turn: ``bedrock_problem`` then returns its message as it is.
    """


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


def region_or_exit() -> str:
    """Return ``region()``, or end the command with ``NO_REGION`` on stderr and exit status 1.

    For a command line that would otherwise reach ``region()`` inside ``agent_model`` and stop
    with a traceback. The apps show the same line on the page with
    ``streamlit_chat.region_or_error``.
    """
    try:
        return region()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None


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


def bedrock_problem(error: BaseException, model_id: str | None = None) -> str | None:
    """Return what to tell the participant about an Amazon Bedrock or AWS failure, or None.

    The message reads "<what failed>. Fix: <what to do>." and names the Region and the model.
    An ``AwsFailure`` gives its own message. It looks through ``error`` and its causes, because
    Strands 1.48.0 surfaces a refused model call in three ways: the botocore ``ClientError``
    itself; ``ModelThrottledException``, raised from the ``ClientError`` once Strands' retries
    run out; and either of those inside ``EventLoopException`` when the refused call came after
    a tool call. Botocore raises a ``BotoCoreError``, such as ``NoCredentialsError``, when it
    cannot make the call at all.

    Args:
        error: The exception the command caught.
        model_id: The model the command called, when it is known.

    Returns:
        The message, or None when no Amazon Bedrock or AWS error is behind ``error``.
    """
    strands_retried = False
    for current in _causes(error):
        if isinstance(current, AwsFailure):
            return str(current)
        strands_retried = strands_retried or isinstance(current, ModelThrottledException)
        if isinstance(current, (ClientError, BotoCoreError)):
            return aws_failure(current, model_id, strands_retried=strands_retried)
    return None


def aws_failure(
    error: ClientError | BotoCoreError,
    model_id: str | None = None,
    *,
    strands_retried: bool = False,
) -> str:
    """Return the message for a botocore error a command caught itself (see ``bedrock_problem``).

    The message says the call was retried only when it was: by botocore, as the error's response
    metadata records, or by Strands.

    Args:
        error: The ``ClientError`` or ``BotoCoreError``.
        model_id: The model the command called, when it is known.
        strands_retried: Strands' retry strategy retried the call before ``error``.
    """
    where = region_or_unknown()
    if isinstance(error, ClientError):
        retried = strands_retried or _botocore_retries(error) > 0
        return _refusal(error, where, model_id or UNKNOWN_MODEL, retried)
    return _sdk_failure(error, where)


@contextmanager
def stopping_on_bedrock_failure(model_id: str, outcome: str = "") -> Iterator[None]:
    """Turn an Amazon Bedrock or AWS failure in the block into a message and exit status 1.

    The message from ``bedrock_problem`` goes to standard error, with no traceback. Any other
    exception leaves the block unchanged.

    Args:
        model_id: The model the block calls, named in the message.
        outcome: A sentence added to the message: what the failure left behind.
    """
    try:
        yield
    except Exception as error:
        problem = bedrock_problem(error, model_id)
        if problem is None:
            raise
        print(" ".join(filter(None, (problem, outcome))), file=sys.stderr)
        raise SystemExit(1) from error


def region_or_unknown() -> str:
    """Return ``region()``, or "your Region" when none is set, for a message that names it."""
    try:
        return region()
    except (RuntimeError, BotoCoreError):
        return UNKNOWN_REGION


def _causes(error: BaseException) -> Iterator[BaseException]:
    """Yield ``error``, then each ``__cause__`` behind it, stopping at a repeat."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__


def _metadata(error: ClientError) -> dict[str, Any]:
    response = error.response if isinstance(error.response, dict) else {}
    return response.get("ResponseMetadata") or {}


def _botocore_retries(error: ClientError) -> int:
    return int(_metadata(error).get("RetryAttempts") or 0)


def _refusal(error: ClientError, where: str, model: str, retried: bool) -> str:
    details = error.response.get("Error", {}) if isinstance(error.response, dict) else {}
    code = str(details.get("Code") or "no error code")
    text = str(details.get("Message") or "").strip().rstrip(".")
    detail = f"{code}: {text}" if text else code
    kind = _refusal_kind(code, text, _metadata(error).get("HTTPStatusCode"))
    reason = _AFTER_RETRIES.get(kind) if retried else None
    return _message(where, model, kind, detail, reason)


def _refusal_kind(code: str, text: str, status: object) -> str:
    lowered = text.lower()
    if USE_CASE_DETAILS in lowered:
        return "form"
    denied = code == "AccessDeniedException"
    marketplace = _marketplace_kind(lowered) if denied or status == 403 else None
    if marketplace:
        return marketplace
    if denied:
        return "permission"
    if code == "ValidationException":
        return _validation_kind(text)
    return _REFUSAL_BY_CODE.get(code, "other")


def _marketplace_kind(lowered: str) -> str | None:
    if any(words in lowered for words in MARKETPLACE_PERMISSIONS):
        return "marketplace permission"
    if MARKETPLACE in lowered:
        return "subscription"
    return None


def _validation_kind(text: str) -> str:
    if UNKNOWN_MODEL_ID in text:
        return "unavailable"
    if ON_DEMAND in text:
        return "profile"
    return "other"


def model_name(model_id: str) -> str:
    """Return the model catalog's name for a Claude ID, such as Claude Sonnet 5.5.

    Any other ID gives "a Claude model", for a message about Anthropic's use case form.
    """
    found = CLAUDE_ID.search(model_id)
    if found is None:
        return UNKNOWN_CLAUDE
    return f"Claude {found['family'].title()} {found['major']}.{found['minor']}"


def _message(where: str, model: str, kind: str, detail: str, reason: str | None = None) -> str:
    usual, fix = _REFUSALS[kind]
    reason = (reason or usual).format(region=where)
    because = f": {reason}" if reason else ""
    return (
        f"Amazon Bedrock in {where} refused the call to {model}{because} ({detail}). "
        f"Fix: {fix.format(region=where, model=model, model_name=model_name(model))}"
    )


def _sdk_failure(error: BotoCoreError, where: str) -> str:
    detail = f"{type(error).__name__}: {str(error).strip().rstrip('.')}"
    if isinstance(error, _CREDENTIAL_ERRORS):
        what = f"No usable AWS credentials were found, so Amazon Bedrock in {where} was not called"
        return f"{what} ({detail}). Fix: {CREDENTIALS_FIX}"
    if isinstance(error, _NETWORK_ERRORS):
        return f"Could not reach Amazon Bedrock in {where} ({detail}). Fix: {NETWORK_FIX}"
    return f"The AWS SDK could not call Amazon Bedrock in {where} ({detail}). Fix: {OTHER_FIX}"
