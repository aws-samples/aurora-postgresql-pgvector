"""Amazon Bedrock and AWS failures end the lab commands with a message, not a traceback."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from botocore.exceptions import (
    ClientError,
    EndpointConnectionError,
    NoCredentialsError,
    ProfileNotFound,
    SSOTokenLoadError,
)
from strands import Agent, ModelRetryStrategy, tool
from strands.event_loop import _retry
from strands.types.exceptions import EventLoopException, ModelThrottledException

from workshop_common import bedrock
from workshop_common.db import connect
from workshop_common.pins import CLAUDE_HAIKU, CLAUDE_SONNET, EMBEDDING_MODEL

REPO = Path(__file__).resolve().parent.parent
# AWS's FTUFormNotFilled (HTTP 404): botocore can raise it as ResourceNotFoundException.
FORM_MESSAGE = (
    "Model use case details have not been submitted for this account. Fill out the Anthropic use "
    "case details form before using the model. If you have already filled out the form, try "
    "again in 15 minutes."
)
SONNET_FORM = (
    "Fix: Amazon Bedrock asks for Anthropic's one-time use case form for this account. Submit it "
    "from the model catalog: in the Amazon Bedrock console, open Claude Sonnet 5.5 in the "
    "playground and submit the form. Then try again."
)
CREDENTIALS = (
    "Fix: On the workshop box, the instance role supplies the credentials: in the terminal that "
    "started this command or app, stop it, run `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY "
    "AWS_SESSION_TOKEN AWS_PROFILE`, then start it again. On your own computer, refresh your AWS "
    "credentials, then start it again the same way."
)
NO_CREDENTIALS = (
    "No usable AWS credentials were found, so Amazon Bedrock in us-west-2 was not called "
    f"(NoCredentialsError: Unable to locate credentials). {CREDENTIALS}"
)


@pytest.fixture(autouse=True)
def oregon(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-west-2")


def refused(code, message="refused", *, retries=0, status=400):
    """Return a ClientError as botocore raises it, after ``retries`` retries of its own."""
    response = {
        "Error": {"Code": code, "Message": message},
        "ResponseMetadata": {"HTTPStatusCode": status, "RetryAttempts": retries},
    }
    return ClientError(response, "ConverseStream")


def no_form():
    return refused("ResourceNotFoundException", FORM_MESSAGE, status=404)


# --- the message for each failure ---------------------------------------------------------------


@pytest.mark.parametrize(("code", "status"), [
    ("ResourceNotFoundException", 404),
    ("AccessDeniedException", 403),
    ("ValidationException", 400),
])
def test_a_missing_use_case_form_gets_the_form_fix_whatever_the_code(code, status):
    error = refused(code, FORM_MESSAGE, status=status)

    assert bedrock.bedrock_problem(error, CLAUDE_SONNET) == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET}: the account has not "
        f"submitted Anthropic's use case details ({code}: {FORM_MESSAGE.rstrip('.')}). "
        f"{SONNET_FORM}"
    )


def test_the_form_fix_names_the_model_as_the_model_catalog_lists_it():
    problem = bedrock.bedrock_problem(no_form(), CLAUDE_HAIKU)

    assert "open Claude Haiku 5.5 in the playground" in problem


def test_the_form_fix_leaves_the_15_minutes_to_the_marketplace_subscription():
    """AWS's guide gives up to 15 minutes for the subscription's setup, not for the form."""
    problem = bedrock.bedrock_problem(no_form(), CLAUDE_SONNET)

    assert "15 minutes" not in problem.split("Fix: ", 1)[1]


def test_a_marketplace_subscription_not_yet_complete_says_wait_up_to_15_minutes():
    """MPAgreementBeingCreated, from AWS's troubleshooting page."""
    message = (
        "Your account is not authorized to access this model. Your AWS Marketplace subscription "
        "for this model is still being processed. Try again after 15 minutes."
    )
    error = refused("AccessDeniedException", message, status=403)

    assert bedrock.bedrock_problem(error, CLAUDE_SONNET) == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET}: the account's AWS "
        "Marketplace subscription to the model is not complete (AccessDeniedException: "
        f"{message.rstrip('.')}). Fix: The model's AWS Marketplace subscription may still be in "
        "progress: wait up to 15 minutes, then try again. If it still fails, fix what the AWS "
        "message names, such as the account's payment method."
    )


# The two messages AWS's "resolve AWS Marketplace permissions errors" article quotes for a first
# call by an identity that may not subscribe the account to the model.
MARKETPLACE_PERMISSIONS = [
    "Model access is denied due to IAM user or service role is not authorized to perform the "
    "required AWS Marketplace actions (aws-marketplace:ViewSubscriptions, "
    "aws-marketplace:Subscribe) to enable access to this model.",
    "Model access is denied due to arn:aws:sts::123456789012:assumed-role/WSParticipantRole/i-0abc "
    "is not authorized to perform: aws-marketplace:Subscribe on resource: * because no "
    "identity-based policy allows the action.",
]


@pytest.mark.parametrize("message", MARKETPLACE_PERMISSIONS)
def test_missing_marketplace_permissions_name_them_or_a_first_caller_who_has_them(message):
    error = refused("AccessDeniedException", message, status=403)

    assert bedrock.bedrock_problem(error, CLAUDE_SONNET) == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET}: the AWS identity in use "
        "may not subscribe the account to the model in AWS Marketplace (AccessDeniedException: "
        f"{message.rstrip('.')}). Fix: The first call to {CLAUDE_SONNET} in an account subscribes "
        "the account to it in AWS Marketplace. Allow the IAM role or user in use "
        "aws-marketplace:Subscribe, aws-marketplace:ViewSubscriptions and "
        "aws-marketplace:Unsubscribe when called through Amazon Bedrock (the "
        "AmazonBedrockFullAccess managed policy grants them), or have someone with those "
        f"permissions make the first call to {CLAUDE_SONNET} in this account. Then try again; the "
        "subscription can take up to 2 minutes."
    )


def test_a_403_coded_for_the_marketplace_agreement_gets_the_subscription_fix():
    """AWS's troubleshooting page lists MPAgreementBeingCreated as its own 403 code."""
    message = (
        "Your account is not authorized to access this model. Your AWS Marketplace subscription "
        "for this model is still being processed."
    )
    error = refused("MPAgreementBeingCreated", message, status=403)

    assert bedrock.bedrock_problem(error, CLAUDE_SONNET).startswith(
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET}: the account's AWS "
        "Marketplace subscription to the model is not complete (MPAgreementBeingCreated: "
    )


@pytest.mark.parametrize("model", [CLAUDE_SONNET, EMBEDDING_MODEL])
@pytest.mark.parametrize("message", [
    "User: arn:aws:sts::123456789012:assumed-role/WSParticipantRole/i-0abc is not authorized to "
    "perform: bedrock:InvokeModelWithResponseStream on resource: "
    "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-sonnet-5-5 because no "
    "identity-based policy allows the bedrock:InvokeModelWithResponseStream action",
    "You don't have access to the model with the specified model ID.",
    "model is not available for this account.",
])
def test_any_other_access_denied_gets_the_iam_and_credentials_fix(model, message):
    error = refused("AccessDeniedException", message, status=403)

    problem = bedrock.bedrock_problem(error, model)

    assert problem == (
        f"Amazon Bedrock in us-west-2 refused the call to {model}: the AWS identity in use is not "
        "allowed to call it, or its credentials have expired (AccessDeniedException: "
        f"{message.rstrip('.')}). Fix: Allow the IAM role or user in use to invoke {model} in "
        "us-west-2, then try again. If it uses temporary credentials, they may have expired. On "
        "the workshop box, the instance role supplies the credentials: in the terminal that "
        "started this command or app, stop it, run `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY "
        "AWS_SESSION_TOKEN AWS_PROFILE`, then start it again. On your own computer, refresh your "
        "AWS credentials, then start it again the same way."
    )


def test_a_model_id_the_region_does_not_know_says_check_the_region_and_the_id():
    error = refused("ValidationException", "The provided model identifier is invalid.")

    assert bedrock.bedrock_problem(error, CLAUDE_SONNET) == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET}: the model is not "
        "available in us-west-2 (ValidationException: The provided model identifier is invalid). "
        "Fix: Check the model ID and AWS_REGION. To use another Region, in the terminal that "
        "started this command or app, stop it, run `export AWS_REGION=<Region>`, then start it "
        "again."
    )


@pytest.mark.parametrize("apostrophe", ["\u2019", "'"])
def test_a_model_without_on_demand_throughput_needs_its_inference_profile_id(apostrophe):
    message = (
        f"Invocation of model ID anthropic.x with on-demand throughput isn{apostrophe}t supported."
    )

    problem = bedrock.bedrock_problem(refused("ValidationException", message), "anthropic.x")

    assert problem == (
        "Amazon Bedrock in us-west-2 refused the call to anthropic.x: the model can be called "
        f"only through an inference profile (ValidationException: {message.rstrip('.')}). Fix: "
        "Call it with its inference profile ID, which starts with `global.` or a Regional prefix "
        "such as `us.`, not anthropic.x. Then try again."
    )


def test_any_other_validation_error_names_the_code_and_the_aws_message():
    error = refused("ValidationException", "messages: text content blocks must be non-empty")

    assert bedrock.bedrock_problem(error, CLAUDE_HAIKU) == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_HAIKU} (ValidationException: "
        "messages: text content blocks must be non-empty). Fix: Correct what the AWS message "
        "names, then try again."
    )


@pytest.mark.parametrize(("code", "retries", "reason"), [
    ("ThrottlingException", 4, "requests were still throttled after retries"),
    ("ThrottlingException", 0, "requests were throttled"),
    ("ServiceQuotaExceededException", 0, "a service quota is used up"),
])
def test_throttling_and_quota_say_wait_then_ask_for_quota(code, retries, reason):
    error = refused(code, "Too many requests.", retries=retries, status=429)

    problem = bedrock.bedrock_problem(error, EMBEDDING_MODEL)

    assert problem == (
        f"Amazon Bedrock in us-west-2 refused the call to {EMBEDDING_MODEL}: {reason} ({code}: Too "
        "many requests). Fix: Wait a minute, then try again. If it keeps failing, ask for a "
        f"higher Amazon Bedrock quota for {EMBEDDING_MODEL} in the Service Quotas console."
    )


@pytest.mark.parametrize(("code", "message"), [
    ("ExpiredToken", "The security token included in the request is expired"),
    ("ExpiredTokenException", "The security token included in the request is expired"),
    ("UnrecognizedClientException", "The security token included in the request is invalid"),
    ("InvalidClientTokenId", "The security token included in the request is invalid"),
])
def test_expired_or_unknown_credentials_say_how_to_refresh_them(code, message):
    """AWS documents each of these codes as HTTP 403."""
    error = refused(code, message, status=403)

    assert bedrock.bedrock_problem(error, CLAUDE_SONNET) == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET}: the AWS credentials in "
        f"use have expired or are not valid ({code}: {message}). {CREDENTIALS}"
    )


def test_a_busy_model_that_botocore_retried_says_even_after_retries():
    error = refused("ServiceUnavailableException", retries=4, status=503)

    assert bedrock.bedrock_problem(error, EMBEDDING_MODEL) == (
        f"Amazon Bedrock in us-west-2 refused the call to {EMBEDDING_MODEL}: the model was busy, "
        "even after retries (ServiceUnavailableException: refused). Fix: Wait a minute, then try "
        "again."
    )


def test_a_busy_model_on_a_call_nothing_retried_claims_no_retries():
    """A direct botocore call whose error botocore does not retry: a 424 stream error."""
    error = refused("ModelStreamErrorException", retries=0, status=424)

    assert bedrock.aws_failure(error, EMBEDDING_MODEL) == (
        f"Amazon Bedrock in us-west-2 refused the call to {EMBEDDING_MODEL}: the model was busy "
        "(ModelStreamErrorException: refused). Fix: Wait a minute, then try again."
    )


def test_a_code_with_no_entry_still_names_the_code():
    problem = bedrock.bedrock_problem(refused("ResourceNotFoundException", "gone"), CLAUDE_SONNET)

    assert problem == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET} "
        "(ResourceNotFoundException: gone). Fix: Correct what the AWS message names, then try "
        "again."
    )


def test_missing_credentials_say_how_to_refresh_them():
    assert bedrock.bedrock_problem(NoCredentialsError(), CLAUDE_SONNET) == NO_CREDENTIALS


def test_an_sso_session_that_cannot_be_loaded_counts_as_missing_credentials():
    problem = bedrock.bedrock_problem(SSOTokenLoadError(error_msg="expired"), CLAUDE_SONNET)

    assert problem.startswith("No usable AWS credentials were found")
    assert problem.endswith(CREDENTIALS)


def test_no_connection_to_bedrock_says_check_the_network():
    error = EndpointConnectionError(endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com/")

    assert bedrock.bedrock_problem(error, CLAUDE_SONNET) == (
        "Could not reach Amazon Bedrock in us-west-2 (EndpointConnectionError: Could not connect "
        "to the endpoint URL: \"https://bedrock-runtime.us-west-2.amazonaws.com/\"). Fix: Check "
        "this machine's network connection, then try again."
    )


def test_another_sdk_error_names_its_type():
    problem = bedrock.bedrock_problem(ProfileNotFound(profile="lab"), CLAUDE_SONNET)

    assert problem == (
        "The AWS SDK could not call Amazon Bedrock in us-west-2 (ProfileNotFound: The config "
        "profile (lab) could not be found). Fix: Correct what the AWS message names, then try "
        "again."
    )


def test_without_a_region_or_a_model_the_message_still_reads(monkeypatch, tmp_path):
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))

    problem = bedrock.bedrock_problem(no_form())

    assert problem.startswith("Amazon Bedrock in your Region refused the call to the model: ")
    assert problem.endswith(
        "Fix: Amazon Bedrock asks for Anthropic's one-time use case form for this account. Submit "
        "it from the model catalog: in the Amazon Bedrock console, open a Claude model in the "
        "playground and submit the form. Then try again."
    )


def test_an_error_response_without_a_code_or_a_message_still_reads():
    error = ClientError({}, "ConverseStream")

    assert bedrock.bedrock_problem(error, CLAUDE_SONNET).startswith(
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET} (no error code). Fix: "
    )


@pytest.mark.parametrize("error", [
    refused("AccessDeniedException"),
    ClientError({}, "InvokeModel"),
    NoCredentialsError(),
    EndpointConnectionError(endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com/"),
    ProfileNotFound(profile="lab"),
])
def test_a_botocore_error_always_gets_the_message_bedrock_problem_gives_it(error):
    message = bedrock.aws_failure(error, EMBEDDING_MODEL)

    assert isinstance(message, str)
    assert message.startswith(("Amazon Bedrock", "No usable", "Could not", "The AWS SDK"))
    assert message == bedrock.bedrock_problem(error, EMBEDDING_MODEL)


@pytest.mark.parametrize("error", [ValueError("x"), RuntimeError("x"), KeyError("x")])
def test_an_error_that_is_not_from_aws_gets_no_message(error):
    assert bedrock.bedrock_problem(error, CLAUDE_SONNET) is None


# --- the shapes Strands 1.48.0 raises from agent(question) --------------------------------------


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return "found"


TOOL_TURN = [
    {"messageStart": {"role": "assistant"}},
    {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t1", "name": "lookup"}}}},
    {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"query": "x"}'}}}},
    {"contentBlockStop": {}},
    {"messageStop": {"stopReason": "tool_use"}},
]


def ask(model, attempts=1):
    agent = Agent(
        model=model,
        tools=[lookup],
        callback_handler=None,
        retry_strategy=ModelRetryStrategy(max_attempts=attempts, initial_delay=0),
    )
    with pytest.raises(Exception) as raised:
        agent("a question")
    return raised.value


# Every file in the labs and workshop_common that builds a Strands Agent.
AGENT_FILES = {
    "02-agentic-rag/agent.py",
    "03-aurora-ml/agent.py",
    "04-mcp-data-agent/agent.py",
    "05-valkey-cache-memory/agent.py",
    "06-capstone-multi-agent/orchestrator.py",
    "06-capstone-multi-agent/specialists.py",
}


def agent_calls():
    """Yield ``(file:line, call)`` for every ``Agent(...)`` in the labs and workshop_common."""
    sources = [*REPO.glob("0*/**/*.py"), *(REPO / "workshop_common").glob("**/*.py")]
    for path in sorted(sources):
        if ".venv" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Agent":
                yield f"{path.relative_to(REPO)}:{node.lineno}", node


def test_no_lab_agent_passes_a_retry_strategy():
    """The "after retries" reasons rely on every lab agent keeping Strands' default strategy."""
    calls = dict(agent_calls())

    assert {where.split(":")[0] for where in calls} == AGENT_FILES
    assert [
        where for where, call in calls.items()
        if any(keyword.arg in {"retry_strategy", None} for keyword in call.keywords)
    ] == []


def test_strands_default_retry_strategy_makes_six_attempts_before_it_raises(
    bedrock_playing, monkeypatch
):
    async def no_wait(delay):
        return None

    monkeypatch.setattr(_retry, "asyncio", type("NoWait", (), {"sleep": staticmethod(no_wait)}))
    throttled = [refused("ThrottlingException", "Too many requests") for _ in range(6)]
    model = bedrock_playing(*throttled, AssertionError("a seventh attempt"))
    play, attempts = model.client.converse_stream, []

    def counted(**request):
        attempts.append(request)
        return play(**request)

    model.client.converse_stream = counted
    agent = Agent(model=model, tools=[lookup], callback_handler=None)

    with pytest.raises(ModelThrottledException) as raised:
        agent("a question")

    assert len(attempts) == 6
    assert "requests were still throttled after retries" in bedrock.bedrock_problem(
        raised.value, CLAUDE_SONNET
    )


def test_a_refusal_on_the_first_call_arrives_as_the_client_error(bedrock_playing):
    error = ask(bedrock_playing(no_form()))

    assert type(error) is ClientError
    assert bedrock.bedrock_problem(error, CLAUDE_SONNET).endswith(SONNET_FORM)


def test_a_refusal_after_a_tool_call_arrives_inside_an_event_loop_exception(
    bedrock_playing,
):
    error = ask(
        bedrock_playing(TOOL_TURN, no_form())
    )

    assert type(error) is EventLoopException
    assert type(error.__cause__) is ClientError
    assert bedrock.bedrock_problem(error, CLAUDE_SONNET).endswith(SONNET_FORM)


@pytest.mark.parametrize("readme", [
    "02-agentic-rag",
    "03-aurora-ml",
    "04-mcp-data-agent",
    "05-valkey-cache-memory",
    "06-capstone-multi-agent",
])
def test_the_readme_quotes_the_line_strands_logs_just_before_the_message(
    bedrock_playing, caplog, readme
):
    with caplog.at_level("ERROR", logger="strands"):
        ask(bedrock_playing(TOOL_TURN, refused("AccessDeniedException", "access to the model")))
    [logged] = [record.getMessage() for record in caplog.records]
    text = " ".join((REPO / readme / "README.md").read_text(encoding="utf-8").split())

    assert logged == "exception=<ClientError> | event loop cycle failed"
    assert "`exception=<...> | event loop cycle failed`" in text
    assert "just before the message" in text


@pytest.mark.parametrize("before", [[], [TOOL_TURN]])
def test_throttling_after_the_retries_arrives_as_model_throttled_from_the_client_error(
    bedrock_playing, before
):
    throttling = [refused("ThrottlingException", "slow down", status=429)] * 2
    error = ask(bedrock_playing(*before, *throttling), attempts=2)

    throttled = error.__cause__ if before else error
    assert type(throttled) is ModelThrottledException
    assert type(throttled.__cause__) is ClientError
    assert "requests were still throttled after retries (ThrottlingException: slow down)" in (
        bedrock.bedrock_problem(error, CLAUDE_SONNET)
    )


@pytest.mark.parametrize("before", [[], [TOOL_TURN]])
def test_a_busy_model_that_strands_retried_says_even_after_retries(bedrock_playing, before):
    busy = [refused("serviceUnavailableException", "busy", status=503)] * 2
    error = ask(bedrock_playing(*before, *busy), attempts=2)

    assert "the model was busy, even after retries (serviceUnavailableException: busy)" in (
        bedrock.bedrock_problem(error, CLAUDE_SONNET)
    )


@pytest.mark.parametrize("before", [[], [TOOL_TURN]])
def test_missing_credentials_arrive_as_the_botocore_error(bedrock_playing, before):
    error = ask(bedrock_playing(*before, NoCredentialsError()))

    assert type(error.__cause__ if before else error) is NoCredentialsError
    assert bedrock.bedrock_problem(error, CLAUDE_SONNET) == NO_CREDENTIALS


# --- stopping_on_bedrock_failure ----------------------------------------------------------------


def test_a_bedrock_failure_in_the_block_prints_the_message_and_exits_1(capsys):
    with pytest.raises(SystemExit) as stopped:
        with bedrock.stopping_on_bedrock_failure(CLAUDE_SONNET, "Nothing was changed."):
            raise no_form()

    assert stopped.value.code == 1
    err = capsys.readouterr().err
    assert err.endswith(f"{SONNET_FORM} Nothing was changed.\n")
    assert "Traceback" not in err


def test_any_other_error_leaves_the_block_unchanged(capsys):
    with pytest.raises(ValueError, match="not from AWS"):
        with bedrock.stopping_on_bedrock_failure(CLAUDE_SONNET):
            raise ValueError("not from AWS")

    assert capsys.readouterr().err == ""


# --- each lab command, end to end, without AWS credentials --------------------------------------


def without_credentials():
    """The environment of a terminal with a Region and no AWS credentials anywhere.

    Every credential source botocore tries is empty or off, so no command reaches AWS.
    """
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("AWS_", "BOTO_"))
    }
    env.update(
        AWS_REGION="us-west-2",
        AWS_CONFIG_FILE=os.devnull,
        AWS_SHARED_CREDENTIALS_FILE=os.devnull,
        AWS_EC2_METADATA_DISABLED="true",
        PYTHONPATH=str(REPO),
    )
    return env


def run_lab(script, *arguments, env=None):
    return subprocess.run(
        [sys.executable, script, *arguments],
        cwd=REPO,
        env=env or without_credentials(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("script", ["02-agentic-rag/agent.py", "03-aurora-ml/agent.py"])
def test_an_agent_without_credentials_exits_1_with_the_fix(script):
    finished = run_lab(script, "What is Amazon Aurora?")

    assert finished.returncode == 1, finished.stderr
    assert finished.stderr.splitlines()[-1] == NO_CREDENTIALS
    assert "Traceback" not in finished.stderr


@pytest.mark.parametrize("script", [
    "02-agentic-rag/agent.py",
    "03-aurora-ml/agent.py",
    "04-mcp-data-agent/agent.py",
    "05-valkey-cache-memory/agent.py",
    "06-capstone-multi-agent/orchestrator.py",
])
def test_an_agent_without_a_region_exits_1_with_the_region_fix_and_no_traceback(script):
    env = without_credentials()
    del env["AWS_REGION"]

    finished = run_lab(script, "What is Amazon Aurora?", env=env)

    assert finished.returncode == 1, finished.stderr
    assert finished.stderr == f"{bedrock.NO_REGION}\n"


def test_ingest_without_credentials_stops_with_the_fix_and_stores_nothing(catalog_db):
    finished = run_lab("02-agentic-rag/ingest.py")

    assert finished.returncode == 1, finished.stderr
    assert finished.stderr.splitlines()[-1] == (
        f"{NO_CREDENTIALS} Files reported as stored are kept. A rerun ingests every file again "
        "and replaces its chunks, so none are stored twice."
    )
    assert "Traceback" not in finished.stderr
    with connect() as db:
        assert db.execute("SELECT count(*) FROM rag.documents").fetchone()[0] == 0


def test_load_products_without_credentials_stops_with_the_fix_and_changes_nothing(catalog_db):
    with connect() as db:
        before = db.execute("SELECT count(*), max(id) FROM products").fetchone()

    finished = run_lab("01-pgvector-fundamentals/load_products.py")

    assert finished.returncode == 1, finished.stderr
    assert finished.stderr.splitlines()[-1] == (
        f"{NO_CREDENTIALS} The products table was not changed."
    )
    assert "Traceback" not in finished.stderr
    with connect() as db:
        assert db.execute("SELECT count(*), max(id) FROM products").fetchone() == before
        assert db.execute(
            "SELECT count(*) FROM information_schema.columns "
            "WHERE table_name = 'products' AND column_name = 'search_vector'"
        ).fetchone()[0] == 1
