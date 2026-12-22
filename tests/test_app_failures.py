"""The lab apps in real Streamlit (AppTest) when AWS cannot be used.

Each test runs an app file as ``streamlit run`` does, so an exception that reaches Streamlit
shows up as ``app.exception``: the traceback a participant would see on the page. A missing
Region, an Ingest that Amazon Bedrock refuses and a refused answer must each be one line with its
fix instead.
"""

import ast
import functools
import importlib
import io
import sys
from pathlib import Path

import pytest
from botocore.exceptions import ClientError
from pypdf import PdfReader, PdfWriter
from streamlit.testing.v1 import AppTest

from workshop_common import bedrock, valkey_connection
from workshop_common.bedrock import NO_REGION

ROOT = Path(__file__).resolve().parent.parent
APPS = (
    "02-agentic-rag",
    "03-aurora-ml",
    "04-mcp-data-agent",
    "05-valkey-cache-memory",
    "06-capstone-multi-agent",
)
LAB_MODULES = (
    "app", "agent", "ingest", "evidence", "cache", "reuse", "orchestrator", "specialists",
)  # fmt: skip
TIMEOUT = 30
SAMPLE_PDF = ROOT / "02-agentic-rag" / "data" / "Amazon Bedrock FAQs.pdf"
SCRATCH_DATABASE = "app_failures_test"
DENIED = "You don't have access to the model with the specified model ID."
# AWS's FTUFormNotFilled (HTTP 404): botocore can raise it as ResourceNotFoundException.
FORM_MESSAGE = (
    "Model use case details have not been submitted for this account. Fill out the Anthropic use "
    "case details form before using the model. If you have already filled out the form, try "
    "again in 15 minutes."
)
# The module of each lab that builds the agent the app asks, with the name it calls the model by.
AGENT_MODULES = {
    "02-agentic-rag": "agent",
    "03-aurora-ml": "agent",
    "04-mcp-data-agent": "agent",
    "06-capstone-multi-agent": "orchestrator",
}
# Lab 4's start runs the PostgreSQL MCP server, which a refused first model call never reaches,
# so there the test starts the same agent without the server's tools.
WITHOUT_THE_SERVER = {"04-mcp-data-agent"}


@pytest.fixture
def lab_on_path(request, monkeypatch):
    """Put the lab directory first on ``sys.path`` with no other lab's modules loaded."""
    lab = request.param
    for name in LAB_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(ROOT / lab))
    yield lab
    for name in LAB_MODULES:
        sys.modules.pop(name, None)


@pytest.fixture
def no_region(monkeypatch, tmp_path):
    """Leave no AWS Region anywhere: not in the environment and not in an AWS config file."""
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))


def lab_modules_imported_by_app(lab: str) -> set[str]:
    """Return the lab's own modules that its ``app.py`` imports, directly or through another."""
    folder = ROOT / lab
    found, pending = set(), ["app"]
    while pending:
        name = pending.pop()
        if name in found:
            continue
        found.add(name)
        for node in ast.walk(ast.parse((folder / f"{name}.py").read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported = [node.module.split(".")[0]]
            else:
                continue
            pending.extend(module for module in imported if (folder / f"{module}.py").is_file())
    return found


def lab_modules_of(test_file: str) -> tuple[str, ...]:
    """Return the ``LAB_MODULES`` tuple that a test file unloads between labs."""
    tree = ast.parse((ROOT / "tests" / test_file).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and [t.id for t in node.targets] == ["LAB_MODULES"]:
            return ast.literal_eval(node.value)
    raise AssertionError(f"tests/{test_file} has no LAB_MODULES")


@pytest.mark.parametrize("test_file", ["test_app_failures.py", "test_steps_draw.py"])
@pytest.mark.parametrize("lab", APPS)
def test_every_lab_module_an_app_imports_is_unloaded_between_labs(test_file, lab):
    """A module left in ``sys.modules`` is what the next lab's ``import`` of that name gets."""
    missing = lab_modules_imported_by_app(lab) - set(lab_modules_of(test_file))

    assert not missing, f"tests/{test_file} LAB_MODULES does not unload {sorted(missing)}"


def run_app(lab: str) -> AppTest:
    """Run the lab's ``app.py`` once, as a participant's first page load does."""
    return AppTest.from_file(str(ROOT / lab / "app.py"), default_timeout=TIMEOUT).run()


@pytest.mark.parametrize("lab_on_path", ("02-agentic-rag", "03-aurora-ml"), indirect=True)
def test_a_region_configured_while_the_app_runs_is_used_at_the_next_page_load(
    lab_on_path, no_region, tmp_path
):
    """NO_REGION_FIX says `aws configure set region` works after a reload, with no restart."""
    assert [error.value for error in run_app(lab_on_path).error] == [NO_REGION]
    (tmp_path / "no-config").write_text("[default]\nregion = us-west-2\n", encoding="utf-8")

    app = run_app(lab_on_path)

    assert not app.exception, [error.value for error in app.exception]
    assert NO_REGION not in [error.value for error in app.error]
    assert app.chat_input


@pytest.mark.parametrize("lab_on_path", APPS, indirect=True)
def test_without_a_region_each_app_shows_the_one_line_fix_and_no_traceback(
    lab_on_path, no_region
):
    app = run_app(lab_on_path)

    assert not app.exception, [error.value for error in app.exception]
    assert [error.value for error in app.error] == [NO_REGION]


@pytest.fixture
def scratch_db(conn, monkeypatch):
    """Point the app at an empty scratch database, dropped afterwards."""
    conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH_DATABASE} WITH (FORCE)")
    conn.execute(f"CREATE DATABASE {SCRATCH_DATABASE}")
    monkeypatch.setenv("PGDATABASE", SCRATCH_DATABASE)
    try:
        yield
    finally:
        conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH_DATABASE} WITH (FORCE)")


class RefusingRuntime:
    """A bedrock-runtime client that refuses every embedding call, as AWS does without access."""

    def invoke_model(self, **request):
        response = {
            "Error": {"Code": "AccessDeniedException", "Message": DENIED},
            "ResponseMetadata": {"HTTPStatusCode": 403, "RetryAttempts": 0},
        }
        raise ClientError(response, "InvokeModel")


def one_page_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_page(PdfReader(SAMPLE_PDF).pages[5])
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("lab_on_path", ["02-agentic-rag"], indirect=True)
def test_an_ingest_that_bedrock_refuses_shows_the_fix_and_no_traceback(
    lab_on_path, scratch_db, monkeypatch
):
    monkeypatch.setattr(bedrock, "runtime_client", RefusingRuntime)
    app = run_app(lab_on_path)
    app.file_uploader[0].set_value(("notes.pdf", one_page_pdf(), "application/pdf")).run()

    [ingest] = [button for button in app.button if button.label == "Ingest"]
    ingest.click().run()

    assert not app.exception, [error.value for error in app.exception]
    assert [error.value for error in app.error] == [
        "Amazon Bedrock in us-west-2 refused the call to amazon.titan-embed-text-v2:0: the AWS "
        "identity in use is not allowed to call it, or its credentials have expired "
        f"(AccessDeniedException: {DENIED.rstrip('.')}). Fix: Allow the IAM role or user in use to "
        "invoke amazon.titan-embed-text-v2:0 in us-west-2, then try again. If it uses temporary "
        "credentials, they may have expired. On the workshop box, the instance role supplies the "
        "credentials: in the terminal that started this command or app, stop it, run `unset "
        "AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE`, then start it "
        "again. On your own computer, refresh your AWS credentials, then start it again the same "
        "way. Files shown as stored are kept. Ingest stores every file again and replaces its "
        "chunks, so none are stored twice."
    ]
    assert not app.success


@pytest.mark.parametrize("lab_on_path", list(AGENT_MODULES), indirect=True)
def test_a_turn_bedrock_refuses_shows_the_refusal_and_its_fix_and_no_traceback(
    lab_on_path, bedrock_playing, monkeypatch
):
    for name in ("KB_ID", "VALKEY_HOST", "VALKEY_PORT"):
        monkeypatch.delenv(name, raising=False)
    refusal = {
        "Error": {"Code": "ResourceNotFoundException", "Message": FORM_MESSAGE},
        "ResponseMetadata": {"HTTPStatusCode": 404, "RetryAttempts": 0},
    }
    builder = importlib.import_module(AGENT_MODULES[lab_on_path])
    monkeypatch.setattr(
        builder,
        "agent_model",
        lambda *args, **kwargs: bedrock_playing(ClientError(refusal, "ConverseStream")),
    )
    if lab_on_path in WITHOUT_THE_SERVER:
        monkeypatch.setattr(builder, "start_agent", lambda: builder.build_agent([]))
    app = run_app(lab_on_path)

    app.chat_input[0].set_value("Which one?").run()

    assert not app.exception, [error.value for error in app.exception]
    assert [error.value for error in app.error] == [
        "The answer failed: Amazon Bedrock in us-west-2 refused the call to "
        "global.anthropic.claude-sonnet-5-5: the account has not submitted Anthropic's use case "
        f"details (ResourceNotFoundException: {FORM_MESSAGE.rstrip('.')}). Fix: Amazon Bedrock "
        "asks for Anthropic's one-time use case form for this account. Submit it from the model "
        "catalog: in the Amazon Bedrock console, open Claude Sonnet 5.5 in the playground and "
        "submit the form. Then try again."
    ]
    assert app.chat_input[0].disabled is False


@pytest.mark.parametrize("lab_on_path", ["05-valkey-cache-memory"], indirect=True)
def test_a_lab_5_question_bedrock_will_not_embed_names_the_embedding_model_on_a_real_cluster(
    lab_on_path, valkey_server, monkeypatch
):
    """The cache embeds the question before the agent runs, so the refusal names Titan."""
    monkeypatch.setattr(
        valkey_connection,
        "valkey_client",
        functools.partial(valkey_connection.valkey_client, tls=False),
    )
    monkeypatch.setattr(bedrock, "runtime_client", RefusingRuntime)
    app = run_app(lab_on_path)
    try:
        assert not app.exception, [error.value for error in app.exception]
        assert not app.error, [error.value for error in app.error]
        app.chat_input[0].set_value("How do I get from Sydney Airport to the city?").run()

        assert not app.exception, [error.value for error in app.exception]
        [shown] = [error.value for error in app.error]
        assert shown.startswith(
            "The answer failed: Amazon Bedrock in us-west-2 refused the call to "
            "amazon.titan-embed-text-v2:0: the AWS identity in use is not allowed to call it"
        )
        assert "claude" not in shown and "Ask the question again" not in shown
        assert app.chat_input[0].disabled is False
    finally:
        if "cache" in app.session_state:
            app.session_state["cache"].client.close()
