"""The lab apps in real Streamlit (AppTest) when AWS cannot be used.

Each test runs an app file as ``streamlit run`` does, so an exception that reaches Streamlit
shows up as ``app.exception``: the traceback a participant would see on the page. A missing
Region must be one line with its fix instead.
"""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from workshop_common.bedrock import NO_REGION

ROOT = Path(__file__).resolve().parent.parent
APPS = (
    "02-agentic-rag",
    "03-aurora-ml",
    "04-mcp-data-agent",
    "05-valkey-cache-memory",
    "06-capstone-multi-agent",
)
LAB_MODULES = ("app", "agent", "ingest", "cache", "orchestrator", "specialists")
TIMEOUT = 30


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


def run_app(lab: str) -> AppTest:
    """Run the lab's ``app.py`` once, as a participant's first page load does."""
    return AppTest.from_file(str(ROOT / lab / "app.py"), default_timeout=TIMEOUT).run()


@pytest.mark.parametrize("lab_on_path", APPS, indirect=True)
def test_without_a_region_each_app_shows_the_one_line_fix_and_no_traceback(
    lab_on_path, no_region
):
    app = run_app(lab_on_path)

    assert not app.exception, [error.value for error in app.exception]
    assert [error.value for error in app.error] == [NO_REGION]
