"""Tests for participant-facing text that the workshop pages quote: questions, names, files."""

import json
import re
from pathlib import Path

import pytest

from workshop_common.bedrock import CREDENTIALS_FIX
from workshop_common.catalog import NOT_LAB_1_TABLE
from workshop_common.db import CONNECT_FIX, SETTINGS_FIX
from workshop_common.tools.analytics import (
    HISTORY_TIMEOUT,
    HISTORY_VIEW,
    NOT_SEEDED,
    SEED_FIX,
    SETUP_FIX,
)
from workshop_common.tools.kb import EXPORT_KB_ID
from workshop_common.tools.products import HNSW_EF_SEARCH, NOT_LAB_1_FIX, PRODUCTS_FIX
from workshop_common.tools.rag import DOCUMENTS_FIX
from workshop_common.valkey_connection import (
    CONNECT_TIMEOUT_SECONDS,
    HOST_FIX,
    NETWORK_HINT,
    NO_HOST,
    PING_TIMEOUT_SECONDS,
    READ_TIMEOUT_SECONDS,
)

REPO = Path(__file__).resolve().parent.parent
LAB2_QUESTION = "Which VACUUM options are new in PostgreSQL 16?"


@pytest.mark.parametrize("relative", ["02-agentic-rag/README.md", "02-agentic-rag/agent.py"])
def test_lab_2_asks_the_question_the_release_notes_answer(relative):
    text = (REPO / relative).read_text(encoding="utf-8")

    assert f'--kb "{LAB2_QUESTION}"' in text
    assert "What does VACUUM do" not in text
    assert "What does the VACUUM command do" not in text


def test_the_lab_2_readme_calls_the_pdf_the_postgresql_16_release_notes():
    text = (REPO / "02-agentic-rag/README.md").read_text(encoding="utf-8")

    assert "the PostgreSQL 16 release notes" in text
    for paragraph in text.split("\n\n"):
        if "postgresql-16-US.pdf" in paragraph:
            assert "PostgreSQL 16 release notes" in " ".join(paragraph.split()), paragraph


def test_the_lab_1_text_states_the_ef_search_the_tool_sets():
    notebook = json.loads(
        (REPO / "01-pgvector-fundamentals/pgvector-fundamentals.ipynb").read_text(encoding="utf-8")
    )
    markdown = " ".join(
        " ".join("".join(cell["source"]).split())
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    readme = (REPO / "01-pgvector-fundamentals/README.md").read_text(encoding="utf-8")

    stated = re.findall(r"sets `hnsw\.ef_search` to (\d+)", markdown)
    stated += re.findall(r"SET LOCAL hnsw\.ef_search = (\d+)", readme)

    assert len(stated) == 3, stated
    assert set(stated) == {str(HNSW_EF_SEARCH)}


def test_the_lab_1_text_never_has_a_workshop_participant_set_or_reload_pgpassword():
    """libpq finds the password on its own, so no Lab 1 text has a participant handle PGPASSWORD.

    The intro says only what is true both while the workshop box still exports PGPASSWORD and
    once it keeps the password in ``~/.pgpass`` alone.
    """
    notebook = json.loads(
        (REPO / "01-pgvector-fundamentals/pgvector-fundamentals.ipynb").read_text(encoding="utf-8")
    )
    intro = " ".join("".join(notebook["cells"][0]["source"]).split())
    readme = (REPO / "01-pgvector-fundamentals/README.md").read_text(encoding="utf-8")
    workshop_box_fix = CONNECT_FIX.split(" On a laptop, ")[0]

    assert "PGPASSWORD" not in intro
    assert "libpq finds the password on its own" in intro
    assert "the password from `~/.pgpass`" not in intro
    assert "PGPASSWORD" not in readme
    assert "PGPASSWORD" not in workshop_box_fix
    assert "reload the database settings" in workshop_box_fix


# AmazonBedrockFullAccess (v11) grants these, only through Amazon Bedrock:
# https://docs.aws.amazon.com/aws-managed-policy/latest/reference/AmazonBedrockFullAccess.html
MARKETPLACE_THROUGH_BEDROCK = {
    "Effect": "Allow",
    "Action": [
        "aws-marketplace:Subscribe",
        "aws-marketplace:ViewSubscriptions",
        "aws-marketplace:Unsubscribe",
    ],
    "Resource": "*",
    "Condition": {"StringEquals": {"aws:CalledViaLast": "bedrock.amazonaws.com"}},
}


def lab_3_role_policy() -> dict:
    """Return the cluster role policy the Lab 3 README gives for use outside the workshop."""
    text = (REPO / "03-aurora-ml/README.md").read_text(encoding="utf-8")
    [block] = re.findall(r"```json\n(.*?)```", text, re.DOTALL)
    return json.loads(block)


def test_the_lab_3_cluster_role_may_start_the_marketplace_subscription_through_bedrock():
    """The cluster role's call to Claude can be the account's first, which subscribes it."""
    marketplace = [
        {key: value for key, value in statement.items() if key != "Sid"}
        for statement in lab_3_role_policy()["Statement"]
        if any(action.startswith("aws-marketplace:") for action in statement["Action"])
    ]

    assert marketplace == [MARKETPLACE_THROUGH_BEDROCK]


def test_the_lab_3_cluster_role_invokes_only_the_two_models_the_sql_calls():
    invoked = {
        statement["Resource"].rsplit("/", 1)[1]
        for statement in lab_3_role_policy()["Statement"]
        if statement["Action"] == "bedrock:InvokeModel"
    }

    assert invoked == {
        "amazon.titan-embed-text-v2:0",
        "global.anthropic.claude-sonnet-5-5",
        "anthropic.claude-sonnet-5-5",
    }


def opening(text: str) -> str:
    """Return the first sentence of ``text``, as a README quotes it before "..."."""
    return text[: text.index(". ") + 1]


LAB_1 = "01-pgvector-fundamentals/README.md"
LAB_2 = "02-agentic-rag/README.md"
LAB_4 = "04-mcp-data-agent/README.md"
LAB_5 = "05-valkey-cache-memory/README.md"
LAB_6 = "06-capstone-multi-agent/README.md"
QUOTED_FIXES = {
    "lab 1 database settings": (LAB_1, SETTINGS_FIX),
    "lab 1 database connection, first sentence": (LAB_1, f"{opening(CONNECT_FIX)} ..."),
    "lab 1 table that lab 1 did not build": (LAB_1, NOT_LAB_1_TABLE),
    "lab 2 knowledge base lookup": (LAB_2, EXPORT_KB_ID),
    "lab 4 products check line": (LAB_4, f"Fix: {PRODUCTS_FIX}"),
    "lab 4 mcp server settings": (LAB_4, SETUP_FIX),
    "lab 5 credentials": (LAB_5, CREDENTIALS_FIX),
    "lab 6 orders check line": (LAB_6, f"{NOT_SEEDED}. Fix: {SEED_FIX}"),
    "lab 6 valkey check line": (LAB_6, f"{NO_HOST}. Fix: {HOST_FIX}"),
    "lab 6 database settings": (LAB_6, SETTINGS_FIX),
    "lab 6 products": (LAB_6, PRODUCTS_FIX),
    "lab 6 table that lab 1 did not build": (LAB_6, NOT_LAB_1_FIX),
    "lab 6 documents": (LAB_6, DOCUMENTS_FIX),
    "lab 6 mcp server settings": (LAB_6, SETUP_FIX),
    "lab 6 memory without valkey, start": (
        LAB_6, f"{NO_HOST}. {HOST_FIX[: HOST_FIX.index(':') + 1]} ..."
    ),
    "lab 6 valkey network": (LAB_6, NETWORK_HINT),
    "lab 6 credentials": (LAB_6, CREDENTIALS_FIX),
}


@pytest.mark.parametrize(("readme", "quoted"), QUOTED_FIXES.values(), ids=QUOTED_FIXES)
def test_a_readme_quotes_each_fix_as_the_code_builds_it(readme, quoted):
    text = " ".join((REPO / readme).read_text(encoding="utf-8").split())

    assert " ".join(quoted.split()) in text


# The workshop cache's endpoint resolved to three addresses on the test events, one per subnet.
CACHE_ADDRESSES = 3


def test_the_readmes_state_how_long_an_unreachable_cache_takes_to_give_up():
    """The client connects to each address in turn, then waits once for a reply (see test_check)."""
    lab_5 = " ".join((REPO / LAB_5).read_text(encoding="utf-8").split())
    lab_6 = " ".join((REPO / LAB_6).read_text(encoding="utf-8").split())
    check = CACHE_ADDRESSES * PING_TIMEOUT_SECONDS + PING_TIMEOUT_SECONDS
    memory = CACHE_ADDRESSES * CONNECT_TIMEOUT_SECONDS + READ_TIMEOUT_SECONDS

    assert f"does not answer at all can take up to {check} seconds to give up." in lab_5
    assert f"does not answer at all can take up to {memory} seconds to give up." in lab_6
    assert f"up to {CONNECT_TIMEOUT_SECONDS} seconds to connect to each" in lab_6
    assert f"adds up to {READ_TIMEOUT_SECONDS} seconds." in lab_6


def test_the_lab_checks_page_states_the_bounded_history_read_and_the_retrieval_step():
    """The Lab 4 and 6 check reads one history row; the KB_ID line checks only the form."""
    text = " ".join((REPO / "docs/lab-checks.md").read_text(encoding="utf-8").split())
    seconds = re.fullmatch(r"(\d+)s", HISTORY_TIMEOUT)[1]

    assert f"reads one row of `{HISTORY_VIEW}` with a {seconds} second timeout" in text
    assert "A set `KB_ID` is checked for its form only" in text
    assert "`uv run python -m workshop_common.tools.kb`" in text
