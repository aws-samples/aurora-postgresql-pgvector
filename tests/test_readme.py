"""The root README and the six lab READMEs: the cover, the lab names, the template and the links.

The cover is a byte-identical copy of ``static/workshop-cover.png`` in the workshop content
repository. Its lab names are the names the READMEs use.
"""

import hashlib
import re
import struct
from pathlib import Path

import pytest

from workshop_common import pins

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
COVER = ROOT / "docs" / "images" / "workshop-cover.png"
COVER_SHA256 = "16c6238de4f70ac693f859d67597b7f51a43922f03b90eb5dda2004bf40d2160"
TITLE = "Build Agentic AI Applications with pgvector on Amazon Aurora PostgreSQL"
LABS = {
    1: ("01-pgvector-fundamentals", "pgvector Fundamentals"),
    2: ("02-agentic-rag", "Agentic RAG"),
    3: ("03-aurora-ml", "In-Database AI with Aurora ML"),
    4: ("04-mcp-data-agent", "Query Your Data with MCP"),
    5: ("05-valkey-cache-memory", "Semantic Caching and Agent Memory"),
    6: ("06-capstone-multi-agent", "Capstone: Multi-Agent Assistant"),
}
NAMES = [name for _, name in LABS.values()]
COVER_ALT = (
    f"Workshop cover: {TITLE}, a self-paced workshop of six labs in 4 hours: "
    f"{', '.join(NAMES[:-1])}, and {NAMES[-1]}"
)
ROOT_SECTIONS = [
    "What you will build",
    "The six labs",
    "Choose how to run it",
    "Prerequisites",
    "Set up once",
    "Quick start",
    "Before you start",
    "Versions",
    "How the labs are built",
    "Cost and cleanup",
    "Security",
    "Resources",
    "Contributing",
    "License",
]
LAB_SECTIONS = [
    "Overview",
    "What you will learn",
    "Prerequisites",
    "Before you start",
    "Run it",
    "How it works",
    "Clean up",
]
CHECK = re.compile(r"uv run python -m workshop_common\.check (\d)")
LINK = re.compile(r"\]\(([^)\s]+)\)")
FENCE = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)
BADGE = r"^\[!\[([^\]]+)\]\(https://img\.shields\.io/badge/([^?)]+)"


def lab_readme(number):
    return ROOT / LABS[number][0] / "README.md"


def headings(text, level):
    """Return the headings of one level, outside fenced code blocks."""
    marks = "#" * level
    return re.findall(rf"^{marks} (.+)$", FENCE.sub("", text), re.MULTILINE)


def all_readmes():
    return [README, *(lab_readme(number) for number in LABS)]


def test_the_cover_is_the_content_repository_image():
    data = COVER.read_bytes()

    assert hashlib.sha256(data).hexdigest() == COVER_SHA256
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", data[16:24]) == (2560, 1440)


def test_the_readme_opens_with_the_cover_then_the_title():
    lines = README.read_text(encoding="utf-8").splitlines()

    assert lines[0] == f"![{COVER_ALT}](docs/images/workshop-cover.png)"
    assert headings(README.read_text(encoding="utf-8"), 1) == [TITLE]


def test_the_python_badge_follows_the_title():
    lines = README.read_text(encoding="utf-8").splitlines()
    after_title = lines[lines.index(f"# {TITLE}") + 1 :]
    first = next(line for line in after_title if line.strip())

    assert first.startswith("[![Python](https://img.shields.io/badge/Python-")
    assert first.endswith("](#set-up-once)")


def test_the_badges_follow_the_title_and_state_the_pins():
    text = README.read_text(encoding="utf-8")
    header = text.split(f"# {TITLE}\n", 1)[1].lstrip("\n").split("\n\n", 1)[0]
    badges = re.findall(BADGE, header, re.MULTILINE)
    sonnet = ".".join(pins.CLAUDE_SONNET.rsplit("-", 2)[1:])

    assert len(badges) == len(header.splitlines())
    assert [alt for alt, _ in badges] == [
        "Python",
        "Aurora PostgreSQL",
        "Amazon Bedrock",
        f"Claude Sonnet {sonnet}",
        "pgvector",
        "Strands Agents",
        "License",
    ]
    paths = dict(badges)
    assert paths["Python"].startswith(f"Python-{pins.PYTHON_VERSION}_%28exact%29-")
    assert paths["Aurora PostgreSQL"].startswith(
        f"Aurora_PostgreSQL-{pins.AURORA_ENGINE_VERSION}-"
    )
    assert paths[f"Claude Sonnet {sonnet}"].startswith(f"Claude-Sonnet_{sonnet}-")


def test_the_root_readme_has_its_sections_in_order():
    assert headings(README.read_text(encoding="utf-8"), 2) == ROOT_SECTIONS


def test_set_up_once_clones_the_repository_before_it_installs_the_packages():
    section = README.read_text(encoding="utf-8").split("\n## Set up once\n", 1)[1]
    section = section.split("\n## ", 1)[0]

    assert "git clone https://github.com/aws-samples/aurora-postgresql-pgvector.git" in section
    assert section.index("git clone") < section.index("uv sync --locked")


MARKETPLACE_PERMISSIONS = (
    "`aws-marketplace:Subscribe`",
    "`aws-marketplace:Unsubscribe`",
    "`aws-marketplace:ViewSubscriptions`",
)


def test_set_up_once_names_what_the_marketplace_subscription_needs_and_no_form():
    """Serverless models are on by default, and the first call to Claude subscribes the account.

    AWS's guide asks for Anthropic's use case form only for older Anthropic models, not for
    Claude Sonnet 5.5 or Claude Haiku 5.5, so no README asks for it, nor for Bedrock model access.
    """
    section = README.read_text(encoding="utf-8").split("\n## Set up once\n", 1)[1]
    section = " ".join(section.split("\n## ", 1)[0].split())
    readmes = [README, *(lab_readme(number) for number in LABS)]

    assert all(permission in section for permission in MARKETPLACE_PERMISSIONS)
    assert "`AmazonBedrockFullAccess`" in section
    assert "a valid payment method for AWS Marketplace purchases" in section
    assert "up to 15 minutes" in section
    assert "These models need no use case form." in section
    asks = ("submit Anthropic's", "submit the form", "Bedrock access")
    assert [p.name for p in readmes if any(a in p.read_text("utf-8") for a in asks)] == []


def test_resources_link_the_agent_framework_the_labs_use():
    section = README.read_text(encoding="utf-8").split("\n## Resources\n", 1)[1]
    section = section.split("\n## ", 1)[0]

    assert "[Strands Agents Documentation](https://strandsagents.com/docs/)" in section
    assert "bedrock/latest/userguide/agents.html" not in section


def test_the_lab_table_uses_the_cover_names():
    text = README.read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d) \| \[([^\]]+)\]\(([^)]+)\) \|", text, re.MULTILINE)

    assert rows == [(str(n), name, f"{folder}/") for n, (folder, name) in LABS.items()]


@pytest.mark.parametrize("number", LABS)
def test_each_lab_readme_is_titled_with_its_cover_name(number):
    text = lab_readme(number).read_text(encoding="utf-8")

    assert text.splitlines()[0] == f"# Lab {number}: {LABS[number][1]}"
    assert headings(text, 1) == [f"Lab {number}: {LABS[number][1]}"]


@pytest.mark.parametrize("number", LABS)
def test_each_lab_readme_follows_the_template(number):
    assert headings(lab_readme(number).read_text(encoding="utf-8"), 2) == LAB_SECTIONS


@pytest.mark.parametrize("number", LABS)
def test_each_lab_readme_runs_its_own_check(number):
    checks = CHECK.findall(lab_readme(number).read_text(encoding="utf-8"))

    assert checks
    assert set(checks) == {str(number)}


def test_the_versions_table_states_the_pins():
    section = README.read_text(encoding="utf-8").split("\n## Versions\n", 1)[1].split("\n## ")[0]
    for pinned in (
        pins.PYTHON_VERSION,
        pins.AURORA_ENGINE_VERSION,
        pins.PGVECTOR_VERSION,
        pins.STRANDS_VERSION,
        pins.POSTGRES_MCP_SERVER_VERSION,
        pins.CLAUDE_SONNET,
        pins.CLAUDE_HAIKU,
        pins.EMBEDDING_MODEL,
    ):
        assert f"| {pinned}" in section or f"`{pinned}`" in section, pinned
    assert f"major engine version {pins.VALKEY_MAJOR_VERSION}" in section


@pytest.mark.parametrize("path", all_readmes(), ids=lambda path: str(path.relative_to(ROOT)))
def test_every_relative_link_resolves(path):
    for target in LINK.findall(FENCE.sub("", path.read_text(encoding="utf-8"))):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        file, _, anchor = target.partition("#")
        resolved = (path.parent / file).resolve()
        assert resolved.exists(), target
        if anchor:
            slugs = {
                re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-")
                for level in (2, 3)
                for heading in headings(resolved.read_text(encoding="utf-8"), level)
            }
            assert anchor in slugs, target


@pytest.mark.parametrize("path", all_readmes(), ids=lambda path: str(path.relative_to(ROOT)))
def test_no_readme_uses_a_dash_as_punctuation(path):
    text = path.read_text(encoding="utf-8")

    assert "—" not in text
    assert "–" not in text
