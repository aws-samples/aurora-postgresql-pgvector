"""The root README, the six lab READMEs and the docs pages: the cover, badges, names and links.

The cover is a byte-identical copy of ``static/workshop-cover.png`` in the workshop content
repository. Its lab names are the names the READMEs use.
"""

import hashlib
import re
import struct
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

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
    "What you build",
    "The six labs",
    "Get started",
    "Set up once",
    "Lab checks",
    "Versions",
    "Cost and cleanup",
    "Security",
    "Contributing",
    "Resources",
    "License",
]
GET_STARTED_PATHS = ["At an AWS event", "In your own AWS account"]
DOCS = sorted((ROOT / "docs").glob("*.md"))
REPOSITORY = "aws-samples/aurora-postgresql-pgvector"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
BADGE_STYLE = "flat-square"
MAX_BADGES = 8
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
BADGE_LINE = re.compile(
    r"^\[!\[([^\]]+)\]\((https://img\.shields\.io/[^)\s]+)\)\]\(([^)\s]+)\)$")


def lab_readme(number):
    return ROOT / LABS[number][0] / "README.md"


def headings(text, level):
    """Return the headings of one level, outside fenced code blocks."""
    marks = "#" * level
    return re.findall(rf"^{marks} (.+)$", FENCE.sub("", text), re.MULTILINE)


def all_pages():
    return [README, *(lab_readme(number) for number in LABS), *DOCS]


def section(name):
    """Return the text of one level-2 section of the root README, without its heading."""
    text = README.read_text(encoding="utf-8").split(f"\n## {name}\n", 1)[1]
    return text.split("\n## ", 1)[0]


def claude_version(model_id):
    """Return the version in a Claude model ID, such as ``5.5`` for ``...claude-sonnet-5-5``."""
    return ".".join(model_id.rsplit("-", 2)[1:])


def badges():
    """Return ``(alt, image URL, link)`` for the badge row after the introduction."""
    text = README.read_text(encoding="utf-8")
    opening = text.split(f"# {TITLE}\n", 1)[1].split("\n## What you build", 1)[0].strip()
    intro, start, row, end = opening.rsplit("\n\n", 3)
    assert start == '<div align="center">'
    assert end == "</div>"
    assert "](https://catalog.workshops.aws/pgvector/en-US)" in intro
    assert "](#set-up-once)" in intro
    found = [BADGE_LINE.match(line) for line in row.splitlines()]
    assert all(found), row
    return [match.groups() for match in found]


def ci_push_branches():
    """Return the branches listed under ``on: push: branches:`` in the CI workflow."""
    text = CI_WORKFLOW.read_text(encoding="utf-8")
    block = re.search(r"^  push:\n    branches:\n((?:      - .+\n)+)", text, re.MULTILINE)
    return re.findall(r"- (\S+)", block.group(1)) if block else []


def test_the_cover_is_the_content_repository_image():
    data = COVER.read_bytes()

    assert hashlib.sha256(data).hexdigest() == COVER_SHA256
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", data[16:24]) == (2560, 1440)


def test_the_readme_opens_with_the_cover_then_the_title():
    lines = README.read_text(encoding="utf-8").splitlines()

    assert lines[0] == f"![{COVER_ALT}](docs/images/workshop-cover.png)"
    assert headings(README.read_text(encoding="utf-8"), 1) == [TITLE]


def test_the_badges_are_one_centered_row_after_the_workshop_link():
    sonnet = claude_version(pins.CLAUDE_SONNET)
    found = badges()

    assert [alt for alt, _, _ in found] == [
        "CI",
        "License",
        "Python",
        "Aurora PostgreSQL",
        "pgvector",
        "Strands Agents",
        f"Amazon Bedrock with Claude Sonnet {sonnet}",
    ]
    assert len(found) <= MAX_BADGES
    assert README.read_text(encoding="utf-8").count("](https://img.shields.io/") == len(found)


def test_every_badge_uses_one_style():
    for alt, image, _ in badges():
        assert parse_qs(urlsplit(image).query).get("style") == [BADGE_STYLE], alt


def test_the_ci_badge_shows_the_ci_workflow_on_main():
    [(image, link)] = [(image, link) for alt, image, link in badges() if alt == "CI"]
    url = urlsplit(image)

    assert url.path == f"/github/actions/workflow/status/{REPOSITORY}/{CI_WORKFLOW.name}"
    assert parse_qs(url.query).get("branch") == ["main"]
    assert link == (
        f"https://github.com/{REPOSITORY}/actions/workflows/{CI_WORKFLOW.name}?query=branch%3Amain"
    )
    assert "main" in ci_push_branches()


def test_the_versioned_badges_state_the_pins():
    paths = {alt: urlsplit(image).path for alt, image, _ in badges()}
    sonnet = claude_version(pins.CLAUDE_SONNET)
    expected = {
        "Python": f"/badge/Python-{pins.PYTHON_VERSION}_%28exact%29-",
        "Aurora PostgreSQL": f"/badge/Aurora_PostgreSQL-{pins.AURORA_ENGINE_VERSION}-",
        "pgvector": f"/badge/pgvector-{pins.PGVECTOR_VERSION}-",
        "Strands Agents": f"/badge/Strands_Agents-{pins.STRANDS_VERSION}-",
        f"Amazon Bedrock with Claude Sonnet {sonnet}": (
            f"/badge/Amazon_Bedrock-Claude_Sonnet_{sonnet}-"
        ),
    }

    for alt, prefix in expected.items():
        assert paths[alt].startswith(prefix), alt


def test_the_python_badge_links_to_set_up_once_and_the_license_badge_to_the_license():
    found = {alt: (urlsplit(image).path, link) for alt, image, link in badges()}

    assert found["Python"][1] == "#set-up-once"
    assert found["License"] == ("/badge/License-MIT--0-green", "LICENSE")


def test_the_root_readme_has_its_sections_in_order():
    assert headings(README.read_text(encoding="utf-8"), 2) == ROOT_SECTIONS


def test_get_started_offers_the_event_the_own_account_and_the_own_machine_paths():
    text = section("Get started")

    assert headings(text, 3) == GET_STARTED_PATHS
    assert "](#set-up-once)" in text


def test_the_event_path_names_the_code_editor_folder_and_claude_code():
    text = section("Get started").split("\n### At an AWS event\n", 1)[1].split("\n### ", 1)[0]
    text = " ".join(text.split())
    sonnet = claude_version(pins.CLAUDE_SONNET)

    assert "`/workshop/aurora-postgresql-pgvector`" in text
    assert f"Claude Code CLI, set up to use Claude Sonnet {sonnet} through Amazon Bedrock" in text


def test_set_up_once_clones_the_repository_before_it_installs_the_packages():
    text = section("Set up once")

    assert "git clone https://github.com/aws-samples/aurora-postgresql-pgvector.git" in text
    assert text.index("git clone") < text.index("uv sync --locked")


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
    text = " ".join(section("Set up once").split())

    assert all(permission in text for permission in MARKETPLACE_PERMISSIONS)
    assert "`AmazonBedrockFullAccess`" in text
    assert "a valid payment method for AWS Marketplace purchases" in text
    assert "up to 15 minutes" in text
    assert "These models need no use case form." in text
    asks = ("submit Anthropic's", "submit the form", "Bedrock access")
    assert [p.name for p in all_pages() if any(a in p.read_text("utf-8") for a in asks)] == []


def test_resources_link_the_agent_framework_the_labs_use():
    text = section("Resources")

    assert "[Strands Agents Documentation](https://strandsagents.com/docs/)" in text
    assert "bedrock/latest/userguide/agents.html" not in text


def test_cleanup_follows_the_guide_and_avoids_deleting_resources_by_name_alone():
    text = section("Cost and cleanup")
    steps = re.findall(r"^\d\. (.+)$", text, re.MULTILINE)
    assert len(steps) == 5, steps
    assert steps[0].index("`kb-s3-data-source`") < steps[0].index("`aurora-pg-demo-kb`")
    assert steps[1].index("`azflights-cache`") < steps[1].index("`azflights-cache-sg`")
    assert "workshop VPC" in steps[1]
    assert "three S3 buckets" in steps[2]
    assert steps[3].index("log group") < steps[3].index("CloudFormation stack")
    assert "`RDSOSMetrics`" in steps[4]
    lab_pages = [lab_readme(n).read_text(encoding="utf-8") for n in (2, 5)]
    for page in (text, *lab_pages):
        assert "](https://catalog.workshops.aws/pgvector/en-US/9-lab-cleanup)" in page
        assert "aws s3 rm" not in page
        assert "aws ec2 delete-security-group" not in page
        assert "aws elasticache delete-serverless-cache" not in page


def test_the_readme_links_every_docs_page():
    text = README.read_text(encoding="utf-8")

    assert DOCS
    for page in DOCS:
        assert re.search(rf"\]\(docs/{re.escape(page.name)}(#[^)]*)?\)", text), page.name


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
    text = section("Versions")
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
        assert f"| {pinned}" in text or f"`{pinned}`" in text, pinned
    assert f"major engine version {pins.VALKEY_MAJOR_VERSION}" in text


@pytest.mark.parametrize("path", all_pages(), ids=lambda path: str(path.relative_to(ROOT)))
def test_every_relative_link_resolves(path):
    for target in LINK.findall(FENCE.sub("", path.read_text(encoding="utf-8"))):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        file, _, anchor = target.partition("#")
        resolved = (path.parent / file).resolve() if file else path
        assert resolved.exists(), target
        if anchor:
            slugs = {
                re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-")
                for level in (2, 3)
                for heading in headings(resolved.read_text(encoding="utf-8"), level)
            }
            assert anchor in slugs, target


@pytest.mark.parametrize("path", all_pages(), ids=lambda path: str(path.relative_to(ROOT)))
def test_no_page_uses_a_dash_as_punctuation(path):
    text = path.read_text(encoding="utf-8")

    assert "—" not in text
    assert "–" not in text
