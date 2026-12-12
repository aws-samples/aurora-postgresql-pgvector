#!/usr/bin/env python3
"""Fail when the sample labs drift from the workshop's pinned models and engine.

Run from the repository root:

    python3 -I scripts/check_pins.py

Prints one ``path:line: reason`` per problem (``path:cell N:line M: reason`` inside
notebooks, with N counted from 0) and exits 1 if there are any.
"""

import json
import re
import shlex
import sys
import tomllib
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from workshop_common.pins import (  # noqa: E402  # python3 -I leaves ROOT off sys.path
    ALLOWED_MODEL_IDS,
    AURORA_ENGINE_VERSION,
    CLAUDE_HAIKU,
    CLAUDE_SONNET,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    PGVECTOR_VERSION,
    POSTGRES_MCP_SERVER_VERSION,
    PYTHON_VERSION,
    STRANDS_VERSION,
    UV_VERSION,
    VALKEY_BUNDLE_IMAGE,
    VALKEY_MAJOR_VERSION,
)

SCANNED_PATHS = (
    "01-pgvector-fundamentals",
    "02-agentic-rag",
    "03-aurora-ml",
    "04-mcp-data-agent",
    "05-valkey-cache-memory",
    "06-capstone-multi-agent",
    "cloudformation",
    "workshop_common",
    "pyproject.toml",
    "uv.lock",
    "README.md",
)
SCANNED_SUFFIXES = frozenset(
    {".py", ".sql", ".md", ".yml", ".yaml", ".ipynb", ".txt", ".sh", ".toml", ".lock"})
SKIPPED_DIR_NAMES = frozenset({".venv", "venv", "__pycache__", "tests", "scripts"})
DATA_DIR_NAMES = frozenset({"data", "datasets"})
CODE_SUFFIXES = frozenset({".py", ".sql", ".ipynb"})
REMOVED_LAB_DIRS = (
    "01-semantic-search",
    "02-product-recommendations",
    "03-retrieval-augmented-generation",
    "04-aurora-ml-movie-recommendations",
    "05-blaize-bazaar",
    "06-incident-detection",
    "07-aurora-ml-chatbot",
    "08-valkey-chatbot",
    "09-knowledge-base-agent",
    "10-capstone-agent",
)
SDK_BANNED_PREFIXES = (
    "02-agentic-rag/", "03-aurora-ml/", "04-mcp-data-agent/", "05-valkey-cache-memory/",
    "06-capstone-multi-agent/", "workshop_common/")
SDK_BANNED_FILES = frozenset({"pyproject.toml"})
REQUIREMENT_FILE = re.compile(r"(?:^|/)(?:requirements[\w.-]*\.txt|pyproject\.toml)$")
STRANDS_FILE = re.compile(r"(?:^|/)(?:requirements[\w.-]*\.txt|pyproject\.toml|uv\.lock)$")

MODEL_ID = re.compile(
    r"(?:global\.|us\.|eu\.|apac\.)?"
    r"(?:anthropic\.claude|amazon\.(?:titan|nova)|cohere\.|meta\.llama|mistral\.)"
    r"[a-z0-9.:-]*[a-z0-9]"
)
SAMPLING = re.compile(
    r"""(?<!\w)(?:temperature|top_p|topP)\s*=(?![=>])"""
    r"""|['"]temperature['"]\s*:"""
    r"""|['"](?:topP|top_p|topK|top_k)['"]\s*:"""
    r"""|(?:inferenceConfig|model_kwargs)[^\n]*\b(?:topP|top_p|topK|top_k)\s*[=:]"""
    r"""|json[b]?_build_object\s*\(.*['"]temperature['"]\s*,""",
    re.IGNORECASE,
)
TOP_K_ASSIGNMENT = re.compile(r"(?<!\w)top_?k\s*=(?![=>])", re.IGNORECASE)
MODEL_CALL_CONTEXT = re.compile(
    r"BedrockModel\(|inferenceConfig|model_kwargs|additional_model_request_fields"
    r"|additionalModelRequestFields|anthropic_version")
LINE_RULES = (
    ("thinking parameter on a Claude call (Sonnet 5.5 returns 400)",
     re.compile(r"""['"]?\bthinking['"]?\s*[:=]""")),
    ("index-based Claude output parsing", re.compile(
        r"""\bcontent['"]?\s*\]?\s*\[\s*0\s*\]|->\s*'content'\s*->\s*0""", re.IGNORECASE)),
    ("reference to a removed lab", re.compile(
        "|".join(re.escape(name) for name in REMOVED_LAB_DIRS) + r"|blaize|incident detection",
        re.IGNORECASE)),
    ("retired Claude or Nova name", re.compile(
        r"Claude (?:2|3|Instant|Sonnet 4|Haiku 4|Opus 4|Sonnet 5(?!\.5)|Haiku 3)\b"
        r"|\bNova (?:Micro|Lite|Pro)\b")),
)
SDK_REASON = "LangChain or Anthropic SDK in a lab"
SDK_CODE = re.compile(r"^\s*(?:import|from)\s+(?:langchain\w*|anthropic(?!\w))")
SDK_REQUIREMENT = re.compile(r"""^\s*["']?(?:langchain[\w-]*|anthropic)(?![\w.])""")
SDK_PIP = re.compile(r"pip3?\s+install\b[^\n]*\s(?:langchain[\w-]*|anthropic)(?![\w.])")
SERVER_ROOT = "04-mcp-data-agent"
SERVER_PYPROJECT = f"{SERVER_ROOT}/mcp-server/pyproject.toml"
SERVER_LOCK = f"{SERVER_ROOT}/mcp-server/uv.lock"
SERVER_PACKAGE = "awslabs.postgres-mcp-server"
SERVER_PIN_REASON = f"{SERVER_PACKAGE} must be pinned to =={POSTGRES_MCP_SERVER_VERSION}"
SERVER_REQUIREMENT = re.compile(r"awslabs[._-]postgres[._-]mcp[._-]server(?![\w.-])")
SERVER_EXACT_REQUIREMENT = re.compile(
    r"awslabs[._-]postgres[._-]mcp[._-]server\s*==\s*"
    + re.escape(POSTGRES_MCP_SERVER_VERSION) + r"(?![\w.])")
SERVER_LOCK_ENTRY = (
    f'name = "awslabs-postgres-mcp-server"\nversion = "{POSTGRES_MCP_SERVER_VERSION}"')
SDK_LOCK_DIRECT = re.compile(r'requires-dist\s*=.*\bname\s*=\s*"(?:langchain[\w-]*|anthropic)"')
LOCK_VERSION_LINE = f'version = "{STRANDS_VERSION}"'
LOCK_ENTRY = re.compile(r'^name = "([^"]+)"\nversion = "([^"]+)"', re.MULTILINE)
PRE_RELEASE = re.compile(r"\d(?:a|b|rc)\d*(?:\.|$)|\.?dev\d*(?:\.|$)")
OTEL_CONTRIB_PRE_RELEASE = re.compile(r"^0\.\d+b\d+$")
STRANDS_NAME = re.compile(r"(?<![\w.-])strands-agents(?![\w-])")


VALKEY_MAJOR_FLAG = re.compile(r"--major-engine-version[ =](\d+)")


def valkey_major_problems(where, line):
    """Return a problem for a ``--major-engine-version`` other than the pinned Valkey major."""
    return [
        f"{where}: Valkey major engine version must be {VALKEY_MAJOR_VERSION}"
        for found in VALKEY_MAJOR_FLAG.finditer(line)
        if found.group(1) != VALKEY_MAJOR_VERSION
    ]


VALKEY_IMAGE_REFERENCE = re.compile(r"valkey/valkey-bundle:[\w.-]+")
CI_WORKFLOW = ".github/workflows/ci.yml"


def valkey_image_problems(where, line):
    """Return a problem for each Valkey bundle image reference other than the pinned image."""
    return [
        f"{where}: Valkey image must be {VALKEY_BUNDLE_IMAGE}"
        for found in VALKEY_IMAGE_REFERENCE.finditer(line)
        if found.group(0) != VALKEY_BUNDLE_IMAGE
    ]


def check_ci_workflow():
    """Return problems unless the CI workflow runs exactly the pinned Valkey bundle image."""
    path = ROOT / CI_WORKFLOW
    if not path.is_file():
        return [f"{CI_WORKFLOW}:1: CI workflow missing"]
    text = path.read_text(encoding="utf-8")
    problems = []
    for number, line in enumerate(text.splitlines(), start=1):
        problems.extend(valkey_image_problems(f"{CI_WORKFLOW}:{number}", line))
    if VALKEY_BUNDLE_IMAGE not in text:
        problems.append(f"{CI_WORKFLOW}:1: no step runs the pinned Valkey image")
    return problems


PYTHON_VERSION_FILE = ".python-version"
REQUIRED_PYPROJECTS = ("pyproject.toml", SERVER_PYPROJECT)
IGNORED_PYTHON_DIRS = frozenset({
    ".git", ".local", ".venv", "venv", "node_modules", ".pytest_cache", "__pycache__"})
REQUIRES_PYTHON = re.compile(r'^\s*requires-python\s*=\s*"([^"]*)"', re.MULTILINE)
CI_PYTHON_VERSION = re.compile(r"^\s*python-version:\s*[\"']?([^\"'\s#]*)", re.MULTILINE)
README_PYTHON_VERSION = re.compile(
    r"\bPython (\d+\.\d+(?:\.\d+)?\+?)(?!\d|\.\d)"
    r"|\bPython-(\d+(?:\.\d+)*)(?:%2B|\+)?(?![\d.])"
    r"|^\|\s*Python\s*\|\s*([^|]*?)\s*\|",
    re.MULTILINE,
)


def repository_files(pattern):
    """Return the files under ROOT matching ``pattern``, outside caches and virtualenvs."""
    return sorted(
        path for path in ROOT.rglob(pattern)
        if path.is_file() and not IGNORED_PYTHON_DIRS.intersection(path.relative_to(ROOT).parts)
    )


def relative_path(path):
    """Return ``path`` relative to ROOT with forward slashes."""
    return path.relative_to(ROOT).as_posix()


def check_python_version_files():
    """Return problems unless the root and every other ``.python-version`` hold the pin."""
    problems = []
    if not (ROOT / PYTHON_VERSION_FILE).is_file():
        problems.append(f"{PYTHON_VERSION_FILE}:1: file missing, must contain {PYTHON_VERSION}")
    for path in repository_files(PYTHON_VERSION_FILE):
        if path.read_text(encoding="utf-8").strip() != PYTHON_VERSION:
            problems.append(f"{relative_path(path)}:1: must contain {PYTHON_VERSION}")
    return problems


def check_requires_python():
    """Return problems for every ``pyproject.toml``: its Python range and its version file.

    Each must say ``requires-python = "==<pinned minor>.*"`` and sit beside a
    ``.python-version``, because uv stops looking for that file at a project's root. The
    root and server projects must exist.
    """
    major, minor, _ = PYTHON_VERSION.split(".")
    expected = f"=={major}.{minor}.*"
    problems = [f"{name}:1: file missing" for name in REQUIRED_PYPROJECTS
                if not (ROOT / name).is_file()]
    for path in repository_files("pyproject.toml"):
        relative = relative_path(path)
        text = path.read_text(encoding="utf-8")
        found = REQUIRES_PYTHON.search(text)
        if not (found and found.group(1) == expected):
            number = text.count("\n", 0, found.start()) + 1 if found else 1
            problems.append(f'{relative}:{number}: requires-python must be "{expected}"')
        if path.parent != ROOT and not (path.parent / PYTHON_VERSION_FILE).is_file():
            problems.append(
                f"{relative}:1: no {PYTHON_VERSION_FILE} beside it, uv would pick its own Python")
    return problems


def workflow_files():
    """Return the GitHub Actions workflow files, ``.yml`` then ``.yaml``."""
    workflows = ROOT / ".github" / "workflows"
    return sorted(workflows.glob("*.yml")) + sorted(workflows.glob("*.yaml"))


def check_ci_python_version():
    """Return a problem for each workflow ``python-version`` other than the pin.

    ``ci.yml`` must set one. A missing ``ci.yml`` is reported once, by ``check_ci_workflow``.
    """
    problems = []
    for path in workflow_files():
        relative = relative_path(path)
        text = path.read_text(encoding="utf-8")
        found = list(CI_PYTHON_VERSION.finditer(text))
        if not found and relative == CI_WORKFLOW:
            problems.append(
                f"{relative}:1: no setup-python step sets python-version {PYTHON_VERSION}")
        problems.extend(
            f"{relative}:{text.count(chr(10), 0, match.start(1)) + 1}: "
            f"python-version must be {PYTHON_VERSION}"
            for match in found if match.group(1) != PYTHON_VERSION
        )
    return problems


def check_readme_python_version():
    """Return a problem for each README line that states a Python version other than the pin.

    It reads ``Python 3.x[.y]``, the ``Python-3.x.y`` badge and a ``| Python | ... |`` row.
    """
    problems = []
    for path in repository_files("README.md"):
        text = path.read_text(encoding="utf-8")
        for match in README_PYTHON_VERSION.finditer(text):
            stated = next(group for group in match.groups() if group is not None)
            if stated != PYTHON_VERSION:
                number = text.count("\n", 0, match.start()) + 1
                problems.append(
                    f"{relative_path(path)}:{number}: Python version must be {PYTHON_VERSION}")
    return problems


def check_python_version():
    """Return problems wherever the interpreter version drifts from ``PYTHON_VERSION``."""
    return (check_python_version_files() + check_requires_python()
            + check_ci_python_version() + check_readme_python_version())


WORKFLOW_PIP_INSTALL = re.compile(r"\bpip3?\s+install\b(.*)")
PIP_ARGUMENT_FLAGS = frozenset({"-r", "--requirement", "-c", "--constraint"})
PIP_EXACT_REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^=\s]+)$")
LOCK_FILES = ("uv.lock", SERVER_LOCK)


def normalized_name(name):
    """Return a package name in the form uv.lock uses."""
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_versions():
    """Return ``{name: [(lock file, version), ...]}`` from the root and server locks."""
    found = {}
    for relative in LOCK_FILES:
        path = ROOT / relative
        if path.is_file():
            for name, version in LOCK_ENTRY.findall(path.read_text(encoding="utf-8")):
                found.setdefault(normalized_name(name), []).append((relative, version))
    return found


def pip_requirements(command):
    """Return the requirement arguments of one ``pip install`` command line."""
    command = re.split(r"\s(?:&&|\|\||;|\|)\s|\s#", command)[0]
    try:
        tokens = shlex.split(command)
    except ValueError:
        return [command.strip()]
    requirements, skip = [], False
    for token in tokens:
        if skip:
            skip = False
        elif token in PIP_ARGUMENT_FLAGS:
            skip = True
        elif not token.startswith("-"):
            requirements.append(token)
    return requirements


def pip_problem(where, requirement, locked):
    """Return the problem for one pip requirement, or an empty list."""
    exact = PIP_EXACT_REQUIREMENT.match(requirement)
    if not exact:
        return [f"{where}: pip install {requirement} must name an exact == version"]
    name, version = normalized_name(exact.group(1)), exact.group(2)
    entries = locked.get(name, [])
    if entries and all(version != locked_version for _, locked_version in entries):
        lock_file, locked_version = entries[0]
        return [f"{where}: pip install {requirement} differs from {lock_file} {locked_version}"]
    return []


def check_workflow_pip_installs():
    """Return problems for each workflow ``pip install`` that is not exact or not as locked."""
    locked = locked_versions()
    problems = []
    for path in workflow_files():
        relative = relative_path(path)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            found = WORKFLOW_PIP_INSTALL.search(line)
            for requirement in pip_requirements(found.group(1)) if found else []:
                problems.extend(pip_problem(f"{relative}:{number}", requirement, locked))
    return problems


PROJECT_PYPROJECT = "pyproject.toml"
PROJECT_LOCK = "uv.lock"


def project_requirements(data):
    """Return the root project's requirements: its dependencies and every dependency group."""
    requirements = list(data.get("project", {}).get("dependencies", []))
    for group in data.get("dependency-groups", {}).values():
        requirements.extend(item for item in group if isinstance(item, str))
    return requirements


def requirement_problem(where, requirement, locked):
    """Return the problem for one root requirement, or an empty list."""
    exact = PIP_EXACT_REQUIREMENT.match(requirement)
    if not exact:
        return [f"{where}: {requirement} must name an exact == version"]
    locked_version = locked.get(normalized_name(exact.group(1)))
    if locked_version is None:
        return [f"{where}: {requirement} is not in {PROJECT_LOCK}; run uv lock"]
    if locked_version != exact.group(2):
        return [f"{where}: {requirement} differs from {PROJECT_LOCK} {locked_version}; run uv lock"]
    return []


def check_project_requirements():
    """Return problems unless every root requirement, dev tools included, is exact and locked.

    Covers ``[project] dependencies`` and each ``[dependency-groups]`` group, so a tool pinned
    only for development, such as ruff, is held like a runtime package. A missing root
    ``pyproject.toml`` is reported by the Python version rule.
    """
    path = ROOT / PROJECT_PYPROJECT
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        return [f"{PROJECT_PYPROJECT}:1: not valid TOML ({error})"]
    lock = ROOT / PROJECT_LOCK
    lock_text = lock.read_text(encoding="utf-8") if lock.is_file() else ""
    locked = {normalized_name(name): version for name, version in LOCK_ENTRY.findall(lock_text)}
    problems = []
    for requirement in project_requirements(data):
        index = text.find(f'"{requirement}"')
        number = text.count("\n", 0, index) + 1 if index >= 0 else 1
        problems.extend(requirement_problem(f"{PROJECT_PYPROJECT}:{number}", requirement, locked))
    return problems


WORKFLOW_PERMISSIONS = re.compile(r"^permissions:", re.MULTILINE)


def check_workflow_permissions():
    """Return a problem for each workflow without a top-level ``permissions`` block.

    Without one, every job's ``GITHUB_TOKEN`` gets the repository's default permissions,
    which can include write access. A job that needs more widens the block for itself.
    """
    return [
        f"{relative_path(path)}:1: no top-level permissions block; add one that grants "
        "contents: read, and widen it only in a job that needs more"
        for path in workflow_files()
        if not WORKFLOW_PERMISSIONS.search(path.read_text(encoding="utf-8"))
    ]


def aurora_prose_rule():
    """Return the pattern for PostgreSQL versions other than the pinned engine."""
    pinned = re.escape(AURORA_ENGINE_VERSION)
    return re.compile(rf"PostgreSQL (?!{pinned}\b)\d{{2}}\.\d+\b")


SHIELDS_BADGE = re.compile(r"img\.shields\.io/badge/([^)?\s\"']+)")
BADGE_FIELD_SEPARATOR = re.compile(r"(?<!-)-(?!-)")
VERSION_NUMBER = re.compile(r"\d+(?:\.\d+)+")


def claude_version(model_id):
    """Return the version in a Claude model ID, such as ``5.5`` for ``...claude-sonnet-5-5``."""
    return ".".join(model_id.rsplit("-", 2)[1:])


def badge_pins():
    """Return each versioned badge's name, as the badge reads, with the version it must state."""
    return (
        ("Aurora PostgreSQL", AURORA_ENGINE_VERSION),
        ("Claude Sonnet", claude_version(CLAUDE_SONNET)),
        ("Claude Haiku", claude_version(CLAUDE_HAIKU)),
        ("Amazon Bedrock Claude Sonnet", claude_version(CLAUDE_SONNET)),
        ("pgvector", PGVECTOR_VERSION),
        ("Strands Agents", STRANDS_VERSION),
    )


def badge_text(path):
    """Return what a shields.io static badge reads: its label and message, without the colour.

    The path is ``label-message-colour``. In it ``--`` is a dash, ``_`` a space and ``__`` an
    underscore.
    """
    fields = BADGE_FIELD_SEPARATOR.split(unquote(path))[:-1]
    text = " ".join(fields).replace("--", "-").replace("__", "\0").replace("_", " ")
    return text.replace("\0", "_")


def badge_problems(where, line):
    """Return a problem for each shields.io badge on the line that states a version not pinned.

    The Python badge is held by ``check_readme_python_version``.
    """
    problems = []
    for match in SHIELDS_BADGE.finditer(line):
        text = badge_text(match.group(1))
        for name, pinned in badge_pins():
            stated = VERSION_NUMBER.findall(text[len(name):]) if text.startswith(name) else []
            if any(version != pinned for version in stated):
                problems.append(f"{where}: {name} badge must state {pinned}")
    return problems


def scanned_files():
    """Yield every file under the existing SCANNED_PATHS whose suffix is scanned.

    Under ``data`` directories only code files (``.py``, ``.sql``, ``.ipynb``) are scanned.
    """
    for name in SCANNED_PATHS:
        path = ROOT / name
        candidates = [path] if path.is_file() else sorted(path.rglob("*"))
        for file in candidates:
            if not file.is_file() or file.suffix not in SCANNED_SUFFIXES:
                continue
            parts = file.relative_to(ROOT).parts
            if SKIPPED_DIR_NAMES.intersection(parts):
                continue
            if DATA_DIR_NAMES.intersection(parts) and file.suffix not in CODE_SUFFIXES:
                continue
            yield file


def check_scan_roots():
    """Return a problem for each scan root that does not exist."""
    return [f"{name}: scan root missing" for name in SCANNED_PATHS if not (ROOT / name).exists()]


def sdk_banned(relative):
    """Return True where LangChain and the Anthropic SDK must not appear."""
    return relative in SDK_BANNED_FILES or relative.startswith(SDK_BANNED_PREFIXES)


def allowed_model(line, match):
    """Return True for an allowed model ID, or for the foundation model of a pinned global profile.

    An IAM policy for a global inference profile also names the model behind it, as
    ``foundation-model/<id>`` in a Bedrock ARN, so only that form of the ID is allowed.
    """
    found = match.group(0)
    if found in ALLOWED_MODEL_IDS:
        return True
    return (line[:match.start()].endswith(":foundation-model/")
            and f"global.{found}" in ALLOWED_MODEL_IDS)


def model_problems(where, line):
    """Return a problem for each model ID on the line that is not allowed."""
    problems = []
    for match in MODEL_ID.finditer(line):
        if line[match.end():match.end() + 1] == "*":
            continue
        if not allowed_model(line, match):
            problems.append(f"{where}: model ID {match.group(0)} is not allowed")
    return problems


def sdk_problems(where, relative, line):
    """Return a problem when the line imports or requires LangChain or the Anthropic SDK."""
    if not sdk_banned(relative):
        return []
    is_requirement = bool(REQUIREMENT_FILE.search(relative))
    hit = SDK_CODE.search(line) or SDK_PIP.search(line)
    hit = hit or (is_requirement and SDK_REQUIREMENT.search(line))
    hit = hit or (relative.endswith("uv.lock") and SDK_LOCK_DIRECT.search(line))
    return [f"{where}: {SDK_REASON}"] if hit else []


def sampling_hit(line):
    """Return True when the line sets a sampling parameter on a Claude call.

    ``top_k`` and ``topK`` also name retrieval limits, so a bare assignment counts only on a
    line that is itself a model call.
    """
    if SAMPLING.search(line):
        return True
    return bool(TOP_K_ASSIGNMENT.search(line) and MODEL_CALL_CONTEXT.search(line))


def check_line(where, relative, line):
    """Return the problems on one line of one file or notebook cell."""
    problems = model_problems(where, line)
    if sampling_hit(line):
        problems.append(f"{where}: sampling parameter on a Claude call")
    for reason, pattern in LINE_RULES:
        if pattern.search(line):
            problems.append(f"{where}: {reason}")
    if aurora_prose_rule().search(line):
        problems.append(f"{where}: Aurora version prose")
    problems.extend(badge_problems(where, line))
    problems.extend(valkey_major_problems(where, line))
    problems.extend(valkey_image_problems(where, line))
    problems.extend(pgvector_image_problems(where, line))
    return problems + sdk_problems(where, relative, line)


def strands_problem(where, line):
    """Return a problem for a strands-agents requirement that is not exactly pinned."""
    match = STRANDS_NAME.search(line)
    if not match or re.search(rf"==\s*{re.escape(STRANDS_VERSION)}(?![\w.])", line[match.end():]):
        return []
    return [f"{where}: strands-agents must be pinned to =={STRANDS_VERSION}"]


def check_strands(relative, lines):
    """Return problems for strands-agents requirements in dependency files."""
    if not STRANDS_FILE.search(relative):
        return []
    problems = []
    for number, line in enumerate(lines, start=1):
        where = f"{relative}:{number}"
        if relative.endswith("uv.lock"):
            version = lines[number].strip() if number < len(lines) else ""
            if line.strip() == 'name = "strands-agents"' and version != LOCK_VERSION_LINE:
                problems.append(f"{where}: strands-agents must be pinned to =={STRANDS_VERSION}")
        else:
            problems.extend(strands_problem(where, line))
    return problems


def check_lock_pre_releases(relative, text):
    """Return a problem for each locked package at a pre-release version not allowed."""
    problems = []
    for match in LOCK_ENTRY.finditer(text):
        name, version = match.groups()
        # OpenTelemetry Python contrib: no stable channel upstream; pinned through strands-agents.
        allowed = name.startswith("opentelemetry-") and OTEL_CONTRIB_PRE_RELEASE.match(version)
        if PRE_RELEASE.search(version) and not allowed:
            number = text.count("\n", 0, match.start()) + 1
            problems.append(f"{relative}:{number}: pre-release {name} {version} in the lock")
    return problems


def check_mcp_server(relative, text):
    """Return problems for the PostgreSQL MCP server's requirement and lock entry.

    The server runs from its own project, so the pin lives there and nowhere else: the
    requirement must use ``==`` and the lock must hold the same version.
    """
    if relative == SERVER_PYPROJECT:
        lines = text.splitlines()
        named = [n for n, line in enumerate(lines, start=1) if SERVER_REQUIREMENT.search(line)]
        loose = [n for n in named if not SERVER_EXACT_REQUIREMENT.search(lines[n - 1])]
        if not named or loose:
            return [f"{relative}:{(loose or [1])[0]}: {SERVER_PIN_REASON}"]
    if relative == SERVER_LOCK and SERVER_LOCK_ENTRY not in text:
        return [f"{relative}:1: {SERVER_PACKAGE} must be locked at =={POSTGRES_MCP_SERVER_VERSION}"]
    return []


def check_server_files():
    """Return a problem for each server project file that is missing."""
    if SERVER_ROOT not in SCANNED_PATHS:
        return []
    missing = ((SERVER_PYPROJECT, "server pyproject"), (SERVER_LOCK, "server lock"))
    return [f"{path}: {label} missing" for path, label in missing if not (ROOT / path).is_file()]


PGVECTOR_IMAGE_REFERENCE = re.compile(r"pgvector/pgvector:[\w.-]+")
UV_EXACT_PIN = re.compile(r"(?<![\w.-])uv==([^\s\"'`,;)]+)")
README_UV_VERSION = re.compile(r"(?<![\w./-])uv`?(?:\]\([^)\s]*\))?(?:==|\s+)v?(\d+(?:\.\d+)+)")
SERVER_STATED_PIN = re.compile(r"awslabs[._-]postgres[._-]mcp[._-]server\s*==\s*([\w.]+)")
VERSIONS_HEADING = "## Versions"
TABLE_ROW = re.compile(r"^\|\s*([^|]*?)\s*\|\s*([^|]*?)\s*\|\s*$")
TABLE_RULE = re.compile(r"^[\s:-]+$")
ACTION_REFERENCE = re.compile(r"^\s*(?:-\s+)?uses:\s*[\"']?([^\s\"'@#]+)@([^\s\"'#]+)")
FULL_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
# The image every CI job runs on. GitHub moves its -latest labels to a new image on its own
# calendar; run 48733793127 (e5fa348, December 2026) logged "Image: ubuntu-26.04" in every job.
RUNNER_IMAGE = "ubuntu-26.04"
RUNS_ON = re.compile(r"^\s*runs-on:\s*[\"']?([^\s\"'#]*)")
LATEST_RUNNER = re.compile(r"(?<![\w.-])[a-z]+-latest(?![\w.-])")


def pgvector_image():
    """Return the CI database image: the pinned pgvector on the Aurora engine's major."""
    return f"pgvector/pgvector:{PGVECTOR_VERSION}-pg{AURORA_ENGINE_VERSION.split('.')[0]}"


def pgvector_image_problems(where, line):
    """Return a problem for each pgvector image reference other than ``pgvector_image()``."""
    return [
        f"{where}: pgvector image must be {pgvector_image()}"
        for found in PGVECTOR_IMAGE_REFERENCE.finditer(line)
        if found.group(0) != pgvector_image()
    ]


def uv_pin_problems(where, line):
    """Return a problem for each ``uv==X.Y.Z`` on the line other than the pinned uv."""
    return [
        f"{where}: uv must be {UV_VERSION}"
        for found in UV_EXACT_PIN.finditer(line)
        if found.group(1) != UV_VERSION
    ]


def action_problems(where, line):
    """Return a problem when the line uses a GitHub Action by tag or branch, not by commit.

    A local action (``./path``) has no ``@`` and passes.
    """
    found = ACTION_REFERENCE.match(line)
    if not found or FULL_COMMIT_SHA.fullmatch(found.group(2)):
        return []
    return [f"{where}: {found.group(1)}@{found.group(2)} must be pinned to a full commit SHA, "
            "with the tag in a comment"]


def runner_problems(where, line):
    """Return a problem for a ``runs-on`` other than ``RUNNER_IMAGE``, or for a -latest label."""
    found = RUNS_ON.match(line)
    if found:
        if found.group(1) == RUNNER_IMAGE:
            return []
        value = found.group(1) or "a value on the next lines"
        return [f"{where}: runs-on must be {RUNNER_IMAGE}, not {value}"]
    return [
        f"{where}: {label.group(0)} moves to a new runner image without notice; "
        f"run on {RUNNER_IMAGE}"
        for label in LATEST_RUNNER.finditer(line)
    ]


def action_sha_problems(references):
    """Return a problem for each use of an action at another SHA than its first use.

    Args:
        references: ``(where, action, sha)`` for each action used by a full SHA, in file order.
    """
    first = {}
    problems = []
    for where, action, sha in references:
        first_where, first_sha = first.setdefault(action, (where, sha))
        if sha != first_sha:
            problems.append(f"{where}: {action}@{sha} differs from {first_where}, which uses "
                            f"{first_sha}; use one SHA per action")
    return problems


def check_workflow_pins():
    """Return problems for the pgvector image, uv, runner and action references in workflows.

    Every job runs on ``RUNNER_IMAGE``, and each action is used at one SHA in every workflow.
    """
    problems = []
    references = []
    for path in workflow_files():
        relative = relative_path(path)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            where = f"{relative}:{number}"
            problems.extend(pgvector_image_problems(where, line))
            problems.extend(uv_pin_problems(where, line))
            problems.extend(action_problems(where, line))
            problems.extend(runner_problems(where, line))
            found = ACTION_REFERENCE.match(line)
            if found and FULL_COMMIT_SHA.fullmatch(found.group(2)):
                references.append((where, found.group(1), found.group(2)))
    return problems + action_sha_problems(references)


def readme_line_problems(where, line):
    """Return a problem for each uv or MCP server version on a README line other than the pin.

    A ``| uv | ... |`` row of the root README's Versions table is held by
    ``check_versions_table``.
    """
    problems = [
        f"{where}: uv must be {UV_VERSION}"
        for found in README_UV_VERSION.finditer(line)
        if found.group(1) != UV_VERSION
    ]
    problems.extend(
        f"{where}: {SERVER_PIN_REASON}"
        for found in SERVER_STATED_PIN.finditer(line)
        if found.group(1) != POSTGRES_MCP_SERVER_VERSION
    )
    return problems


def check_readme_versions():
    """Return problems for the uv and MCP server versions that any README states."""
    problems = []
    for path in repository_files("README.md"):
        relative = relative_path(path)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            problems.extend(readme_line_problems(f"{relative}:{number}", line))
    return problems


def versions_table_pins():
    """Return each Versions table row's name, as the row starts, with what its cell must state.

    The Python row is held by ``check_readme_python_version``.
    """
    return (
        ("uv", UV_VERSION),
        ("Amazon Aurora PostgreSQL", AURORA_ENGINE_VERSION),
        ("pgvector", PGVECTOR_VERSION),
        ("Strands Agents", STRANDS_VERSION),
        ("PostgreSQL MCP server", POSTGRES_MCP_SERVER_VERSION),
        ("Amazon ElastiCache for Valkey", f"major engine version {VALKEY_MAJOR_VERSION}"),
        ("Claude Sonnet", f"`{CLAUDE_SONNET}`"),
        ("Claude Haiku", f"`{CLAUDE_HAIKU}`"),
        ("Amazon Titan Text Embeddings V2",
         f"`{EMBEDDING_MODEL}`, {EMBEDDING_DIMENSIONS:,} dimensions"),
    )


def versions_table_rows(text):
    """Return ``(line number, name, cell)`` for each body row of the Versions table in ``text``.

    The table is the first one under the ``## Versions`` heading, before the next heading.
    """
    lines = text.splitlines()
    if VERSIONS_HEADING not in lines:
        return []
    start = lines.index(VERSIONS_HEADING) + 1
    rows = []
    for number, line in enumerate(lines[start:], start=start + 1):
        if line.startswith("#"):
            break
        found = TABLE_ROW.match(line)
        if found and not TABLE_RULE.match(found.group(2)):
            rows.append((number, found.group(1), found.group(2)))
    return rows[1:]


def states(cell, pinned):
    """Return True when ``cell`` states ``pinned``; a version must also be the only one there."""
    if VERSION_NUMBER.fullmatch(pinned):
        return set(VERSION_NUMBER.findall(cell)) == {pinned}
    return re.search(re.escape(pinned) + r"(?![\w.])", cell) is not None


def check_versions_table():
    """Return a problem for each root README Versions table row that does not state its pin."""
    path = ROOT / "README.md"
    if not path.is_file():
        return []
    problems = []
    for number, name, cell in versions_table_rows(path.read_text(encoding="utf-8")):
        for prefix, pinned in versions_table_pins():
            if (name == prefix or name.startswith(f"{prefix} ")) and not states(cell, pinned):
                problems.append(
                    f"README.md:{number}: Versions table row {prefix} must state {pinned}")
    return problems


def notebook_units(relative, text):
    """Return ``(where, line)`` pairs from each notebook cell's source and any problems."""
    try:
        cells = json.loads(text)["cells"]
    except (ValueError, KeyError, TypeError) as error:
        return [], [f"{relative}: invalid notebook JSON ({error})"]
    units = []
    for index, cell in enumerate(cells):
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else source
        for number, line in enumerate(source.splitlines(), start=1):
            units.append((f"{relative}:cell {index}:line {number}", line))
    return units, []


def check_file(file):
    """Return every problem in one scanned file."""
    relative = file.relative_to(ROOT).as_posix()
    text = file.read_text(encoding="utf-8", errors="replace")
    if file.suffix == ".ipynb":
        units, problems = notebook_units(relative, text)
    else:
        lines = text.splitlines()
        units, problems = [(f"{relative}:{n}", line) for n, line in enumerate(lines, 1)], []
        problems.extend(check_strands(relative, lines))
        problems.extend(check_mcp_server(relative, text))
        if relative.endswith("uv.lock"):
            problems.extend(check_lock_pre_releases(relative, text))
    for where, line in units:
        problems.extend(check_line(where, relative, line))
    return problems


def check_removed_dirs():
    """Return a problem for each cut lab directory that still exists."""
    return [f"{name}: removed lab directory still present"
            for name in REMOVED_LAB_DIRS if (ROOT / name).exists()]


def collect_problems():
    """Run every check and return the problems."""
    problems = check_removed_dirs() + check_scan_roots() + check_server_files()
    for file in scanned_files():
        problems.extend(check_file(file))
    return (problems + check_workflow_pins() + check_readme_versions()
            + check_versions_table())


def main():
    """Run every check and report."""
    problems = (collect_problems() + check_ci_workflow() + check_python_version()
                + check_workflow_pip_installs() + check_workflow_permissions()
                + check_project_requirements())
    for problem in problems:
        print(problem)
    print(f"check_pins: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
