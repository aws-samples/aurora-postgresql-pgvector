#!/usr/bin/env python3
"""Fail when the sample labs drift from the workshop's pinned models and engine.

Run from the repository root:

    python3 -I scripts/check_pins.py

Prints one ``path:line: reason`` per problem and exits 1 if there are any.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

AURORA_ENGINE_VERSION = "18.6"
CLAUDE_SONNET = "global.anthropic.claude-sonnet-5-5"
CLAUDE_HAIKU = "global.anthropic.claude-haiku-5-5"
EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"
ALLOWED_MODEL_IDS = frozenset({CLAUDE_SONNET, CLAUDE_HAIKU, EMBEDDING_MODEL})

SCANNED_PATHS = (
    "01-semantic-search",
    "02-product-recommendations",
    "03-retrieval-augmented-generation",
    "04-aurora-ml-movie-recommendations",
    "07-aurora-ml-chatbot",
    "08-valkey-chatbot",
    "cloudformation",
    "README.md",
)
SCANNED_SUFFIXES = frozenset({".py", ".sql", ".md", ".yml", ".yaml", ".ipynb", ".txt", ".sh"})
SKIPPED_DIR_NAMES = frozenset({"data", "datasets", ".venv", "venv", "__pycache__"})
NON_CLAUDE_DIRS = ("03-retrieval-augmented-generation/question-answering-opensource",)

MODEL_ID = re.compile(
    r"(?:global\.|us\.|eu\.|apac\.)?"
    r"(?:anthropic\.claude|amazon\.(?:titan|nova)|cohere\.|meta\.llama|mistral\.)"
    r"[a-z0-9.:-]*[a-z0-9]"
)
SAMPLING = re.compile(r"""(?:\b|['"])(?:temperature|top_p|topP|top_k|topK)['"]?\s*[:=,]""")
RULES = (
    ("disabled thinking (Sonnet 5.5 returns 400)", re.compile(r"thinking[^\n]{0,80}disabled")),
    ("index-based Claude output parsing", re.compile(
        r"""\[['"]content['"]\]\s*\[0\]|->\s*'content'\s*->\s*0|\.content\[0\]""")),
    ("reference to a removed lab", re.compile(
        r"05-blaize-bazaar|06-incident-detection|blaize|incident detection", re.IGNORECASE)),
    ("retired Claude or Nova name", re.compile(
        r"Claude (?:2|3|Instant|Sonnet 4|Haiku 4|Opus 4|Sonnet 5(?!\.5)|Haiku 3)\b"
        r"|\bNova (?:Micro|Lite|Pro)\b")),
    ("Aurora version prose", re.compile(r"PostgreSQL (?!18\.6\b)\d{2}\.\d+\b")),
)


def scanned_files():
    """Yield every file under SCANNED_PATHS whose suffix is scanned."""
    for name in SCANNED_PATHS:
        path = ROOT / name
        candidates = [path] if path.is_file() else sorted(path.rglob("*"))
        for file in candidates:
            if not file.is_file() or file.suffix not in SCANNED_SUFFIXES:
                continue
            if SKIPPED_DIR_NAMES.intersection(file.relative_to(ROOT).parts):
                continue
            yield file


def is_non_claude(relative):
    """Return True for labs that call non-Bedrock models and may set sampling."""
    return any(relative.startswith(prefix) for prefix in NON_CLAUDE_DIRS)


def check_line(relative, number, line):
    """Return the problems on one line of one file."""
    problems = []
    for match in MODEL_ID.finditer(line):
        if line[match.end():match.end() + 1] == "*":
            continue
        if match.group(0) not in ALLOWED_MODEL_IDS:
            problems.append(f"{relative}:{number}: model ID {match.group(0)} is not allowed")
    if SAMPLING.search(line) and not is_non_claude(relative):
        problems.append(f"{relative}:{number}: sampling parameter on a Claude call")
    for reason, pattern in RULES:
        if pattern.search(line):
            problems.append(f"{relative}:{number}: {reason}")
    return problems


def check_removed_dirs():
    """Return a problem for each cut lab directory that still exists."""
    return [f"{name}: removed lab directory still present"
            for name in ("05-blaize-bazaar", "06-incident-detection") if (ROOT / name).exists()]


def main():
    """Run every check and report."""
    problems = check_removed_dirs()
    for file in scanned_files():
        relative = file.relative_to(ROOT).as_posix()
        text = file.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            problems.extend(check_line(relative, number, line))
    for problem in problems:
        print(problem)
    print(f"check_pins: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
