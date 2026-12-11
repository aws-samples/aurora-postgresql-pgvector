"""Pinned models, versions and dimensions shared by the labs and the pin checker.

Stdlib only, so ``scripts/check_pins.py`` can import it under ``python3 -I``.
"""

CLAUDE_SONNET = "global.anthropic.claude-sonnet-5-5"
CLAUDE_HAIKU = "global.anthropic.claude-haiku-5-5"
EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"
EMBEDDING_DIMENSIONS = 1024
ALLOWED_MODEL_IDS = frozenset({CLAUDE_SONNET, CLAUDE_HAIKU, EMBEDDING_MODEL})

PYTHON_VERSION = "3.14.11"
UV_VERSION = "0.11.21"
STRANDS_VERSION = "1.48.0"
AURORA_ENGINE_VERSION = "18.6"
PGVECTOR_VERSION = "0.8.2"
POSTGRES_MCP_SERVER_VERSION = "1.2.6"

VALKEY_MAJOR_VERSION = "9"
VALKEY_BUNDLE_IMAGE = "valkey/valkey-bundle:9.1.6"
