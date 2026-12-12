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

# The IBM Plex fonts the lab apps serve from workshop_common/static/fonts, as npm package@version
# and the sha256 of each file copied from that package's tarball (Latin-1 subsets, upright).
PLEX_SANS_PACKAGE = "@ibm/plex-sans@1.1.0"
PLEX_MONO_PACKAGE = "@ibm/plex-mono@2.5.0"
FONT_FILES = {
    "IBMPlexSans-Regular-Latin1.woff2": (
        PLEX_SANS_PACKAGE,
        "b5ad7bd39f996144915f0ad9849a90183b27d8c28ad97ed98af5b1bebc51f6b1",
    ),
    "IBMPlexSans-Medium-Latin1.woff2": (
        PLEX_SANS_PACKAGE,
        "b5610af04d0d4b5a14a621d96d974b993e945a065db1a8861918f69ef9321934",
    ),
    "IBMPlexSans-SemiBold-Latin1.woff2": (
        PLEX_SANS_PACKAGE,
        "fff0ab3a88b0b4aa0b693e4f0201359a15183b08e3fa5696d1918d8f0ade8ad5",
    ),
    "IBMPlexMono-Regular-Latin1.woff2": (
        PLEX_MONO_PACKAGE,
        "e8993d946649b9d01abb1ed06d574b19d8ea3e66b5c3948602db335c44c18e56",
    ),
    "IBMPlexMono-Medium-Latin1.woff2": (
        PLEX_MONO_PACKAGE,
        "41201b658a328b9d00368215c2f1102770f80b15952ab82631e4006255e6365d",
    ),
    "OFL.txt": (
        PLEX_SANS_PACKAGE,
        "7e6b2818edbd8f6a01ae80641cc8f16a51080d08fb4e532be3a0b6f74adb07da",
    ),
}
