"""The self-hosted IBM Plex fonts must be exactly the files pinned in ``workshop_common.pins``."""

import hashlib
from pathlib import Path

from workshop_common.pins import FONT_FILES

FONTS_DIR = Path(__file__).resolve().parent.parent / "workshop_common" / "static" / "fonts"


def font_problems(fonts_dir: Path, pins: dict[str, tuple[str, str]]) -> list[str]:
    """Return one line per pinned file that is missing or differs, and per unpinned file."""
    problems = []
    for name, (package, sha256) in sorted(pins.items()):
        path = fonts_dir / name
        if not path.is_file():
            problems.append(f"{name}: missing (pinned from {package})")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            problems.append(f"{name}: sha256 differs from the pin for {package}")
    problems.extend(
        f"{path.name}: not pinned" for path in sorted(fonts_dir.iterdir()) if path.name not in pins
    )
    return problems


def test_every_font_file_matches_its_pin_and_nothing_else_is_there():
    assert font_problems(FONTS_DIR, FONT_FILES) == []


def test_the_pins_are_the_approved_packages_and_weights():
    assert set(FONT_FILES) == {
        "IBMPlexSans-Regular-Latin1.woff2",
        "IBMPlexSans-Medium-Latin1.woff2",
        "IBMPlexSans-SemiBold-Latin1.woff2",
        "IBMPlexMono-Regular-Latin1.woff2",
        "IBMPlexMono-Medium-Latin1.woff2",
        "OFL.txt",
    }
    packages = {name.split("-")[0]: package for name, (package, _) in FONT_FILES.items()}
    assert packages == {
        "IBMPlexSans": "@ibm/plex-sans@1.1.0",
        "IBMPlexMono": "@ibm/plex-mono@2.5.0",
        "OFL.txt": "@ibm/plex-sans@1.1.0",
    }


def test_a_changed_or_missing_font_file_is_reported(tmp_path):
    (tmp_path / "a.woff2").write_bytes(b"font")
    (tmp_path / "extra.woff2").write_bytes(b"other")
    pins = {
        "a.woff2": ("@ibm/plex-sans@1.1.0", hashlib.sha256(b"changed").hexdigest()),
        "b.woff2": ("@ibm/plex-mono@2.5.0", hashlib.sha256(b"font").hexdigest()),
    }

    assert font_problems(tmp_path, pins) == [
        "a.woff2: sha256 differs from the pin for @ibm/plex-sans@1.1.0",
        "b.woff2: missing (pinned from @ibm/plex-mono@2.5.0)",
        "extra.woff2: not pinned",
    ]
