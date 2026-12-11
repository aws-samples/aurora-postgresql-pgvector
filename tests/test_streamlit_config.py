"""The repository-root Streamlit config: both themes, the self-hosted fonts and static serving."""

import tomllib
from pathlib import Path

import pytest

from workshop_common.pins import FONT_FILES

ROOT = Path(__file__).resolve().parent.parent
CONFIG = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
STATIC = ROOT / "workshop_common" / "static"
LABS = (
    "02-agentic-rag",
    "03-aurora-ml",
    "04-mcp-data-agent",
    "05-valkey-cache-memory",
    "06-capstone-multi-agent",
)
SERVED_PREFIX = "app/static/"


def test_static_serving_is_on():
    assert CONFIG["server"]["enableStaticServing"] is True


def test_every_font_face_points_at_a_pinned_file_under_workshop_common_static():
    faces = CONFIG["theme"]["fontFaces"]

    assert len(faces) == 5
    for face in faces:
        assert face["url"].startswith(SERVED_PREFIX), face
        relative = face["url"].removeprefix(SERVED_PREFIX)
        assert (STATIC / relative).is_file(), face
        assert Path(relative).name in FONT_FILES, face


@pytest.mark.parametrize("lab", LABS)
def test_each_lab_serves_workshop_common_static_through_a_relative_link(lab):
    link = ROOT / lab / "static"

    assert link.is_symlink()
    assert link.readlink() == Path("../workshop_common/static")
    assert link.resolve() == STATIC.resolve()


def test_both_themes_are_defined_and_no_base_overrides_the_system_setting():
    theme = CONFIG["theme"]

    assert "base" not in theme
    for mode in ("light", "dark"):
        assert {"primaryColor", "backgroundColor", "textColor"} <= set(theme[mode])
        assert set(theme[mode]["sidebar"]) == {"backgroundColor", "secondaryBackgroundColor"}


def test_the_workshop_box_settings_stay_in_its_environment():
    assert set(CONFIG["server"]) == {"enableStaticServing", "maxUploadSize"}
    assert CONFIG["client"] == {"toolbarMode": "viewer"}
    assert "browser" not in CONFIG
