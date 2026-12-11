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


def relative_luminance(colour: str) -> float:
    """Return the WCAG 2.2 relative luminance of a ``#RRGGBB`` colour."""
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(first: str, second: str) -> float:
    """Return the WCAG 2.2 contrast ratio of two ``#RRGGBB`` colours."""
    lighter, darker = sorted(map(relative_luminance, (first, second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_the_gray_badge_stands_out_from_the_light_page_as_much_as_the_blue_one():
    light = CONFIG["theme"]["light"]
    page = light["backgroundColor"]

    gray_badge = contrast(light["grayBackgroundColor"], page)

    assert gray_badge >= contrast(light["blueBackgroundColor"], page)
    assert contrast(light["grayTextColor"], light["grayBackgroundColor"]) >= 4.5


def test_the_workshop_box_settings_stay_in_its_environment():
    assert set(CONFIG["server"]) == {"enableStaticServing", "maxUploadSize"}
    assert CONFIG["client"] == {"toolbarMode": "viewer"}
    assert "browser" not in CONFIG


def test_a_rerun_waits_for_the_running_script_instead_of_starting_a_second_one():
    """With fast reruns, a sidebar widget used mid-turn would run the script twice at once.

    The old run keeps waiting on its tools while the new one changes the same conversation, so
    the old turn, ending, would undo the new one. Off, the rerun reaches the running script at
    its next write as a ``RerunException`` and the script runs again only after that.
    """
    assert CONFIG["runner"] == {"fastReruns": False}
