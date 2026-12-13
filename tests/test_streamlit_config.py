"""The repository-root Streamlit config: the dark theme, the self-hosted fonts, static serving."""

import ast
import re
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


def test_the_theme_is_dark_only_on_a_pure_black_page():
    theme = CONFIG["theme"]

    assert theme["base"] == "dark"
    assert "light" not in theme
    assert "dark" not in theme
    assert theme["backgroundColor"] == "#000000"
    assert set(theme["sidebar"]) == {"backgroundColor", "secondaryBackgroundColor"}


def relative_luminance(colour: str) -> float:
    """Return the WCAG 2.2 relative luminance of a ``#RRGGBB`` colour."""
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(first: str, second: str) -> float:
    """Return the WCAG 2.2 contrast ratio of two ``#RRGGBB`` colours."""
    lighter, darker = sorted(map(relative_luminance, (first, second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


THEME = CONFIG["theme"]
SIDEBAR = THEME["sidebar"]
PAGES = (THEME["backgroundColor"], SIDEBAR["backgroundColor"])
PANELS = (THEME["secondaryBackgroundColor"], SIDEBAR["secondaryBackgroundColor"])
BADGE_COLORS = sorted(
    key.removesuffix("BackgroundColor")
    for key in THEME
    if key.endswith("BackgroundColor")
    and key not in ("backgroundColor", "secondaryBackgroundColor")
)
BADGE_LITERAL = re.compile(r":(\w+)-badge\[")
BADGE_CALL = re.compile(r"\bbadge\(\s*\"(\w+)\"")


def test_text_is_readable_on_the_page_and_on_the_panels():
    for ground in (*PAGES, *PANELS):
        assert contrast(THEME["textColor"], ground) >= 4.5, ground


@pytest.mark.parametrize("key", ["primaryColor", "linkColor"])
def test_the_accent_and_link_text_are_readable_on_the_page(key):
    for page in PAGES:
        assert contrast(THEME[key], page) >= 4.5, (key, page)


@pytest.mark.parametrize("color", BADGE_COLORS)
def test_each_badge_color_s_text_is_readable_on_its_own_background(color):
    text, background = THEME[f"{color}TextColor"], THEME[f"{color}BackgroundColor"]

    assert contrast(text, background) >= 4.5, (color, text, background)


def test_the_border_stands_out_from_the_page_and_the_panels():
    for ground in (*PAGES, *PANELS):
        assert contrast(THEME["borderColor"], ground) >= 3, ground


def returned_colors(path: Path, function: str) -> set[str]:
    """Return the string literals that ``function`` in the source file ``path`` returns."""
    tree = ast.parse(path.read_text())
    found = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == function
    )
    returns = [node.value for node in ast.walk(found) if isinstance(node, ast.Return)]
    return {value for node in returns for value in returned_literals(node)}


def returned_literals(node: ast.expr) -> set[str]:
    """Return the string literals ``node`` can evaluate to: itself, or both sides of a ternary."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.IfExp):
        return returned_literals(node.body) | returned_literals(node.orelse)
    return set()


def source_colors(path: Path) -> set[str]:
    """Return the values of the ``SOURCE_COLORS`` dict in the source file ``path``."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SOURCE_COLORS" for target in node.targets
        ):
            return {value.value for value in node.value.values}
    raise AssertionError(f"no SOURCE_COLORS in {path}")


def colors_the_code_uses() -> set[str]:
    """Return every badge colour: the colour functions, the lab 4 map and the badge literals."""
    colors = returned_colors(ROOT / "workshop_common" / "streamlit_ui.py", "outcome_color")
    colors |= returned_colors(ROOT / "05-valkey-cache-memory" / "app.py", "cache_color")
    colors |= source_colors(ROOT / "04-mcp-data-agent" / "app.py")
    for lab in LABS:
        source = (ROOT / lab / "app.py").read_text()
        colors |= set(BADGE_LITERAL.findall(source)) | set(BADGE_CALL.findall(source))
    return colors


def test_the_colors_the_code_uses_are_the_colors_the_config_defines():
    assert colors_the_code_uses() == set(BADGE_COLORS)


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
