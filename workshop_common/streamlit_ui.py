"""The look the lab apps share: the page header, the sidebar parts and each tool call as a step.

Like ``streamlit_chat``, the functions take the ``streamlit`` module (``st``) as an argument, so
the app tests can pass a recording double. Nothing here sets a colour: badges and coloured text
name a theme colour (``blue``, ``orange``, ``gray``, ``primary``), and the light or dark theme
in ``.streamlit/config.toml`` that is active in the browser gives its shade.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from workshop_common.redaction import redacted_error, without_login_details

LABEL_CHARS = 70
USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/smart_toy:"
BRAND = ":material/database: **pgvector workshop**"
MARKDOWN_MARKS = re.compile(r"([\\`*_\[\]<>!|~$:&])")
DISTANCE_HELP = "Cosine distance from pgvector, lower is closer"
LIVE_KEY = "pgv-live"
_MARKDOWN = f".st-key-{LIVE_KEY} [data-testid='stMarkdownContainer']"
_DOT_AFTER = (
    f"{_MARKDOWN} > :is(p, h1, h2, h3, h4, h5, h6, blockquote):last-child::after,\n"
    f"{_MARKDOWN} > :is(ul, ol):last-child > li:last-child::after"
)
_DOT_BELOW = (
    f"{_MARKDOWN}:has(> :last-child:not(p, h1, h2, h3, h4, h5, h6, blockquote, ul, ol))::after"
)
_NOT_RUNNING = "[data-testid='stApp']:not([data-test-script-state='running'])"
_DOT = """content: "";
  width: 0.55em;
  height: 0.55em;
  border-radius: 50%;
  background-color: currentColor;
  animation: pgv-breathe 1.6s ease-in-out infinite;"""
BREATHING_CSS = f"""<style>
@keyframes pgv-breathe {{
  0%, 100% {{ opacity: 1; transform: scale(1); }}
  50% {{ opacity: 0.55; transform: scale(0.7); }}
}}
{_DOT_AFTER} {{
  {_DOT}
  display: inline-block;
  margin-left: 0.4em;
  vertical-align: 0.05em;
}}
{_DOT_BELOW} {{
  {_DOT}
  display: block;
  margin-top: 0.4em;
}}
@media (prefers-reduced-motion: reduce) {{
  {_DOT_AFTER} {{
    animation: none;
  }}
  {_DOT_BELOW} {{
    animation: none;
  }}
}}
{_NOT_RUNNING} .st-key-{LIVE_KEY} {{
  display: none;
}}
</style>"""

StepLabel = Callable[[int, dict], str]
StepDetails = Callable[[dict], None]


def escape(text: str) -> str:
    """Return ``text`` with the marks Markdown would act on escaped, so it shows as written.

    Queries, SQL and error texts carry ``*``, ``_``, ``$``, backticks and brackets, and a ``]``
    would end the badge or coloured text around it.
    """
    return MARKDOWN_MARKS.sub(r"\\\1", text)


def shorten(text: str, limit: int = LABEL_CHARS) -> str:
    """Return ``text`` on one line, cut to ``limit`` characters and ``...`` when it is longer."""
    line = " ".join(str(text).split())
    return line if len(line) <= limit else line[:limit].rstrip() + "..."


def format_duration(ms: int) -> str:
    """Return ``38 ms`` below one second and ``1.4 s`` from 1000 ms up."""
    return f"{ms} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def badge(color: str, text: str) -> str:
    """Return a badge in a theme colour holding ``text``, shortened to one line."""
    return f":{color}-badge[{escape(shorten(text))}]"


def outcome_color(outcome: str) -> str:
    """Return ``red`` for an error, ``orange`` for zero results (``0 rows``) and else ``blue``."""
    if outcome.startswith("error"):
        return "red"
    if outcome.startswith("0 "):
        return "orange"
    return "blue"


def outcome_badge(outcome: str) -> str:
    """Return the outcome as a badge in its colour."""
    return badge(outcome_color(outcome), outcome)


def step_label(number: int, call: dict, argument: str, badges: Sequence[str]) -> str:
    """Return one step's expander label in Markdown.

    Args:
        number: The step's place in the turn, from 1.
        call: The tool call; its ``name`` is shown as inline code and its ``ms``, when the call
            has one, as the duration. Calls replayed from older transcripts have no ``ms``.
        argument: The call's main argument, shown shortened to ``LABEL_CHARS`` in gray.
        badges: Badges from ``badge`` or ``outcome_badge``, shown after the argument.
    """
    parts = [f":gray[{number}]", f"`{call['name']}`"]
    if argument:
        parts.append(f":gray[{escape(shorten(argument))}]")
    parts.extend(badges)
    if "ms" in call:
        parts.append(f":gray[{format_duration(call['ms'])}]")
    return " ".join(parts)


def main_argument(arguments: dict, keys: Sequence[str]) -> str:
    """Return the first of ``keys`` that ``arguments`` holds with a value, as text, else ``""``."""
    return next((str(arguments[key]) for key in keys if arguments.get(key) not in (None, "")), "")


def outcome_step_label(*keys: str) -> StepLabel:
    """Return a step label that shows the call's main argument and its outcome as a badge.

    The main argument is the first input among ``keys`` that has a value.
    """

    def label(number: int, call: dict) -> str:
        argument = main_argument(call["input"], keys)
        return step_label(number, call, argument, [outcome_badge(call["outcome"])])

    return label


def running_label(
    uses: Sequence[dict], phrases: Mapping[str, tuple[str, str]], several: str = "Running"
) -> str:
    """Return the live label for the tool calls running now, as Markdown with its text escaped.

    One call reads as its phrase and main argument, ``Searching documents: Aurora copies``.
    Several read as ``several`` and their distinct tool names, ``Asking ask_catalog and
    ask_knowledge``.

    Args:
        uses: The running calls' ``toolUse`` dicts, with ``name`` and ``input``, in start order.
        phrases: For each tool name, what the call is doing and the input that is its main
            argument. A tool with no phrase reads as ``Running <name>``.
        several: The verb for several calls at once.
    """
    if len(uses) == 1:
        use = uses[0]
        phrase, key = phrases.get(use["name"], (f"Running {use['name']}", ""))
        argument = main_argument(use.get("input", {}), [key]) if key else ""
        return escape(f"{phrase}: {shorten(argument)}" if argument else phrase)
    names = list(dict.fromkeys(use["name"] for use in uses))
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    return escape(f"{several} {listed}")


def show_steps(
    st,
    calls: list[dict],
    label: StepLabel,
    details: StepDetails,
    *,
    first: int = 1,
    live: bool = False,
) -> None:
    """Show each call as a numbered step: an expander labelled ``label(number, call)``.

    Args:
        st: The Streamlit module.
        calls: The calls to show, in order.
        label: Returns the expander label for a step number and a call.
        details: Draws a call's details inside its expander.
        first: The number of the first call in ``calls``.
        live: True while the turn is being answered, and when the latest answer is replayed.
            Its first step and any step that failed then open expanded, so an error's fix shows
            at once; the steps of earlier turns stay collapsed.
    """
    for number, call in enumerate(calls, start=first):
        failed = outcome_color(call.get("outcome", "")) == "red"
        with st.expander(label(number, call), expanded=live and (number == 1 or failed)):
            details(call)


def tool_steps(
    streamlit: Callable[[], Any], label: StepLabel, details: StepDetails
) -> Callable[..., None]:
    """Return a lab's ``show_tool_calls(calls, first=1, live=False)``, drawn by ``show_steps``.

    Args:
        streamlit: Returns the lab's ``st``. It is looked up at each call, so a test that
            replaces the lab's ``st`` with a recording double sees what is drawn.
        label: Returns the expander label for a step number and a call.
        details: Draws a call's details inside its expander.
    """

    def show(calls: list[dict], first: int = 1, live: bool = False) -> None:
        show_steps(streamlit(), calls, label, details, first=first, live=live)

    return show


def show_error(st, result: dict, *, keep_arns: bool = False) -> None:
    """Show a tool's ``error``, with no database host, address or user, and its ``fix``, if any.

    A step's error also has its ARNs replaced (``redaction.redacted_error``). With
    ``keep_arns``, for a start error or a missing prerequisite that the participant may have to
    fix, such as a wrong ``DB_CLUSTER_ARN``, the ARNs stay
    (``redaction.without_login_details``).
    """
    hide = without_login_details if keep_arns else redacted_error
    error = hide(result["error"])
    fix = result.get("fix")
    st.error(f"{error}\n\n{fix}" if fix else error)


def show_raw(st, call: dict) -> None:
    """Show the call's raw input and result as collapsed JSON."""
    st.json({"input": call["input"], "result": call["result"]}, expanded=False)


def fraction_column(st, label: str, help_text: str, number_format: str = "%.3f"):
    """Return a table column that draws a value from 0 to 1 as a bar, with the number beside it."""
    return st.column_config.ProgressColumn(
        label, help=help_text, min_value=0.0, max_value=1.0, format=number_format
    )


def caption(st, text: str) -> None:
    """Show a line of secondary text: small, in the theme's gray text colour.

    ``st.caption`` fades the text colour to 60 percent, which reads at about 4.1:1 on the light
    theme's backgrounds, under WCAG's 4.5:1. The gray text colour of either theme stays above it,
    and inline code in the line keeps its own colour.
    """
    st.markdown(f":gray[:small[{text}]]")


def page_header(st, lab: int, title: str, summary: str) -> None:
    """Show the lab number in the primary colour, the app's title and one line on what it does."""
    st.markdown(f":primary[Lab {lab}]")
    st.title(title)
    caption(st, summary)


def sidebar_brand(st) -> None:
    """Show the workshop's name at the top of the sidebar."""
    st.markdown(BRAND)


def sidebar_section(st, heading: str) -> None:
    """Show a small bold section heading in the sidebar."""
    st.markdown(f"**{heading}**")


def tool_card(st, name: str, reaches: str):
    """Show a tool in a bordered box: its name as inline code and a line on what it reaches.

    Returns:
        The box, so a caller can add a widget to it with ``with``.
    """
    card = st.container(border=True)
    with card:
        st.markdown(f"`{name}`")
        caption(st, reaches)
    return card
