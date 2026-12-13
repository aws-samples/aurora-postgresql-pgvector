"""Tests for the shared look of the lab apps, with Streamlit replaced by a recording double."""

import re
from unittest.mock import MagicMock, call

import pytest
from conftest import LIBPQ_FAILURE, LIBPQ_FAILURE_SHOWN

from workshop_common import streamlit_ui


@pytest.mark.parametrize(
    ("ms", "shown"),
    [(0, "0 ms"), (38, "38 ms"), (999, "999 ms"), (1000, "1.0 s"), (1449, "1.4 s")],
)
def test_a_duration_reads_in_milliseconds_below_a_second_and_in_seconds_from_one(ms, shown):
    assert streamlit_ui.format_duration(ms) == shown


@pytest.mark.parametrize(
    ("outcome", "color"),
    [
        ("5 results", "orange"),
        ("summary", "orange"),
        ("1 row", "orange"),
        ("0 results", "yellow"),
        ("0 rows", "yellow"),
        ("0 tool calls, 0 sources", "yellow"),
        ("10 rows", "orange"),
        ("error: the rag.documents table is empty", "red"),
    ],
)
def test_the_outcome_badge_is_red_for_an_error_yellow_for_zero_results_else_orange(outcome, color):
    assert streamlit_ui.outcome_color(outcome) == color
    assert streamlit_ui.outcome_badge(outcome).startswith(f":{color}-badge[")


def test_a_step_label_reads_number_tool_argument_outcome_and_duration():
    found = {"name": "search_documents", "ms": 38}

    label = streamlit_ui.step_label(1, found, "Aurora copies of data", ["B1", "B2"])

    assert label == ":gray[1] `search_documents` :gray[Aurora copies of data] B1 B2 :gray[38 ms]"


def test_a_step_from_a_second_on_shows_seconds():
    label = streamlit_ui.step_label(3, {"name": "t", "ms": 1000}, "", [])

    assert label == ":gray[3] `t` :gray[1.0 s]"


def test_a_replayed_call_without_a_duration_shows_none():
    label = streamlit_ui.step_label(2, {"name": "run_query"}, "SELECT 1", ["B"])

    assert label == ":gray[2] `run_query` :gray[SELECT 1] B"


def test_markdown_in_an_argument_or_a_badge_shows_as_written():
    hostile = "a*b [x] `y` $5 :red[z] <b> ~s~ c_d | e & f!\nnext line"

    label = streamlit_ui.step_label(1, {"name": "t"}, hostile, [])
    shown = streamlit_ui.badge("red", hostile)

    escaped = r"a\*b \[x\] \`y\` \$5 \:red\[z\] \<b\> \~s\~ c\_d \| e \& f\! next line"
    assert label == f":gray[1] `t` :gray[{escaped}]"
    assert shown == f":red-badge[{escaped}]"


def test_a_long_argument_is_cut_to_the_label_length_on_one_line():
    argument = "SELECT   category,\n  sum(revenue) FROM analytics.orders " + "x" * 100

    label = streamlit_ui.step_label(1, {"name": "run_query"}, argument, [])

    shown = label.removeprefix(":gray[1] `run_query` :gray[").removesuffix("]")
    assert shown.startswith("SELECT category, sum(revenue) FROM analytics.orders x")
    assert shown.endswith("...")
    assert len(shown) == streamlit_ui.LABEL_CHARS + len("...")


def test_the_live_turns_first_step_opens_and_every_other_step_is_closed():
    st = MagicMock()
    shown = []
    calls = [{"name": "a"}, {"name": "b"}]

    streamlit_ui.show_steps(
        st, calls, lambda number, c: f"{number} {c['name']}", shown.append, live=True
    )
    streamlit_ui.show_steps(st, calls, lambda number, c: f"{number} {c['name']}", shown.append)
    streamlit_ui.show_steps(
        st, calls[1:], lambda number, c: f"{number} {c['name']}", shown.append, first=2, live=True
    )

    assert st.expander.call_args_list == [
        call("1 a", expanded=True),
        call("2 b", expanded=False),
        call("1 a", expanded=False),
        call("2 b", expanded=False),
        call("2 b", expanded=False),
    ]
    assert shown == [calls[0], calls[1], calls[0], calls[1], calls[1]]


def test_a_live_step_that_failed_opens_too_so_its_fix_shows_without_a_click():
    st = MagicMock()
    calls = [
        {"name": "cache", "outcome": "miss"},
        {"name": "search", "outcome": "error: no table"},
        {"name": "search", "outcome": "2 results"},
    ]

    streamlit_ui.show_steps(st, calls, lambda number, c: str(number), MagicMock(), live=True)
    streamlit_ui.show_steps(st, calls, lambda number, c: str(number), MagicMock())

    assert [c.kwargs["expanded"] for c in st.expander.call_args_list] == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]


def test_an_error_shows_with_its_fix_when_there_is_one():
    st = MagicMock()

    streamlit_ui.show_error(st, {"error": "PGHOST is not set", "fix": "Run `pg-env.sh`."})
    streamlit_ui.show_error(st, {"error": "boom"})

    assert st.error.call_args_list == [call("PGHOST is not set\n\nRun `pg-env.sh`."), call("boom")]


def test_an_error_hides_the_database_host_its_address_and_the_user():
    st = MagicMock()

    streamlit_ui.show_error(st, {"error": LIBPQ_FAILURE, "fix": "Check the cluster."})

    st.error.assert_called_once_with(f"{LIBPQ_FAILURE_SHOWN}\n\nCheck the cluster.")


def test_a_start_error_can_keep_its_arns_and_still_hide_the_login_details(monkeypatch):
    arn = "arn:aws:rds:us-west-2:123456789012:db:apg-instance-1"
    monkeypatch.setenv("DB_CLUSTER_ARN", arn)
    st = MagicMock()

    streamlit_ui.show_error(st, {"error": f"{LIBPQ_FAILURE} {arn}"}, keep_arns=True)
    streamlit_ui.show_error(st, {"error": f"{LIBPQ_FAILURE} {arn}"})

    assert st.error.call_args_list == [
        call(f"{LIBPQ_FAILURE_SHOWN} {arn}"),
        call(f"{LIBPQ_FAILURE_SHOWN} <DB_CLUSTER_ARN>"),
    ]


def test_the_raw_input_and_result_are_collapsed_json():
    st = MagicMock()

    streamlit_ui.show_raw(st, {"name": "t", "input": {"q": 1}, "result": {"n": 2}, "ms": 3})

    st.json.assert_called_once_with({"input": {"q": 1}, "result": {"n": 2}}, expanded=False)


def test_the_header_is_the_lab_number_the_title_and_a_caption():
    st = MagicMock()

    streamlit_ui.page_header(st, 2, "Agentic RAG on Aurora PostgreSQL", "What it does.")

    assert st.mock_calls == [
        call.markdown(":primary[Lab 2]"),
        call.title("Agentic RAG on Aurora PostgreSQL"),
        call.markdown(":gray[:small[What it does.]]"),
    ]


def test_a_tool_card_is_a_bordered_box_with_the_name_and_what_it_reaches():
    st = MagicMock()

    card = streamlit_ui.tool_card(st, "search_documents", "PDF chunks in Aurora PostgreSQL")

    st.container.assert_called_once_with(border=True)
    assert card is st.container.return_value
    assert st.markdown.call_args_list == [
        call("`search_documents`"),
        call(":gray[:small[PDF chunks in Aurora PostgreSQL]]"),
    ]


def test_a_caption_is_small_text_in_the_themes_gray_not_st_caption():
    st = MagicMock()

    streamlit_ui.caption(st, "Logs in as `mcp_reader`.")

    st.markdown.assert_called_once_with(":gray[:small[Logs in as `mcp_reader`.]]")
    st.caption.assert_not_called()


def test_the_sidebar_starts_with_the_workshop_name_and_uses_bold_headings():
    st = MagicMock()

    streamlit_ui.sidebar_brand(st)
    streamlit_ui.sidebar_section(st, "Retrievers")

    assert st.markdown.call_args_list == [
        call(":material/database: **pgvector workshop**"),
        call("**Retrievers**"),
    ]


def test_a_fraction_column_is_a_bar_from_0_to_1_with_three_decimals_unless_told():
    st = MagicMock()

    distance = streamlit_ui.fraction_column(st, "Distance", streamlit_ui.DISTANCE_HELP)
    similarity = streamlit_ui.fraction_column(st, "Similarity", "Higher is closer", "%.2f")

    assert st.column_config.ProgressColumn.call_args_list == [
        call(
            "Distance",
            help="Cosine distance from pgvector, lower is closer",
            min_value=0.0,
            max_value=1.0,
            format="%.3f",
        ),
        call("Similarity", help="Higher is closer", min_value=0.0, max_value=1.0, format="%.2f"),
    ]
    assert distance is similarity is st.column_config.ProgressColumn.return_value


def test_a_steps_view_draws_with_the_st_it_finds_at_each_call():
    first, second = MagicMock(), MagicMock()
    current = [first]
    details = MagicMock()
    show = streamlit_ui.tool_steps(lambda: current[0], lambda number, c: str(number), details)

    show([{"name": "a"}], live=True)
    current[0] = second
    show([{"name": "b"}], first=2)

    first.expander.assert_called_once_with("1", expanded=True)
    second.expander.assert_called_once_with("2", expanded=False)
    assert details.call_args_list == [call({"name": "a"}), call({"name": "b"})]


def test_an_outcome_step_label_shows_the_first_input_that_has_a_value():
    label = streamlit_ui.outcome_step_label("query", "movie_id")

    by_query = label(1, {"name": "t", "input": {"query": "heist"}, "outcome": "2 results"})
    by_id = label(2, {"name": "t", "input": {"query": "", "movie_id": 0}, "outcome": "summary"})
    neither = label(3, {"name": "t", "input": {}, "outcome": "error: x"})

    assert by_query == ":gray[1] `t` :gray[heist] :orange-badge[2 results]"
    assert by_id == ":gray[2] `t` :gray[0] :orange-badge[summary]"
    assert neither == ":gray[3] `t` :red-badge[error\\: x]"


PHRASES = {"search_documents": ("Searching documents", "query")}


def test_a_running_tool_reads_as_its_phrase_and_main_argument_with_markdown_escaped():
    use = {"name": "search_documents", "input": {"query": "Aurora *copies* of data"}}

    assert streamlit_ui.running_label([use], PHRASES) == (
        "Searching documents\\: Aurora \\*copies\\* of data"
    )


def test_a_running_tool_with_no_phrase_or_argument_reads_as_its_name():
    assert (
        streamlit_ui.running_label([{"name": "get_x", "input": {}}], PHRASES) == "Running get\\_x"
    )
    assert streamlit_ui.running_label([{"name": "search_documents", "input": {}}], PHRASES) == (
        "Searching documents"
    )


def test_a_long_argument_in_the_running_label_is_shortened():
    use = {"name": "search_documents", "input": {"query": "word " * 40}}

    label = streamlit_ui.running_label([use], PHRASES)

    assert label.endswith("...") and len(label) < 100


def test_several_running_tools_read_as_the_verb_and_their_distinct_names():
    specialists = [{"name": name, "input": {"question": "q"}} for name in ("ask_a", "ask_b")]
    three = [*specialists, {"name": "ask_c", "input": {}}]
    twice = [{"name": "run_query", "input": {"sql": s}} for s in ("SELECT 1", "SELECT 2")]

    assert streamlit_ui.running_label(specialists, {}, "Asking") == "Asking ask\\_a and ask\\_b"
    assert streamlit_ui.running_label(three, {}, "Asking") == "Asking ask\\_a, ask\\_b and ask\\_c"
    assert streamlit_ui.running_label(twice, {}) == "Running run\\_query"


def css_rules(css):
    """Return each innermost CSS rule as (selector, declarations), with no nested braces."""
    return [(selector.strip(), body) for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)]


def top_level(selector):
    """Return the selector with every parenthesised part removed."""
    while "(" in selector:
        selector = re.sub(r"\([^()]*\)", "", selector)
    return selector


def test_a_stream_that_ends_in_a_table_or_code_block_has_the_dot_on_a_line_below_it():
    below = [(s, body) for s, body in css_rules(streamlit_ui.BREATHING_CSS) if ":has(" in s]

    [(selector, moving), (_, reduced)] = below
    assert ":last-child:not(p, h1, h2, h3, h4, h5, h6, blockquote, ul, ol)" in selector
    assert "display: block" in moving and "animation: pgv-breathe" in moving
    assert "animation: none" in reduced
    assert all("," not in top_level(s) for s, _ in below), "keep :has() out of the inline rule"


def test_the_breathing_css_is_one_static_style_block_that_stops_for_reduced_motion():
    css = streamlit_ui.BREATHING_CSS
    reduced = css[css.index("@media (prefers-reduced-motion: reduce)") :]

    assert css.startswith("<style>") and css.endswith("</style>") and css.count("<") == 2
    assert "animation: pgv-breathe 1.6s ease-in-out infinite" in css
    assert f".st-key-{streamlit_ui.LIVE_KEY} " in css
    assert "animation: none" in reduced
    assert "currentColor" in css


def test_the_live_label_is_hidden_whenever_the_script_is_not_running():
    [(selector, body)] = [
        (s, b) for s, b in css_rules(streamlit_ui.BREATHING_CSS) if "data-test-script-state" in s
    ]

    assert selector == (
        "[data-testid='stApp']:not([data-test-script-state='running'])"
        f" .st-key-{streamlit_ui.LIVE_KEY}"
    ), "after Stop no write can remove the label, so only the run state can hide it"
    assert body.strip() == "display: none;"
