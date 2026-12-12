"""Streamlit chat for the lab 3 agent.

Run from the repository root:

    uv run streamlit run 03-aurora-ml/app.py

The chat streams the answer and shows each tool call as a numbered step: the tool, its input,
what came back and how long it took, with the movies in a table or the review summary. The
embeddings and the review summaries come from inside Aurora (Aurora machine learning), not from
this app.
"""

import streamlit as st

from agent import build_agent
from workshop_common import streamlit_chat, streamlit_ui
from workshop_common.streamlit_ui import DISTANCE_HELP
from workshop_common.pins import CLAUDE_SONNET, EMBEDDING_MODEL

TITLE = "In-database AI on Aurora PostgreSQL"
CAPTION = (
    "Aurora embeds your text and asks Claude for review summaries, all from SQL. "
    "The agent only runs the queries."
)
MODEL_LINE = (
    f"Model: {CLAUDE_SONNET}, for the agent and the review summaries. "
    f"Embeddings: {EMBEDDING_MODEL}."
)
TOOLS = (
    ("recommend_movies", "Aurora embeds your text and returns the six nearest movies"),
    ("search_movies", "The same search for k movies, with distances"),
    ("summarize_reviews", "Claude summarizes the reviews, called from SQL"),
)


def sidebar() -> None:
    """Explain where each tool does its work."""
    with st.sidebar:
        streamlit_ui.sidebar_brand(st)
        streamlit_ui.sidebar_section(st, "Tools")
        for name, reaches in TOOLS:
            streamlit_ui.tool_card(st, name, reaches)
        streamlit_ui.caption(st, "Aurora calls Amazon Bedrock through the aws_ml extension.")
        streamlit_ui.caption(st, MODEL_LINE)


def current_agent():
    """Return the session's agent, built on first use; show the fix and return None if no Region."""
    if "agent" not in st.session_state:
        if streamlit_chat.region_or_error(st) is None:
            return None
        st.session_state["agent"] = build_agent()
    return st.session_state["agent"]


step_label = streamlit_ui.outcome_step_label("query", "movie_id")


def movie_row(movie: dict, with_distance: bool) -> dict:
    """Return one movie's table row: id, title, the distance when asked for, and the overview."""
    row = {"ID": movie["id"], "Title": movie["title"]}
    if with_distance:
        row["Distance"] = movie["distance"]
    row["Overview"] = movie.get("overview")
    return row


def show_movies(movies: list[dict]) -> None:
    """Show movies as a table, with the distance as a bar when the search returned one."""
    with_distance = all("distance" in movie for movie in movies)
    config = {}
    if with_distance:
        config["Distance"] = streamlit_ui.fraction_column(st, "Distance", DISTANCE_HELP)
    rows = [movie_row(movie, with_distance) for movie in movies]
    st.dataframe(rows, hide_index=True, column_config=config)


def show_details(call: dict) -> None:
    """Show the movies, the review summary or the error and fix, then the raw call."""
    result = call["result"]
    if "error" in result:
        streamlit_ui.show_error(st, result)
    elif "summary" in result:
        st.markdown(f"**{streamlit_ui.escape(str(result.get('title', '')))}**")
        st.markdown(result["summary"])
    elif result.get("results"):
        show_movies(result["results"])
    streamlit_ui.show_raw(st, call)


show_tool_calls = streamlit_ui.tool_steps(lambda: st, step_label, show_details)
RUNNING = {
    "recommend_movies": ("Recommending movies", "query"),
    "search_movies": ("Searching movies", "query"),
    "summarize_reviews": ("Summarizing movie reviews", "movie_id"),
}


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Stream the agent's answer into ``answer_box`` and collect the tool calls."""
    view = streamlit_chat.ToolCallView(show_tool_calls, phrases=RUNNING)
    return await streamlit_chat.stream_answer(agent, question, calls_box, answer_box, view)


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title=TITLE, layout="centered")
    streamlit_ui.page_header(st, 3, TITLE, CAPTION)
    sidebar()
    agent = current_agent()
    if agent is None:
        return
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, show_tool_calls)
    streamlit_chat.take_question(
        st, "Ask about movies", lambda question: ask(agent, question, transcript)
    )


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, stream the agent's answer and record both in the transcript."""
    streamlit_chat.ask(st, agent, question, transcript, stream_answer, model_id=CLAUDE_SONNET)


if __name__ == "__main__":
    main()
