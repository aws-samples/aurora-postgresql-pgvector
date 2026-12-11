"""Streamlit chat for the lab 3 agent.

Run from the repository root:

    uv run streamlit run 03-aurora-ml/app.py

The chat streams the answer and lists each tool call with its input and result. The embeddings
and the review summaries come from inside Aurora (Aurora machine learning), not from this app.
"""

import streamlit as st

from agent import build_agent
from workshop_common import streamlit_chat


def sidebar() -> None:
    """Explain where each tool does its work."""
    with st.sidebar:
        st.header("Tools")
        st.write("`recommend_movies`: Aurora embeds your text and returns the six nearest movies")
        st.write("`search_movies`: the same search for k movies, with distances")
        st.write("`summarize_reviews`: Claude summarizes the reviews, called from SQL")
        st.caption("Aurora calls Amazon Bedrock through the aws_ml extension.")


def current_agent():
    """Return the session's agent, built on first use."""
    if "agent" not in st.session_state:
        st.session_state["agent"] = build_agent()
    return st.session_state["agent"]


def show_tool_calls(calls: list[dict], first: int = 1, live: bool = False) -> None:
    """Show each tool call as an expander: tool, its main argument, outcome, then the details."""
    for call in calls:
        argument = call["input"].get("query", call["input"].get("movie_id", ""))
        with st.expander(f"{call['name']}: {argument} ({call['outcome']})"):
            st.json({"input": call["input"], "result": call["result"]})


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Stream the agent's answer into ``answer_box`` and collect the tool calls."""
    view = streamlit_chat.ToolCallView(show_tool_calls)
    return await streamlit_chat.stream_answer(agent, question, calls_box, answer_box, view)


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title="In-database AI on Aurora PostgreSQL", page_icon=None)
    st.title("In-database AI on Aurora PostgreSQL")
    sidebar()
    agent = current_agent()
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, show_tool_calls)
    question = st.chat_input("Ask about movies")
    if question:
        ask(agent, question, transcript)


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, stream the agent's answer and record both in the transcript."""
    streamlit_chat.ask(st, agent, question, transcript, stream_answer)


if __name__ == "__main__":
    main()
