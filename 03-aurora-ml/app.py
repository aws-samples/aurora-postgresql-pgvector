"""Streamlit chat for the lab 3 agent.

Run from the repository root:

    uv run streamlit run 03-aurora-ml/app.py

The chat streams the answer and lists each tool call with its input and result. The embeddings
and the review summaries come from inside Aurora (Aurora machine learning), not from this app.
"""

import asyncio

import streamlit as st

from agent import build_agent, describe_result, parse_result, tool_results, tool_uses

CURSOR = "▌"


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


def show_tool_calls(calls: list[dict]) -> None:
    """Show each tool call as an expander: tool, its main argument, outcome, then the details."""
    for call in calls:
        argument = call["input"].get("query", call["input"].get("movie_id", ""))
        with st.expander(f"{call['name']}: {argument} ({call['outcome']})"):
            st.json({"input": call["input"], "result": call["result"]})


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Stream the agent's answer into ``answer_box`` and collect the tool calls."""
    pending: dict[str, dict] = {}
    calls: list[dict] = []
    text = ""
    async for event in agent.stream_async(question):
        if "data" in event:
            text += event["data"]
            answer_box.markdown(text + CURSOR)
        message = event.get("message", {})
        for use in tool_uses(message):
            pending[use["toolUseId"]] = use
        for found in tool_results(message):
            use = pending[found["toolUseId"]]
            result = parse_result(found)
            calls.append(
                {
                    "name": use["name"],
                    "input": use["input"],
                    "result": result,
                    "outcome": describe_result(result),
                }
            )
            with calls_box:
                show_tool_calls(calls[-1:])
    answer_box.markdown(text)
    return text, calls


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title="In-database AI on Aurora PostgreSQL", page_icon=None)
    st.title("In-database AI on Aurora PostgreSQL")
    sidebar()
    agent = current_agent()
    transcript = st.session_state.setdefault("transcript", [])
    for turn in transcript:
        with st.chat_message(turn["role"]):
            show_tool_calls(turn.get("calls", []))
            st.markdown(turn["content"])
    question = st.chat_input("Ask about movies")
    if question:
        ask(agent, question, transcript)


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, stream the agent's answer and record both in the transcript.

    When the answer fails (for example throttling after the retries), show the error, drop the
    unanswered turn from the transcript and restore the agent's history, so the next question
    starts from a consistent conversation.
    """
    history_length = len(agent.messages)
    transcript.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        calls_box, answer_box = st.container(), st.empty()
        try:
            text, calls = asyncio.run(stream_answer(agent, question, calls_box, answer_box))
        except Exception as error:  # any model or tool failure must leave the session usable
            del agent.messages[history_length:]
            transcript.pop()
            answer_box.empty()
            st.error(f"The answer failed: {error}. Ask the question again in a moment.")
            return
    transcript.append({"role": "assistant", "content": text, "calls": calls})


if __name__ == "__main__":
    main()
