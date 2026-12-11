"""The chat input is off while a turn runs, in real Streamlit (AppTest) with scripted answers.

A question submitted during a turn would rerun the script and stop that turn, so the shared
``take_question`` keeps the question, draws the input disabled while it answers, then reruns.
"""

from streamlit.testing.v1 import AppTest

from workshop_common import streamlit_chat

TIMEOUT = 30


def answering_page(stop_while_answering: bool):
    """A page whose answer records the question; it can stop the run in the middle of a turn."""
    import streamlit as st

    from workshop_common import streamlit_chat

    def answer(question):
        st.session_state.setdefault("asked", []).append(question)
        if stop_while_answering:
            st.stop()
        st.session_state.setdefault("answers", []).append(f"answer to {question}")

    for text in st.session_state.get("answers", []):
        st.markdown(text)
    streamlit_chat.take_question(st, "Ask a question", answer)


def chat_page(fail_with: str):
    """A page that answers through the shared ``ask``, with a scripted stream that can fail."""
    import streamlit as st

    from workshop_common import streamlit_chat

    class Agent:
        def __init__(self):
            self.messages = []

    async def stream(agent, question, calls_box, answer_box):
        agent.messages.append({"role": "user", "content": [{"text": question}]})
        if fail_with:
            raise RuntimeError(fail_with)
        answer_box.stream("It is")
        agent.messages.append({"role": "assistant", "content": [{"text": "It is six."}]})
        return "It is six.", []

    agent = st.session_state.setdefault("agent", Agent())
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, lambda calls, live: None)

    def answer(question):
        streamlit_chat.ask(st, agent, question, transcript, stream)

    streamlit_chat.take_question(st, "Ask a question", answer)


def submitted(script, question: str, **kwargs) -> AppTest:
    app = AppTest.from_function(script, kwargs=kwargs, default_timeout=TIMEOUT).run()
    app.chat_input[0].set_value(question).run()
    return app


def test_the_input_is_disabled_and_asks_to_wait_while_the_question_is_answered():
    app = AppTest.from_function(
        answering_page, kwargs={"stop_while_answering": True}, default_timeout=TIMEOUT
    ).run()
    idle = app.chat_input[0].id

    app.chat_input[0].set_value("How many copies?").run()

    [chat_input] = app.chat_input
    assert chat_input.disabled is True
    assert chat_input.placeholder == streamlit_chat.WAIT
    assert app.session_state["asked"] == ["How many copies?"]
    assert chat_input.id == idle, "a new element would leave the old, enabled input on screen"


def test_after_the_turn_the_input_is_back_and_the_question_was_answered_once():
    app = submitted(answering_page, "How many copies?", stop_while_answering=False)

    [chat_input] = app.chat_input
    assert chat_input.disabled is False
    assert chat_input.placeholder == "Ask a question"
    assert app.session_state["asked"] == ["How many copies?"]
    assert [text.value for text in app.markdown] == ["answer to How many copies?"]


def test_the_turn_and_the_history_are_kept_after_the_input_comes_back():
    app = submitted(chat_page, "How many copies?", fail_with="")

    assert [turn["content"] for turn in app.session_state["transcript"]] == [
        "How many copies?",
        "It is six.",
    ]
    assert len(app.session_state["agent"].messages) == 2
    assert [text.value for text in app.markdown] == ["How many copies?", "It is six."]
    assert app.chat_input[0].disabled is False
    assert not app.exception


def test_a_failed_turn_stays_on_the_page_until_the_next_question():
    app = submitted(chat_page, "How many copies?", fail_with="Bedrock throttled the request")

    assert [error.value for error in app.error] == [
        "The answer failed: Bedrock throttled the request. Ask the question again in a moment."
    ]
    assert [text.value for text in app.markdown] == ["How many copies?"]
    assert app.chat_input[0].disabled is False
    assert app.session_state["transcript"] == []
    assert app.session_state["agent"].messages == []

    app.run()
    assert len(app.error) == 1, "a rerun with no new question keeps the failed turn in view"

    app.chat_input[0].set_value("And now?").run()
    assert [text.value for text in app.markdown] == ["And now?"], "the new turn replaces it"
    assert len(app.error) == 1
