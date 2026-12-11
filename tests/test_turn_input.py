"""The chat input is off while a turn runs, in real Streamlit (AppTest) with scripted answers.

A question submitted during a turn would rerun the script and stop that turn, so the shared
``take_question`` keeps the question, draws a disabled input while it answers, then reruns.
Which of the two inputs shows is CSS keyed to the script's run state, which AppTest cannot see;
the browser run in the report covers it, and a test here holds the installed frontend to the
attribute and states that CSS reads.
"""

import re
from pathlib import Path

import streamlit
from streamlit.elements.lib.utils import user_key_from_element_id
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import Block

from workshop_common import streamlit_chat
from workshop_common.streamlit_ui import BREATHING_CSS, LIVE_KEY

TIMEOUT = 30
RUNNING_STATES = ("running", "rerunRequested", "stopRequested")
"""The run states of Streamlit 1.68's frontend while a script run is under way or ending."""
RUN_STATE_NAMES = {
    "NOT_RUNNING": "notRunning",
    "RUNNING": "running",
    "RERUN_REQUESTED": "rerunRequested",
    "STOP_REQUESTED": "stopRequested",
}
"""The frontend's ScriptRunState enum: member name and the value the app root reports."""
KEY_CLASS = re.compile(r"\?`st-key-`\+(\w+)\.trim\(\)\.replaceAll\(/\[\^a-zA-Z0-9_-\]/g,`-`\)")
"""How the frontend names a keyed element's class: ``st-key-`` and the key, other characters
turned into ``-``."""


def answering_page(stop_while_answering: bool):
    """A page whose answer records the question; it can stop the run during the first turn."""
    import streamlit as st

    from workshop_common import streamlit_chat

    def answer(question):
        st.session_state.setdefault("asked", []).append(question)
        if stop_while_answering and len(st.session_state["asked"]) == 1:
            st.stop()
        st.session_state.setdefault("answers", []).append(f"answer to {question}")

    for text in st.session_state.get("answers", []):
        st.markdown(text)
    streamlit_chat.take_question(st, "Ask a question", answer)


def chat_page(fail_with: str):
    """A page that answers through the shared ``ask``, with a scripted stream that can fail."""
    import streamlit as st
    from conftest import ChatAgent, add_message, said

    from workshop_common import streamlit_chat
    from workshop_common.pins import CLAUDE_SONNET

    async def stream(agent, question, calls_box, answer_box):
        await add_message(agent, said(question))
        if fail_with:
            raise RuntimeError(fail_with)
        answer_box.stream("It is")
        await add_message(agent, said("It is six.", "assistant"))
        return "It is six.", []

    agent = st.session_state.setdefault("agent", ChatAgent())
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, lambda calls, live: None)

    def answer(question):
        streamlit_chat.ask(st, agent, question, transcript, stream, model_id=CLAUDE_SONNET)

    streamlit_chat.take_question(st, "Ask a question", answer)


def streaming_page(stop_while_streaming: bool):
    """A page that asks once through the shared ``ask``; it can stop while the answer streams."""
    import streamlit as st
    from conftest import ChatAgent

    from workshop_common import streamlit_chat
    from workshop_common.pins import CLAUDE_SONNET

    async def stream(agent, question, calls_box, answer_box):
        answer_box.stream("It is")
        if stop_while_streaming:
            st.stop()
        answer_box.stream("It is six")
        return "It is six.", []

    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.ask(
        st, ChatAgent(), "How many copies?", transcript, stream, model_id=CLAUDE_SONNET
    )


def keyed_blocks(node, key: str) -> list[Block]:
    """Return the blocks under ``node`` that a container keyed ``key`` drew."""
    found = []
    proto_id = getattr(getattr(node, "proto", None), "id", "")
    if isinstance(node, Block) and proto_id and user_key_from_element_id(proto_id) == key:
        found.append(node)
    for child in getattr(node, "children", {}).values():
        found.extend(keyed_blocks(child, key))
    return found


def test_while_the_answer_streams_it_sits_in_the_live_container_with_the_dot():
    app = AppTest.from_function(
        streaming_page, kwargs={"stop_while_streaming": True}, default_timeout=TIMEOUT
    ).run()

    [live] = keyed_blocks(app.main, LIVE_KEY)
    assert [text.value for text in live.markdown] == ["It is"]
    assert not app.exception


def test_once_the_answer_ends_only_its_text_is_left():
    app = AppTest.from_function(
        streaming_page, kwargs={"stop_while_streaming": False}, default_timeout=TIMEOUT
    ).run()

    assert keyed_blocks(app.main, LIVE_KEY) == []
    assert [text.value for text in app.markdown] == ["How many copies?", "It is six."]
    assert not app.exception


def submitted(script, question: str, **kwargs) -> AppTest:
    app = AppTest.from_function(script, kwargs=kwargs, default_timeout=TIMEOUT).run()
    app.chat_input[0].set_value(question).run()
    return app


def test_while_the_question_is_answered_a_disabled_input_asks_to_wait():
    app = AppTest.from_function(
        answering_page, kwargs={"stop_while_answering": True}, default_timeout=TIMEOUT
    ).run()
    idle = app.chat_input[0].id

    app.chat_input[0].set_value("How many copies?").run()

    question_input, wait_input = app.chat_input
    assert (wait_input.key, wait_input.disabled) == (streamlit_chat.WAIT_KEY, True)
    assert wait_input.placeholder == streamlit_chat.WAIT
    assert app.session_state["asked"] == ["How many copies?"]
    assert question_input.id == idle, "a new element would leave the old input on screen, stale"
    assert question_input.disabled is False, "after Stop, this is the input that shows"


def test_after_a_stopped_turn_the_next_question_is_answered_and_the_input_is_back():
    app = submitted(answering_page, "How many copies?", stop_while_answering=True)

    app.chat_input[0].set_value("And now?").run()

    [chat_input] = app.chat_input
    assert (chat_input.key, chat_input.disabled) == (streamlit_chat.QUESTION_KEY, False)
    assert app.session_state["asked"] == ["How many copies?", "And now?"]
    assert [text.value for text in app.markdown] == ["answer to And now?"]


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


def test_the_css_shows_the_wait_input_only_while_the_script_runs_and_the_chat_input_otherwise():
    css = streamlit_chat.WAIT_INPUT_CSS
    hide_wait, hide_chat_input = css[len("<style>\n") : css.index(" {")].split(",\n")
    running = [f"[data-test-script-state='{state}']" for state in RUNNING_STATES]

    assert hide_wait.startswith("[data-testid='stApp']:not(")
    assert hide_wait.endswith(f") .st-key-{streamlit_chat.WAIT_KEY}")
    assert hide_chat_input.startswith("[data-testid='stApp']:is(")
    wait_then_chat = (
        f":has(.st-key-{streamlit_chat.WAIT_KEY}) .st-key-{streamlit_chat.QUESTION_KEY}"
    )
    assert hide_chat_input.endswith(wait_then_chat)
    assert all(state in rule for state in running for rule in (hide_wait, hide_chat_input))
    assert "display: none;" in css


def app_root_script() -> str:
    """The installed Streamlit frontend's script that draws the app root, ``stApp``."""
    scripts = Path(streamlit.__file__).parent / "static" / "static" / "js"
    texts = [path.read_text(encoding="utf-8") for path in scripts.glob("index.*.js")]
    [script] = [text for text in texts if '"data-testid":`stApp`' in text]
    return script


def test_the_installed_frontend_reports_the_run_states_the_css_reads():
    """Without them the live label never shows and the chat input stays on during a turn."""
    script = app_root_script()

    assert '"data-testid":`stApp`,"data-test-script-state":' in script
    for name, state in RUN_STATE_NAMES.items():
        assert f".{name}=`{state}`" in script, f"Streamlit no longer reports {state}"
    assert set(RUNNING_STATES) < set(RUN_STATE_NAMES.values())


def test_the_installed_frontend_gives_each_key_the_class_the_css_selects():
    """Both CSS blocks find the live label and the two inputs by their ``st-key-<key>`` class."""
    script = app_root_script()
    selected = {
        LIVE_KEY: BREATHING_CSS,
        streamlit_chat.WAIT_KEY: streamlit_chat.WAIT_INPUT_CSS,
        streamlit_chat.QUESTION_KEY: streamlit_chat.WAIT_INPUT_CSS,
    }

    assert KEY_CLASS.search(script), "Streamlit no longer names keyed elements st-key-<key>"
    for key, css in selected.items():
        assert re.fullmatch(r"[a-zA-Z0-9_-]+", key), f"{key} would not keep its own class name"
        assert re.search(rf"\.st-key-{re.escape(key)}(?![\w-])", css), f"no CSS selects {key}"
