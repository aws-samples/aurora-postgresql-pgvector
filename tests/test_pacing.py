"""The answer pacer: a burst of text is revealed at a steady pace, in whole words."""

import asyncio
import math

import pytest
from conftest import PacingClock

from workshop_common.pacing import (
    CATCH_UP_SECONDS,
    FRAME_SECONDS,
    MIN_CHARS_PER_SECOND,
    WORD_LOOKAHEAD,
    Pacer,
)

WORDS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india")
BURST = " ".join(WORDS[i % len(WORDS)] for i in range(400))[:1875]
ONE_FRAME = FRAME_SECONDS + 1e-9


class Screen:
    """Records what the pacer draws, and when."""

    def __init__(self, clock: PacingClock) -> None:
        self.clock = clock
        self.frames: list[tuple[float, str]] = []
        self.stops: list[BaseException] = []
        self.pacer = Pacer(self.draw, self.stops.append, clock=clock)

    def draw(self, text: str) -> None:
        self.frames.append((self.clock.now, text))

    def texts(self) -> list[str]:
        return [text for _, text in self.frames]

    def run(self, seconds: float, arrivals: dict[int, str] | None = None) -> None:
        """Step frame by frame for ``seconds``; ``arrivals`` maps a frame number to new text."""
        for number in range(math.ceil(seconds / FRAME_SECONDS)):
            if arrivals and number in arrivals:
                self.pacer.arrive(arrivals[number])
            self.clock.now += FRAME_SECONDS
            self.pacer.frame()


@pytest.fixture
def screen(pacing_clock) -> Screen:
    return Screen(pacing_clock)


def test_the_constants_are_the_ones_the_owner_chose():
    assert (FRAME_SECONDS, MIN_CHARS_PER_SECOND, CATCH_UP_SECONDS, WORD_LOOKAHEAD) == (
        0.03,
        400,
        1.5,
        12,
    )


def test_a_burst_is_fully_shown_within_the_catch_up_time_plus_one_frame(screen):
    assert len(BURST) == 1875

    screen.pacer.arrive(BURST)
    screen.run(2.0)

    finished = next(at for at, text in screen.frames if text == BURST)
    assert finished <= CATCH_UP_SECONDS + ONE_FRAME
    assert len(screen.frames) >= 30


def test_a_burst_is_shown_as_growing_prefixes_not_all_at_once(screen):
    screen.pacer.arrive(BURST)
    screen.run(2.0)

    shown = screen.texts()
    assert all(BURST.startswith(text) for text in shown)
    assert [len(text) for text in shown] == sorted({len(text) for text in shown})
    assert max(len(after) - len(before) for before, after in zip(["", *shown], shown)) < 150


def test_each_step_ends_at_a_word_boundary_or_at_the_lookahead_cap(screen):
    text = BURST[:900] + "x" * 40 + BURST[900:]
    screen.pacer.arrive(text)
    screen.run(2.5)

    for shown in screen.texts():
        end = len(shown)
        ends_a_word = end == len(text) or text[end] in " \n"
        no_break_ahead = not any(mark in text[end : end + WORD_LOOKAHEAD] for mark in " \n")
        assert ends_a_word or no_break_ahead, text[end - 15 : end + 15]
    assert any(len(shown) > 900 and text[len(shown)] != " " for shown in screen.texts()[:-1])


def test_a_newline_ends_a_step_as_a_space_does(screen):
    text = ("word " * 7 + "last\n\n") * 80
    screen.pacer.arrive(text)
    screen.run(2.5)

    for shown in screen.texts():
        assert len(shown) == len(text) or text[len(shown)] in " \n"


def test_a_steady_stream_never_trails_the_arrived_text_by_more_than_the_catch_up_time(screen):
    arrivals = {number: "ab cd ef gh ij kl mn op qr st "[:20] for number in range(100)}
    text, arrived_at, offered = "", [], {}
    for number, piece in arrivals.items():
        text += piece
        offered[number] = text
        arrived_at.append((number * FRAME_SECONDS, len(text)))

    screen.run(6.0, offered)

    assert screen.texts()[-1] == text
    for arrival, length in arrived_at:
        shown_at = next(at for at, shown in screen.frames if len(shown) >= length - WORD_LOOKAHEAD)
        assert shown_at - arrival <= CATCH_UP_SECONDS + 2 * FRAME_SECONDS, (arrival, length)


def test_a_small_delta_while_a_burst_is_revealed_does_not_slow_the_reveal(screen):
    screen.pacer.arrive(BURST)
    screen.run(0.75)
    screen.pacer.arrive(BURST + "!")
    screen.run(1.5)

    finished = next(at for at, text in screen.frames if text == BURST + "!")
    assert finished <= CATCH_UP_SECONDS + 2 * FRAME_SECONDS


def test_a_short_text_is_shown_at_the_minimum_rate(screen):
    text = ("word " * 100).strip()
    screen.pacer.arrive(text)
    screen.run(0.3)

    assert len(screen.texts()[-1]) <= MIN_CHARS_PER_SECOND * 0.3 + WORD_LOOKAHEAD + 6
    assert len(screen.frames) >= 5


def test_a_label_shows_the_text_so_far_in_full_and_the_pacer_never_draws_over_it(screen):
    screen.pacer.arrive(BURST)
    screen.run(0.3)
    drawn = len(screen.frames)

    held = screen.pacer.hold()
    screen.run(2.0)

    assert held == BURST
    assert len(screen.frames) == drawn, "a frame drew over the label"


def test_new_text_after_a_label_resumes_from_what_is_on_screen(screen):
    screen.pacer.arrive(BURST[:500])
    screen.pacer.hold()
    drawn = len(screen.frames)

    screen.run(1.5, {0: BURST[:500] + "\n\n" + BURST[500:900]})

    first_after = screen.texts()[drawn]
    assert first_after.startswith(BURST[:500])
    assert len(first_after) < 700
    assert screen.texts()[-1] == BURST[:500] + "\n\n" + BURST[500:900]


def test_text_that_no_longer_starts_with_what_is_shown_is_redrawn_from_the_new_string(screen):
    secret = "db.cluster-1.example.com"
    screen.pacer.arrive(f"The host is {secret} and more words follow here " * 20)
    screen.run(0.3)
    on_screen = screen.texts()[-1]
    assert secret in on_screen
    redacted = f"The host is <PGHOST> and more words follow here " * 20

    screen.run(0.1, {0: redacted})

    after = screen.texts()[-1]
    assert redacted.startswith(after)
    assert secret not in after
    screen.run(2.5)
    assert screen.texts()[-1] == redacted


def test_a_write_that_raises_is_recorded_and_the_pacer_draws_nothing_more(screen):
    class Stop(BaseException):
        pass

    def stopped(text):
        screen.frames.append((screen.clock.now, text))
        raise Stop

    screen.pacer = Pacer(stopped, screen.stops.append, clock=screen.clock)
    screen.pacer.arrive(BURST)
    screen.run(0.2)
    drawn = len(screen.frames)
    screen.run(2.0)

    assert drawn == 1
    assert len(screen.frames) == 1
    assert [type(error) for error in screen.stops] == [Stop]


def test_a_write_cancelled_by_asyncio_is_not_kept_as_a_stop(screen):
    def cancelled(text):
        raise asyncio.CancelledError

    screen.pacer = Pacer(cancelled, screen.stops.append, clock=screen.clock)
    screen.pacer.arrive(BURST)

    with pytest.raises(asyncio.CancelledError):
        screen.run(0.2)
    assert screen.stops == []


def test_run_and_finish_reveal_the_text_then_end_and_leave_no_task(pacing_clock):
    frames: list[str] = []

    async def scenario():
        async with asyncio.timeout(5), Pacer(frames.append, lambda error: None) as pacer:
            pacer.arrive(BURST)
            await pacer.finish()
            assert pacer.target == pacer.shown == BURST
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())

    assert frames[-1] == BURST
    assert len(frames) >= 30
    assert pacing_clock.now <= CATCH_UP_SECONDS + 2 * FRAME_SECONDS


def test_leaving_the_pacer_mid_reveal_cancels_its_task_and_draws_nothing_more(pacing_clock):
    frames: list[str] = []

    async def scenario():
        with pytest.raises(RuntimeError):
            async with asyncio.timeout(5), Pacer(frames.append, lambda error: None) as pacer:
                pacer.arrive(BURST)
                for _ in range(5):
                    await asyncio.sleep(0)
                raise RuntimeError("stopped")
        drawn = len(frames)
        for _ in range(5):
            await asyncio.sleep(0)
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return drawn

    drawn = asyncio.run(scenario())

    assert 0 < drawn < 10
    assert len(frames) == drawn


def test_an_idle_pacer_waits_without_sleeping_in_a_loop(pacing_clock):
    async def scenario():
        async with Pacer(lambda text: None, lambda error: None):
            for _ in range(20):
                await asyncio.sleep(0)

    asyncio.run(scenario())

    assert pacing_clock.now == 0.0
