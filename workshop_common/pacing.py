"""Reveal streamed answer text at a steady pace, so a burst of text reads as typing.

After a tool call, Claude Sonnet 5.5 on Amazon Bedrock holds the whole answer and sends it in
one burst: about 1,875 characters within 24 ms. Drawn as it arrives, the answer would appear at
once. The ``Pacer`` shows what has arrived a step at a time instead.

Each frame the pacer moves the reveal forward by the time since the last frame times the rate.
The rate is ``MIN_CHARS_PER_SECOND`` or the backlog divided by ``CATCH_UP_SECONDS``, whichever is
larger, so the text on screen is never more than about ``CATCH_UP_SECONDS`` behind the text that
has arrived. It never falls while a backlog remains, so later small pieces cannot slow a
reveal that is under way. A step ends at the next space or newline within ``WORD_LOOKAHEAD``
characters, so words are not cut.

The pacer shows only prefixes of the latest text it was given, never other text. A caller that
must hide values (see ``redaction``) gives it the text already hidden.
"""

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Self

FRAME_SECONDS = 0.03
MIN_CHARS_PER_SECOND = 400
CATCH_UP_SECONDS = 1.5
WORD_LOOKAHEAD = 12
_WORD_ENDS = (" ", "\n")


def now() -> float:
    """Return the time in seconds the pacer measures its frames by."""
    return time.monotonic()


async def sleep(seconds: float) -> None:
    """Wait ``seconds`` between two frames."""
    await asyncio.sleep(seconds)


def _common_prefix(first: str, second: str) -> int:
    """Return how many characters ``first`` and ``second`` start with in common."""
    size = 0
    for left, right in zip(first, second, strict=False):
        if left != right:
            break
        size += 1
    return size


class Pacer:
    """Reveals the latest text it is given through ``draw``, a step per frame.

    Use it as an async context manager. Entering starts its frame task; leaving cancels and
    awaits that task, whether the block returns or raises, so no task outlives the block.
    ``arrive`` gives it text, ``hold`` ends the reveal for a label, and ``finish`` waits until
    everything that arrived is shown.

    A write that raises Streamlit's stop or rerun, or any other ``BaseException`` but a
    cancellation, goes to ``on_stop``, and the pacer draws nothing more.
    """

    def __init__(
        self,
        draw: Callable[[str], None],
        on_stop: Callable[[BaseException], None],
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        """Set up a pacer.

        Args:
            draw: Shows a prefix of the text, with the breathing dot after it.
            on_stop: Receives the exception a ``draw`` raised.
            clock: Returns the time in seconds. Defaults to this module's ``now``.
            sleeper: Awaitable that waits a number of seconds. Defaults to this module's
                ``sleep``.
        """
        self._draw = draw
        self._on_stop = on_stop
        self._clock = clock or now
        self._sleep = sleeper or sleep
        self.target = ""
        self.shown = ""
        self.halted = False
        self._position = 0.0
        self._rate = float(MIN_CHARS_PER_SECOND)
        self._last = 0.0
        self._closing = False
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def __aenter__(self) -> Self:
        self._task = asyncio.ensure_future(self._run())
        return self

    async def __aexit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    @property
    def pending(self) -> bool:
        """Whether some arrived text is not on screen yet."""
        return not self.halted and self.shown != self.target

    def arrive(self, target: str) -> None:
        """Take ``target`` as the answer so far; the reveal goes on from what is on screen."""
        if not self.pending:
            self._rate = float(MIN_CHARS_PER_SECOND)
            self._last = self._clock()
        self.target = target
        common = _common_prefix(self.shown, target)
        self._position = min(max(self._position, common), len(self.shown))
        if common < len(self.shown):
            self._position = float(common)
        backlog = len(target) - common
        self._rate = max(self._rate, MIN_CHARS_PER_SECOND, backlog / CATCH_UP_SECONDS)
        self._wake.set()

    def hold(self) -> str:
        """End the reveal: count all arrived text as shown, and return it for the caller to draw.

        For a label that follows the text: the caller shows the text in full next to the label,
        and the pacer draws nothing until different text arrives.
        """
        self.shown = self.target
        self._position = float(len(self.target))
        return self.target

    def frame(self) -> None:
        """Draw the next step of the reveal, when there is one to draw."""
        if not self.pending:
            return
        moment = self._clock()
        self._position += self._rate * (moment - self._last)
        self._last = moment
        end = self._word_end(min(len(self.target), math.ceil(self._position)))
        step = self.target[:end]
        if step != self.shown:
            self._show(step)

    async def finish(self) -> None:
        """Wait until all arrived text is on screen, at most about ``CATCH_UP_SECONDS``."""
        self._closing = True
        self._wake.set()
        if self._task is not None:
            await asyncio.shield(self._task)

    def _word_end(self, end: int) -> int:
        if end >= len(self.target):
            return len(self.target)
        window = self.target[end : end + WORD_LOOKAHEAD]
        breaks = [window.find(mark) for mark in _WORD_ENDS if mark in window]
        return end + min(breaks, default=0)

    def _show(self, step: str) -> None:
        try:
            self._draw(step)
        except asyncio.CancelledError:
            raise
        except BaseException as error:  # a stop or rerun from Streamlit: handed to on_stop
            self.halted = True
            self._on_stop(error)
            return
        self.shown = step

    async def _run(self) -> None:
        while not self.halted:
            if not self.pending:
                if self._closing:
                    return
                self._wake.clear()
                await self._wake.wait()
                continue
            await self._sleep(FRAME_SECONDS)
            self.frame()
