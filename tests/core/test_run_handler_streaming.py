"""Integration test: the websocket dispatcher really streams per yield.

The controller-level tests in ``test_music_search_stream.py`` exercise
``MusicController.search_stream`` in isolation - they prove the handler yields
the right chunks in the right order. This file exercises the LAYER BELOW that:
``WebsocketClientHandler._run_handler`` with the new ``partial_per_yield`` opt-in.

Together the two files cover the full server-side path: a handler decorated
with ``@api_command(..., partial_per_yield=True)`` actually causes the
dispatcher to flush each yielded value as its own ``partial=True`` frame on
the wire, terminated by a ``partial=False`` empty-list frame - and the
existing batched async-generator path (large library listings) is unchanged.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, Mock

from music_assistant_models.api import SuccessResultMessage

from music_assistant.controllers.webserver.websocket_client import WebsocketClientHandler
from music_assistant.helpers.api import APICommandHandler


def _make_handler(target: object, *, partial_per_yield: bool = False) -> APICommandHandler:
    return APICommandHandler(
        command="test/cmd",
        signature=inspect.signature(target),  # type: ignore[arg-type]
        type_hints={},
        target=target,  # type: ignore[arg-type]
        partial_per_yield=partial_per_yield,
    )


def _make_client() -> WebsocketClientHandler:
    """Build a WebsocketClientHandler with just enough state for ``_run_handler``."""
    client = WebsocketClientHandler.__new__(WebsocketClientHandler)
    client._logger = logging.getLogger("test_run_handler_streaming")
    client._send_message = AsyncMock(return_value=None)  # type: ignore[method-assign]
    client.mass = Mock()
    return client


def _make_command_msg(message_id: str = "msg-1") -> Mock:
    msg = Mock()
    msg.message_id = message_id
    msg.args = {}
    msg.command = "test/cmd"
    return msg


async def test_partial_per_yield_emits_one_frame_per_yield_plus_terminator() -> None:
    """``partial_per_yield=True`` → N partial=True frames + 1 partial=False terminator."""

    async def streaming_handler() -> AsyncGenerator[str]:
        yield "alpha"
        yield "bravo"
        yield "charlie"

    handler = _make_handler(streaming_handler, partial_per_yield=True)
    client = _make_client()
    msg = _make_command_msg("msg-stream")

    await client._run_handler(handler, msg)

    calls = client._send_message.call_args_list  # type: ignore[attr-defined]
    sent: list[SuccessResultMessage] = [c.args[0] for c in calls]

    assert len(sent) == 4
    # frames 0-2: per-yield partials, each carrying [item]
    for i, item in enumerate(["alpha", "bravo", "charlie"]):
        assert isinstance(sent[i], SuccessResultMessage)
        assert sent[i].message_id == "msg-stream"
        assert sent[i].partial is True
        assert sent[i].result == [item]
    # frame 3: end-of-stream terminator, empty list
    assert sent[3].partial is False
    assert sent[3].result == []


async def test_partial_per_yield_false_keeps_legacy_500_batching() -> None:
    """Default async-generator handler (no opt-in) still bundles into a single < 500 frame."""

    async def listing_handler() -> AsyncGenerator[int]:
        for i in range(3):
            yield i

    handler = _make_handler(listing_handler, partial_per_yield=False)
    client = _make_client()
    msg = _make_command_msg("msg-listing")

    await client._run_handler(handler, msg)

    calls = client._send_message.call_args_list  # type: ignore[attr-defined]
    assert len(calls) == 1
    sent = calls[0].args[0]
    assert isinstance(sent, SuccessResultMessage)
    assert sent.partial is False
    assert sent.result == [0, 1, 2]


async def test_partial_per_yield_emits_frames_in_real_time() -> None:
    """Each per-yield send must happen close to its yield, not batched at the end.

    Smoking-gun that streaming is actually progressive (a buggy implementation
    that gathered yields and then sent them all at the end would still pass an
    "order" or "count" check; the wall-clock proximity check would not).
    """
    loop = asyncio.get_event_loop()
    yield_times: list[float] = []
    send_times: list[float] = []

    async def streaming_handler() -> AsyncGenerator[int]:
        for i in range(3):
            yield_times.append(loop.time())
            yield i
            await asyncio.sleep(0.05)

    async def capture_send(*_args: object, **_kwargs: object) -> None:
        send_times.append(loop.time())

    handler = _make_handler(streaming_handler, partial_per_yield=True)
    client = _make_client()
    client._send_message = AsyncMock(side_effect=capture_send)  # type: ignore[method-assign]
    msg = _make_command_msg("msg-realtime")

    await client._run_handler(handler, msg)

    # 3 partial sends + 1 terminator
    assert len(send_times) == 4
    # each partial send happens within 20ms of its yield - well below the 50ms
    # sleep, which is what proves the dispatcher didn't batch.
    for i in range(3):
        delta = send_times[i] - yield_times[i]
        assert 0 <= delta < 0.02, (
            f"send[{i}] happened {delta:.3f}s after yield[{i}]; "
            "dispatcher is not flushing per-yield"
        )
    # terminator arrives after the final sleep
    assert send_times[3] - yield_times[2] >= 0.04


async def test_partial_per_yield_handles_empty_generator() -> None:
    """A generator that yields nothing still sends the partial=False terminator."""

    async def empty_handler() -> AsyncGenerator[str]:
        return  # yields nothing
        yield  # pragma: no cover - makes the function an async generator

    handler = _make_handler(empty_handler, partial_per_yield=True)
    client = _make_client()
    msg = _make_command_msg("msg-empty")

    await client._run_handler(handler, msg)

    calls = client._send_message.call_args_list  # type: ignore[attr-defined]
    assert len(calls) == 1
    sent = calls[0].args[0]
    assert sent.partial is False
    assert sent.result == []
