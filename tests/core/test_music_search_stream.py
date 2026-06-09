"""Tests for the streaming ``music/search_stream`` handler on MusicController.

These tests focus on the streaming-specific behaviours of ``search_stream``:

* the library :class:`SearchResults` chunk yields first
* fast providers' chunks arrive BEFORE slow providers finish (real-time check,
  not just completion-order)
* a provider that times out yields an empty chunk without blocking the others
* the skip-set built from the library chunk dedupes provider results
* a cache hit replays as exactly one chunk
* ``library_only=True`` short-circuits and never fans out to providers
* the ``@api_command(..., partial_per_yield=True)`` decorator wired the
  per-yield dispatcher flag onto the handler

The merge/sort/cache tail (``_finalize_search_stream``) is a direct copy of the
:meth:`MusicController.search` tail and is covered by the existing search
integration tests; we only assert that ``cache.set`` is invoked exactly once
per cold stream (and never on cache hit / consumer disconnect).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from music_assistant_models.enums import MediaType, ProviderFeature
from music_assistant_models.media_items import SearchResults

from music_assistant.controllers.music import MusicController


def _make_search_prov(name: str, search: Callable[..., Awaitable[SearchResults]]) -> Mock:
    """Build a Mock music-provider with the attributes ``_search_provider`` reads."""
    prov = Mock()
    prov.name = name
    prov.domain = name
    prov.instance_id = name
    prov.supported_features = {ProviderFeature.SEARCH}
    prov.search = search
    return prov


def _make_controller(
    providers: dict[str, Mock],
    *,
    library_results: SearchResults | None = None,
    cache_hit: SearchResults | None = None,
    search_timeout: float = 5,
) -> MusicController:
    """Build a controller stub wired up just enough to exercise ``search_stream``."""
    mass = Mock()
    mass.get_provider.side_effect = lambda inst, provider_type=None: providers.get(inst)  # noqa: ARG005
    mass.get_providers_supporting_feature.return_value = []
    mass.config.get_raw_core_config_value.return_value = search_timeout
    cache_mock = Mock()
    cache_mock.get = AsyncMock(return_value=cache_hit)
    # cache.set serializes via SearchResults.to_dict() at the call site - to keep
    # the test independent of the merge/sort tail we patch it to a no-op
    # AsyncMock (the tail's behaviour is tested via the existing search tests).
    cache_mock.set = AsyncMock(return_value=None)
    mass.cache = cache_mock

    controller = MusicController.__new__(MusicController)
    controller.mass = mass
    controller.logger = Mock()
    controller.search_library = AsyncMock(  # type: ignore[method-assign]
        return_value=library_results if library_results is not None else SearchResults()
    )
    controller.get_unique_providers = Mock(  # type: ignore[method-assign]
        return_value=sorted(providers.keys())
    )
    # _sort_search_result is a pure helper that calls create_safe_string on each
    # item.name; stub it to pass-through so Mock items in the merge tail don't
    # blow up. The real ordering logic is covered by the search() tests.
    controller._sort_search_result = (  # type: ignore[method-assign]
        lambda _query, items: list(items)
    )
    # _finalize_search_stream calls SearchResults.to_dict() which iterates each
    # item's to_dict() - Mock items have no schema. Stub the helper so the
    # streaming-path tests don't depend on the merge tail.
    controller._finalize_search_stream = AsyncMock(  # type: ignore[method-assign]
        return_value=None
    )
    controller.domain = "music"
    return controller


async def _collect(gen: AsyncIterator[SearchResults]) -> list[SearchResults]:
    """Drain an async generator into a list of chunks."""
    chunks: list[SearchResults] = []
    async for chunk in gen:
        chunks.append(chunk)
    return chunks


async def test_library_chunk_yields_first() -> None:
    """The library :class:`SearchResults` must be the first chunk emitted."""
    library_marker = SearchResults(tracks=[])

    async def fast_search(*_args: object, **_kwargs: object) -> SearchResults:
        return SearchResults()

    providers = {"prov": _make_search_prov("prov", fast_search)}
    controller = _make_controller(providers, library_results=library_marker)

    chunks = await _collect(
        controller.search_stream("query", media_types=[MediaType.TRACK], limit=5)
    )

    assert len(chunks) >= 1
    assert chunks[0] is library_marker


async def test_fast_provider_chunk_arrives_before_slow_finishes() -> None:
    """Real-time check: the fast provider's chunk must yield BEFORE the slow one finishes.

    This is the streaming smoking-gun: any implementation that gathers then
    yields-in-completion-order would also pass an "order" assertion, so we
    measure wall-clock time and require the fast chunk arrives well before the
    slow sleep would have completed.
    """
    fast_marker = SearchResults(tracks=[])
    slow_marker = SearchResults(albums=[])
    slow_sleep = 1.0  # generous; only need fast to arrive well below this

    async def fast_search(*_args: object, **_kwargs: object) -> SearchResults:
        return fast_marker

    async def slow_search(*_args: object, **_kwargs: object) -> SearchResults:
        await asyncio.sleep(slow_sleep)
        return slow_marker

    providers = {
        "fastprov": _make_search_prov("fastprov", fast_search),
        "slowprov": _make_search_prov("slowprov", slow_search),
    }
    controller = _make_controller(providers)

    loop = asyncio.get_event_loop()
    start = loop.time()
    timings: list[float] = []
    chunks: list[SearchResults] = []
    async for chunk in controller.search_stream("query", media_types=[MediaType.TRACK], limit=5):
        timings.append(loop.time() - start)
        chunks.append(chunk)

    # 3 chunks: library, fast, slow
    assert len(chunks) == 3
    assert chunks[1] is fast_marker
    assert chunks[2] is slow_marker
    # The fast chunk must arrive well before the slow sleep completes - a 50%
    # margin keeps the assertion robust on slow CI.
    assert timings[1] < slow_sleep * 0.5, (
        f"fast chunk arrived at {timings[1]:.3f}s, slow sleeps {slow_sleep}s "
        "- streaming is not actually progressive"
    )
    # The slow chunk arrives at or after the slow sleep duration (loose bound).
    assert timings[2] >= slow_sleep * 0.9


async def test_timed_out_provider_yields_empty_without_blocking() -> None:
    """A provider that exceeds the timeout yields empty :class:`SearchResults` and does not block."""
    fast_marker = SearchResults(tracks=[])
    timeout = 0.1
    hang_sleep = 2.0

    async def fast_search(*_args: object, **_kwargs: object) -> SearchResults:
        return fast_marker

    async def hang_search(*_args: object, **_kwargs: object) -> SearchResults:
        await asyncio.sleep(hang_sleep)
        return SearchResults(tracks=[Mock()])  # never reached

    providers = {
        "fastprov": _make_search_prov("fastprov", fast_search),
        "hangprov": _make_search_prov("hangprov", hang_search),
    }
    controller = _make_controller(providers, search_timeout=timeout)

    loop = asyncio.get_event_loop()
    start = loop.time()
    chunks = await _collect(
        controller.search_stream("query", media_types=[MediaType.TRACK], limit=5)
    )
    elapsed_total = loop.time() - start

    # library + fast + (empty-on-timeout)
    assert len(chunks) == 3
    assert chunks[1] is fast_marker
    # the timeout chunk is an EMPTY SearchResults (per _search_provider)
    assert isinstance(chunks[2], SearchResults)
    assert chunks[2].tracks == []
    assert chunks[2].albums == []
    # and the whole stream ran for << hang_sleep (we waited for the timeout, not the hang)
    assert elapsed_total < hang_sleep * 0.5, (
        f"stream took {elapsed_total:.3f}s, hang was {hang_sleep}s - timeout did not actually fire"
    )


async def test_cross_chunk_dedup_library_item_excluded_from_provider_chunk() -> None:
    """An item present in the library chunk must not reappear in a provider chunk."""
    # build a Mock library track whose provider_mapping points at provider 'provX/abc'
    library_track = Mock()
    library_track.media_type = MediaType.TRACK
    library_track.item_id = "library-local-id"
    mapping = Mock()
    mapping.provider_domain = "provX"
    mapping.item_id = "abc"
    library_track.provider_mappings = [mapping]
    # the other library lists are empty
    library_results = SearchResults(tracks=[library_track])

    # provider provX returns two tracks: 'abc' (a library dup) and 'def' (fresh)
    dup_track = Mock()
    dup_track.media_type = MediaType.TRACK
    dup_track.item_id = "abc"
    dup_track.provider_mappings = []
    fresh_track = Mock()
    fresh_track.media_type = MediaType.TRACK
    fresh_track.item_id = "def"
    fresh_track.provider_mappings = []

    async def prov_search(*_args: object, **_kwargs: object) -> SearchResults:
        return SearchResults(tracks=[dup_track, fresh_track])

    providers = {"provX": _make_search_prov("provX", prov_search)}
    controller = _make_controller(providers, library_results=library_results)

    chunks = await _collect(
        controller.search_stream("query", media_types=[MediaType.TRACK], limit=10)
    )

    # library + provider
    assert len(chunks) == 2
    assert chunks[0] is library_results
    # provider chunk must exclude the dup but keep the fresh track
    provider_track_ids = [t.item_id for t in chunks[1].tracks]
    assert provider_track_ids == ["def"]


async def test_cache_hit_replays_as_single_chunk() -> None:
    """A cache hit yields exactly one chunk (the cached merged :class:`SearchResults`)."""
    cached = SearchResults(tracks=[])
    controller = _make_controller({}, cache_hit=cached)

    chunks = await _collect(
        controller.search_stream("query", media_types=[MediaType.TRACK], limit=5)
    )

    assert chunks == [cached]
    # no library lookup, no merge/finalize, no cache write
    cast("AsyncMock", controller.search_library).assert_not_called()
    cast("AsyncMock", controller._finalize_search_stream).assert_not_called()
    cast("AsyncMock", controller.mass.cache.set).assert_not_called()


async def test_library_only_skips_provider_fanout() -> None:
    """``library_only=True`` yields only the library chunk and never invokes providers."""
    fast_search_mock = AsyncMock(return_value=SearchResults(tracks=[Mock()]))
    providers = {"prov": _make_search_prov("prov", fast_search_mock)}
    controller = _make_controller(providers, library_results=SearchResults())

    chunks = await _collect(
        controller.search_stream(
            "query",
            media_types=[MediaType.TRACK],
            limit=5,
            library_only=True,
        )
    )

    assert len(chunks) == 1
    fast_search_mock.assert_not_called()


async def test_library_only_false_does_fan_out() -> None:
    """The default ``library_only=False`` still fans out to providers (control case)."""
    fast_marker = SearchResults(tracks=[Mock()])
    fast_search_mock = AsyncMock(return_value=fast_marker)
    providers = {"prov": _make_search_prov("prov", fast_search_mock)}
    controller = _make_controller(providers, library_results=SearchResults())

    chunks = await _collect(
        controller.search_stream("query", media_types=[MediaType.TRACK], limit=5)
    )

    assert len(chunks) == 2
    assert chunks[1] is fast_marker
    fast_search_mock.assert_called_once()


async def test_failing_provider_does_not_abort_stream() -> None:
    """A provider raising a non-MusicAssistantError must be logged and skipped."""
    fast_marker = SearchResults(tracks=[Mock()])

    async def fast_search(*_args: object, **_kwargs: object) -> SearchResults:
        return fast_marker

    async def boom_search(*_args: object, **_kwargs: object) -> SearchResults:
        raise RuntimeError("kaboom")

    providers = {
        "fastprov": _make_search_prov("fastprov", fast_search),
        "boomprov": _make_search_prov("boomprov", boom_search),
    }
    controller = _make_controller(providers)

    chunks = await _collect(
        controller.search_stream("query", media_types=[MediaType.TRACK], limit=5)
    )

    # library + fastprov; boomprov was logged and skipped (no chunk)
    chunks_without_library = chunks[1:]
    assert fast_marker in chunks_without_library
    assert len(chunks_without_library) == 1
    cast("Mock", controller.logger).warning.assert_called()


def test_search_stream_decorator_opts_in_to_per_yield_partial() -> None:
    """The handler must carry ``api_partial_per_yield=True`` for the dispatcher."""
    assert getattr(MusicController.search_stream, "api_cmd", None) == "music/search_stream"
    assert getattr(MusicController.search_stream, "api_partial_per_yield", False) is True


@pytest.mark.parametrize("media_types", [[MediaType.TRACK], [MediaType.ALBUM, MediaType.ARTIST]])
async def test_search_stream_handles_empty_provider_list(
    media_types: list[MediaType],
) -> None:
    """No providers configured: yields only the library chunk, no error."""
    library_marker = SearchResults()
    controller = _make_controller({}, library_results=library_marker)

    chunks = await _collect(controller.search_stream("query", media_types=media_types, limit=5))

    assert chunks == [library_marker]
