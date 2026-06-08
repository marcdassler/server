"""Tests for per-provider search timeout/isolation on MusicController."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import cast
from unittest.mock import Mock

import pytest
from music_assistant_models.enums import ProviderFeature
from music_assistant_models.errors import MusicAssistantError
from music_assistant_models.media_items import SearchResults

from music_assistant.controllers.music import MusicController


def _make_controller(prov: Mock) -> MusicController:
    mass = Mock()
    mass.get_provider.return_value = prov
    controller = MusicController.__new__(MusicController)
    controller.mass = mass
    controller.logger = Mock()
    return controller


def _make_search_prov(name: str, search: Callable[..., Awaitable[SearchResults]]) -> Mock:
    prov = Mock()
    prov.name = name
    prov.domain = name
    prov.supported_features = {ProviderFeature.SEARCH}
    prov.search = search
    return prov


async def test_search_provider_times_out_returns_empty() -> None:
    """A provider slower than the timeout yields empty results, not a hang."""

    async def slow_search(*_args: object, **_kwargs: object) -> SearchResults:
        await asyncio.sleep(5)
        return SearchResults(tracks=[Mock()])

    controller = _make_controller(_make_search_prov("slowprov", slow_search))

    result = await controller._search_provider("query", "slowprov", [], limit=5, timeout=0.05)

    assert isinstance(result, SearchResults)
    assert result.tracks == []
    cast("Mock", controller.logger).warning.assert_called()


async def test_search_provider_fast_returns_results() -> None:
    """A provider that responds within the timeout returns its results."""
    sentinel = SearchResults(tracks=[Mock()])

    async def fast_search(*_args: object, **_kwargs: object) -> SearchResults:
        return sentinel

    controller = _make_controller(_make_search_prov("fastprov", fast_search))

    result = await controller._search_provider("query", "fastprov", [], limit=5, timeout=5)

    assert result is sentinel


async def test_search_provider_no_timeout_waits() -> None:
    """timeout=None means no limit (preserves the original behaviour)."""
    sentinel = SearchResults()

    async def search(*_args: object, **_kwargs: object) -> SearchResults:
        return sentinel

    controller = _make_controller(_make_search_prov("prov", search))

    result = await controller._search_provider("query", "prov", [], timeout=None)

    assert result is sentinel


async def test_search_provider_reraises_provider_error() -> None:
    """A provider error is still raised (caught/logged by the gather in search())."""

    async def failing_search(*_args: object, **_kwargs: object) -> SearchResults:
        raise MusicAssistantError("boom")

    controller = _make_controller(_make_search_prov("errprov", failing_search))

    with pytest.raises(MusicAssistantError):
        await controller._search_provider("query", "errprov", [], limit=5, timeout=5)
