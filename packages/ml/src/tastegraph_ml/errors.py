"""Exception hierarchy for :mod:`tastegraph_ml`.

All errors derive from :class:`TastegraphMLError` (itself a :class:`ValueError`), so callers such
as the API can map the whole family to a 4xx response while still distinguishing cases.
"""

from __future__ import annotations

__all__ = [
    "CatalogMismatchError",
    "CatalogValidationError",
    "EventLogError",
    "InvalidUndoError",
    "SerializationError",
    "StateSchemaError",
    "TastegraphMLError",
    "UnknownFacetError",
    "UnknownItemError",
    "UnknownStrategyError",
]


class TastegraphMLError(ValueError):
    """Base class for every error raised by the library."""


class CatalogValidationError(TastegraphMLError):
    """A :class:`~tastegraph_ml.catalog.CatalogView` failed shape / dtype / norm validation."""


class CatalogMismatchError(TastegraphMLError):
    """A persisted state was produced against a different catalog (fingerprint mismatch)."""


class SerializationError(TastegraphMLError):
    """A JSON-compatible payload could not be decoded into the expected object."""


class StateSchemaError(SerializationError):
    """A persisted state has an unknown strategy name or an unsupported ``schema_version``."""


class UnknownItemError(TastegraphMLError):
    """An event or edit referenced an item id that is not in the catalog."""


class UnknownFacetError(TastegraphMLError):
    """A live profile edit referenced a facet id the active strategy does not have.

    ``Strategy.update`` never raises this (unknown facets are no-ops by contract, so any log
    replays into any strategy). The API raises it, as 422 ``unknown-facet``, when it validates
    a live ``PATCH .../profile`` edit against ``profile(state).facets`` before appending it.
    """


class InvalidUndoError(TastegraphMLError):
    """An ``undo`` targets a missing, later, already-undone, ``undo`` or ``served`` event."""


class EventLogError(TastegraphMLError):
    """A session log handed to :func:`~tastegraph_ml.replay.replay` is not numbered 1, 2, ...

    (or a catch-up tail does not continue the state's ``event_count``)."""


class UnknownStrategyError(TastegraphMLError):
    """A strategy name is not registered in :mod:`tastegraph_ml.registry`."""
