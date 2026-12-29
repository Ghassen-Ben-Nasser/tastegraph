"""Serve, log and replay: the helpers that keep a session's state reproducible from its log.

The contract (ADR-0005, protocol docstring):

* The API numbers a session's log ``1, 2, 3, ...`` without gaps and applies **every** logged
  event, of every kind, to the state with ``Strategy.update`` in that order. That includes
  ``undo`` (applied by refitting from the observation list) and ``served``.
* Whenever the API serves a selection or a page of recommendations it uses
  :func:`serve_selection` / :func:`serve_recommendations`: they call the strategy, build the
  :class:`~tastegraph_ml.types.ServedEvent` to append, and return the state *after* that event.
  ``select_next`` / ``recommend`` may only change the RNG, and applying ``served`` re-keys the
  RNG to ``RngState.for_served(seed, seq)``; therefore the persisted state equals
  ``update(state_before, served)``, which is exactly what a replay computes.
* Hence :func:`replay` of the full log from ``init_state(catalog, seed)`` reproduces the live
  state bit-for-bit (``to_dict()`` equal), RNG position included.

Uses of :func:`replay` / :func:`catch_up` in the API:

1. **Lab strategy switch**: a strategy without a state gets the whole log replayed into a fresh
   ``init_state(catalog, session.seed)``; one with a stale state is caught up with the tail.
   Facet ids are strategy-specific, and facet edits naming an unknown facet are no-ops by
   contract, so any log replays into any strategy.
2. **Recovery**: a stored state cannot be loaded (schema bump, catalog re-projection).
3. **Audit**: the property tests replay logs and compare with the live state.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import EventLogError
from tastegraph_ml.protocol import Strategy
from tastegraph_ml.serialization import StrategyState
from tastegraph_ml.types import (
    InteractionEvent,
    InteractionMode,
    Scored,
    Selection,
    ServedCall,
    ServedEvent,
)

__all__ = [
    "LoggedEvent",
    "Served",
    "catch_up",
    "replay",
    "serve_recommendations",
    "serve_selection",
]


@dataclass(frozen=True, slots=True)
class LoggedEvent:
    """One row of the session log: its 1-based ``seq`` and the decoded event."""

    seq: int
    event: InteractionEvent

    def __post_init__(self) -> None:
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 1:
            raise ValueError(f"seq must be an int >= 1, got {self.seq!r}")


@dataclass(frozen=True, slots=True)
class Served[R, S: StrategyState]:
    """Result of :func:`serve_selection` / :func:`serve_recommendations`.

    Attributes:
        result: The :class:`~tastegraph_ml.types.Selection` or list of
            :class:`~tastegraph_ml.types.Scored` to return to the client.
        event: The ``served`` event to append with ``seq == state.event_count``.
        state: The state after the event: persist this one.
    """

    result: R
    event: ServedEvent
    state: S


def catch_up[S: StrategyState](strategy: Strategy[S], state: S, tail: Sequence[LoggedEvent]) -> S:
    """Apply ``tail`` (the log rows after ``state.event_count``) to ``state`` in order.

    Raises:
        EventLogError: If the tail does not continue at ``state.event_count + 1`` without gaps.
        UnknownItemError / InvalidUndoError: From ``update`` (cannot happen for a log the API
            validated before appending).
    """
    for row in tail:
        expected = state.event_count + 1
        if row.seq != expected:
            raise EventLogError(
                f"log seq {row.seq} does not continue the state (expected {expected})"
            )
        state = strategy.update(state, row.event)
    return state


def replay[S: StrategyState](
    strategy: Strategy[S], catalog: CatalogView, seed: int, log: Sequence[LoggedEvent]
) -> S:
    """Rebuild ``strategy``'s state from ``init_state(catalog, seed)`` and the full ``log``.

    Raises:
        EventLogError: If the log is not numbered ``1, 2, 3, ...``.
    """
    return catch_up(strategy, strategy.init_state(catalog, seed), log)


def serve_selection[S: StrategyState](
    strategy: Strategy[S], state: S, mode: InteractionMode, k: int
) -> Served[Selection, S]:
    """Call ``select_next`` and return the selection, its ``served`` event and the new state."""
    selection, _ = strategy.select_next(state, mode, k)
    event = ServedEvent(
        call=ServedCall.SELECT_NEXT,
        mode=selection.mode,
        strategy=selection.strategy,
        item_ids=selection.item_ids,
        k=k,
    )
    # select_next may only change the RNG, which update(served) overwrites; applying the event
    # to the pre-selection state therefore gives the same state a replay will compute.
    return Served(result=selection, event=event, state=strategy.update(state, event))


def serve_recommendations[S: StrategyState](
    strategy: Strategy[S], state: S, n: int, diversity: float
) -> Served[list[Scored], S]:
    """Call ``recommend`` and return the ranking, its ``served`` event and the new state."""
    recs, _ = strategy.recommend(state, n, diversity)
    event = ServedEvent(
        call=ServedCall.RECOMMEND,
        mode=InteractionMode.FEED,
        strategy=strategy.name,
        item_ids=tuple(r.item_id for r in recs),
        k=n,
        diversity=diversity,
    )
    return Served(result=recs, event=event, state=strategy.update(state, event))
