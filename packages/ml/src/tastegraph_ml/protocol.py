"""The frozen ``Strategy`` protocol (Phase 0 interface freeze; changes need an ADR amendment).

This is the brief's protocol with one refinement agreed by the orchestrator: the RNG lives
*inside* the state (see :class:`~tastegraph_ml.serialization.RngState`). Therefore every method
that consumes randomness returns the advanced state alongside its result, and the strategy
itself is stateless configuration (safe to share across sessions and threads).

Contract for implementers:

* ``init_state(catalog, seed)``: build the initial state (``state.seed == seed``,
  ``state.event_count == 0``); equal seeds give equal states.
* ``select_next(state, mode, k)``: pure; returns ``(Selection, new_state)``; never mutates
  ``state``, and ``new_state`` differs from ``state`` **only in its RNG**. ``k`` counts cards
  for ``swipe``/``feed``, cells for ``grid`` and *pairs* for ``pair`` (see
  :class:`~tastegraph_ml.types.Selection`; the API passes its ``k`` query parameter through
  unchanged). Must not return removed items. Every item carries a non-empty human-readable
  ``reasoning``, a :class:`~tastegraph_ml.types.SelectionSlot` and, for faceted strategies,
  the ``facet_id`` it was chosen for.
* ``update(state, event)``: pure; returns the new state; accepts **every** event kind and
  advances ``event_count`` by one (the event's ``seq``):

  * unknown item ids raise :class:`~tastegraph_ml.errors.UnknownItemError`;
  * facet edits (mute / unmute / boost) naming a facet the state does not have are **no-ops**
    and never raise, because facet ids are strategy-specific and a Lab switch replays any log
    into any strategy (the API rejects unknown facets of the *active* strategy with 422
    before it appends a live edit);
  * ``undo(target_seq)`` refits the evidence from the observation list without the target
    (exact under ADR-0004); an invalid target raises
    :class:`~tastegraph_ml.errors.InvalidUndoError`;
  * ``served`` changes no evidence and sets the RNG to
    ``RngState.for_served(state.seed, seq)``.

* ``recommend(state, n, diversity)``: pure; ``diversity`` in ``[0, 1]`` (0 = pure relevance);
  returns at most ``n`` :class:`~tastegraph_ml.types.Scored` in rank order, never including
  removed items; like ``select_next`` it may only change the RNG.
* ``profile(state)``: pure and deterministic (no RNG); returns a
  :class:`~tastegraph_ml.types.TasteProfile`.
* ``diagnostics(state)``: pure and deterministic (no RNG); returns a small JSON-compatible,
  human-oriented summary for Lab mode (the API's ``LabState.state_summary``), e.g. posterior
  mean norm, top variances, log-det, facet count and weights. Never the raw serialized state.

Together these rules make replay exact: replaying the full log (``served`` included) from
``init_state(catalog, seed)`` reproduces the live state bit-for-bit, provided the API serves
through :func:`tastegraph_ml.replay.serve_selection` /
:func:`~tastegraph_ml.replay.serve_recommendations` (ADR-0005).

Persistence is handled by the state itself (``state.to_dict()`` /
``StateCls.from_dict(data, catalog)``) and by :func:`tastegraph_ml.registry.load_state`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.serialization import JSONValue, StrategyState
from tastegraph_ml.types import InteractionEvent, InteractionMode, Scored, Selection, TasteProfile

__all__ = ["Strategy"]


@runtime_checkable
class Strategy[S: StrategyState](Protocol):
    """A pluggable preference-learning strategy over one :class:`CatalogView`.

    Type parameter ``S`` is the strategy's concrete :class:`StrategyState` subclass.
    """

    @property
    def name(self) -> str:
        """Registry name, one of ``random``, ``popularity``, ``rocchio_mmr``, ``bayes_bt``,
        ``multifacet``, ``hybrid``."""
        ...

    def init_state(self, catalog: CatalogView, seed: int) -> S:
        """Create the initial state for a new session over ``catalog`` seeded with ``seed``."""
        ...

    def select_next(self, state: S, mode: InteractionMode, k: int) -> tuple[Selection, S]:
        """Choose the next ``k`` cards / cells / pairs to show; returns the advanced state."""
        ...

    def update(self, state: S, event: InteractionEvent) -> S:
        """Return the state after applying one logged event of any kind (see the contract)."""
        ...

    def recommend(self, state: S, n: int, diversity: float) -> tuple[list[Scored], S]:
        """Rank up to ``n`` catalog items; ``diversity`` in [0, 1]; returns the advanced state."""
        ...

    def profile(self, state: S) -> TasteProfile:
        """Summarize the state as an inspectable, editable taste profile."""
        ...

    def diagnostics(self, state: S) -> dict[str, JSONValue]:
        """Return a small JSON-compatible Lab-mode summary of the learner state (no RNG)."""
        ...
