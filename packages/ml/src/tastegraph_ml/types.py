"""Core value types shared by every strategy, the API and the evaluation harness.

Everything here is an immutable (``frozen=True``) dataclass or a string enum, so values can be
hashed, shared between threads and compared structurally. Sequences are stored as tuples.

Event vocabulary (frozen in Phase 0, see ADR-0004 for how each outcome enters the likelihood
and ADR-0005 for the log):

* Preference evidence (:data:`UserInteraction`):

  * :class:`SwipeEvent` — like / dislike / skip on a single card (stage 1).
  * :class:`PairEvent` — left / right / both / neither on a side-by-side pair (stage 2).
  * :class:`GridEvent` — the subset picked from a shown grid (stage 3).
  * :class:`FeedEvent` — like / dislike / save on a recommendation (endless feed).

* Profile edits (:data:`EditEvent`): :class:`RemoveItemEvent`, :class:`MuteFacetEvent`,
  :class:`UnmuteFacetEvent`, :class:`BoostFacetEvent`, :class:`SetExplorationEvent`.
* :class:`UndoEvent` retracts an earlier evidence or edit event by its session ``seq``. It goes
  through ``Strategy.update`` like every other event: the state keeps the observation list and
  refits from it without the target (exact, because ADR-0004 refits from the full list).
* :class:`ServedEvent` (non-evidence) records that the API served a selection or a page of
  recommendations. It doubles as impression logging, and applying it re-keys the strategy RNG
  deterministically so that replaying the full log reproduces the live state bit-for-bit.

:data:`InteractionEvent` is the union of all of them (everything ``update`` accepts);
:data:`LogEvent` is the same union under the name the persistence layer uses.

Sequence numbers: the API numbers a session's log ``1, 2, 3, ...`` without gaps and applies
every logged event (including ``served`` and ``undo``) to the state in that order, so the
``n``-th event a state has seen is the event with ``seq == n``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import ClassVar

__all__ = [
    "EVENT_KINDS",
    "RECOMMENDATION_SLOTS",
    "BoostFacetEvent",
    "EditEvent",
    "Facet",
    "FacetEditEvent",
    "FeedEvent",
    "FeedVerdict",
    "GridEvent",
    "InteractionEvent",
    "InteractionMode",
    "LogEvent",
    "MuteFacetEvent",
    "PairEvent",
    "PairOutcome",
    "RemoveItemEvent",
    "Scored",
    "SelectedItem",
    "Selection",
    "SelectionSlot",
    "ServedCall",
    "ServedEvent",
    "SetExplorationEvent",
    "SwipeEvent",
    "SwipeVerdict",
    "TasteProfile",
    "UndoEvent",
    "UnmuteFacetEvent",
    "UserInteraction",
    "event_item_ids",
    "is_edit",
    "is_evidence",
    "is_facet_edit",
]


class InteractionMode(StrEnum):
    """The UI surface a selection is made for."""

    SWIPE = "swipe"
    PAIR = "pair"
    GRID = "grid"
    FEED = "feed"


class SelectionSlot(StrEnum):
    """Why an item occupies its slot (mirrors the OpenAPI ``SelectionSlot`` enum).

    * ``coverage``: diverse onboarding pick (k-medoids coverage set).
    * ``uncertainty``: active-learning pick (e.g. the max-EIG pair).
    * ``exploit``: the strategy's current best guess.
    * ``explore``: a deliberate exploration slot (the UI's subtle "wildcard" tag).

    Recommendations (:class:`Scored`) only use ``exploit`` and ``explore``.
    """

    COVERAGE = "coverage"
    UNCERTAINTY = "uncertainty"
    EXPLOIT = "exploit"
    EXPLORE = "explore"


RECOMMENDATION_SLOTS: frozenset[SelectionSlot] = frozenset(
    {SelectionSlot.EXPLOIT, SelectionSlot.EXPLORE}
)
"""Slots allowed on a :class:`Scored` recommendation."""


class SwipeVerdict(StrEnum):
    """Outcome of a single-card swipe. ``skip`` means "not sure"."""

    LIKE = "like"
    DISLIKE = "dislike"
    SKIP = "skip"


class PairOutcome(StrEnum):
    """Outcome of a pairwise comparison."""

    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"
    NEITHER = "neither"


class FeedVerdict(StrEnum):
    """Feedback on a recommended item. ``save`` is a strong like."""

    LIKE = "like"
    DISLIKE = "dislike"
    SAVE = "save"


class ServedCall(StrEnum):
    """Which strategy call produced a :class:`ServedEvent`."""

    SELECT_NEXT = "select_next"
    RECOMMEND = "recommend"


def _check_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")


def _check_dwell(dwell_ms: int | None) -> None:
    if dwell_ms is None:
        return
    if isinstance(dwell_ms, bool) or not isinstance(dwell_ms, int) or dwell_ms < 0:
        raise ValueError(f"dwell_ms must be a non-negative int or None, got {dwell_ms!r}")


def _check_unique(name: str, ids: tuple[str, ...]) -> None:
    for item_id in ids:
        _check_id(name, item_id)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} must not contain duplicates")


# --------------------------------------------------------------------------------------------
# Interaction events
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SwipeEvent:
    """A like / dislike / skip on one item.

    Args:
        item_id: Catalog id of the swiped item.
        verdict: The swipe outcome.
        dwell_ms: Optional time the card was on screen before the swipe, in milliseconds.
    """

    kind: ClassVar[str] = "swipe"
    item_id: str
    verdict: SwipeVerdict
    dwell_ms: int | None = None

    def __post_init__(self) -> None:
        _check_id("item_id", self.item_id)
        object.__setattr__(self, "verdict", SwipeVerdict(self.verdict))
        _check_dwell(self.dwell_ms)


@dataclass(frozen=True, slots=True)
class PairEvent:
    """A pairwise choice between ``left_id`` and ``right_id``.

    Args:
        left_id: Item shown on the left.
        right_id: Item shown on the right (must differ from ``left_id``).
        outcome: ``left`` / ``right`` (strict preference), ``both`` or ``neither``.
        dwell_ms: Optional decision time in milliseconds.
    """

    kind: ClassVar[str] = "pair"
    left_id: str
    right_id: str
    outcome: PairOutcome
    dwell_ms: int | None = None

    def __post_init__(self) -> None:
        _check_id("left_id", self.left_id)
        _check_id("right_id", self.right_id)
        if self.left_id == self.right_id:
            raise ValueError("left_id and right_id must differ")
        object.__setattr__(self, "outcome", PairOutcome(self.outcome))
        _check_dwell(self.dwell_ms)


@dataclass(frozen=True, slots=True)
class GridEvent:
    """A "pick any you love" grid submission.

    Args:
        shown_ids: Every item shown in the grid, in display order (unique, non-empty).
        picked_ids: The subset the user picked (may be empty: "none of these").
        dwell_ms: Optional time spent on the grid in milliseconds.
    """

    kind: ClassVar[str] = "grid"
    shown_ids: tuple[str, ...]
    picked_ids: tuple[str, ...]
    dwell_ms: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shown_ids", tuple(self.shown_ids))
        object.__setattr__(self, "picked_ids", tuple(self.picked_ids))
        if not self.shown_ids:
            raise ValueError("shown_ids must not be empty")
        _check_unique("shown_ids", self.shown_ids)
        _check_unique("picked_ids", self.picked_ids)
        if not set(self.picked_ids) <= set(self.shown_ids):
            raise ValueError("picked_ids must be a subset of shown_ids")
        _check_dwell(self.dwell_ms)


@dataclass(frozen=True, slots=True)
class FeedEvent:
    """Feedback on a recommended item in the endless feed.

    Args:
        item_id: Catalog id of the recommended item.
        verdict: ``like`` / ``dislike`` / ``save``.
        dwell_ms: Optional dwell time in milliseconds.
    """

    kind: ClassVar[str] = "feed"
    item_id: str
    verdict: FeedVerdict
    dwell_ms: int | None = None

    def __post_init__(self) -> None:
        _check_id("item_id", self.item_id)
        object.__setattr__(self, "verdict", FeedVerdict(self.verdict))
        _check_dwell(self.dwell_ms)


@dataclass(frozen=True, slots=True)
class RemoveItemEvent:
    """Profile edit: remove an item's evidence from the profile and never show it again."""

    kind: ClassVar[str] = "remove_item"
    item_id: str

    def __post_init__(self) -> None:
        _check_id("item_id", self.item_id)


@dataclass(frozen=True, slots=True)
class MuteFacetEvent:
    """Profile edit: stop recommending from a facet.

    Reversed by :class:`UnmuteFacetEvent` or by an :class:`UndoEvent` targeting this edit.
    Muting keeps the facet's boost. A facet id the strategy does not know is a no-op (facet ids
    are strategy-specific; see the protocol contract).
    """

    kind: ClassVar[str] = "mute_facet"
    facet_id: str

    def __post_init__(self) -> None:
        _check_id("facet_id", self.facet_id)


@dataclass(frozen=True, slots=True)
class UnmuteFacetEvent:
    """Profile edit: resume recommending from a muted facet (no-op if not muted or unknown)."""

    kind: ClassVar[str] = "unmute_facet"
    facet_id: str

    def __post_init__(self) -> None:
        _check_id("facet_id", self.facet_id)


@dataclass(frozen=True, slots=True)
class BoostFacetEvent:
    """Profile edit: multiply a facet's boost by ``factor`` (> 0, finite; unknown facet = no-op).

    Boosting never unmutes: use :class:`UnmuteFacetEvent` for that.
    """

    kind: ClassVar[str] = "boost_facet"
    facet_id: str
    factor: float

    def __post_init__(self) -> None:
        _check_id("facet_id", self.facet_id)
        if isinstance(self.factor, bool) or not isinstance(self.factor, int | float):
            raise ValueError(f"factor must be a number, got {self.factor!r}")
        if not math.isfinite(self.factor) or self.factor <= 0.0:
            raise ValueError(f"factor must be finite and > 0, got {self.factor!r}")
        object.__setattr__(self, "factor", float(self.factor))


@dataclass(frozen=True, slots=True)
class SetExplorationEvent:
    """Profile edit: set the exploration <-> precision slider (0 = precise, 1 = exploratory)."""

    kind: ClassVar[str] = "set_exploration"
    value: float

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, int | float):
            raise ValueError(f"value must be a number, got {self.value!r}")
        if not 0.0 <= self.value <= 1.0:  # also rejects NaN
            raise ValueError(f"value must be in [0, 1], got {self.value!r}")
        object.__setattr__(self, "value", float(self.value))


@dataclass(frozen=True, slots=True)
class UndoEvent:
    """Retract the session's earlier evidence or edit event with sequence number ``target_seq``.

    Applied with ``Strategy.update`` like any other event: the state keeps the observation list
    (:attr:`~tastegraph_ml.ledger.InteractionLedger.history`) and rebuilds its derived evidence
    from it without the target. Undoing a ``remove_item`` restores the item; undoing a
    ``mute_facet`` unmutes; undoing a swipe drops its evidence and makes the card eligible
    again. Invalid targets (later than the undo, a ``served`` or ``undo`` event, already
    undone) raise :class:`~tastegraph_ml.errors.InvalidUndoError`; the API validates before it
    appends the row, so a stored log never contains an invalid undo. Redo = send the original
    event again.

    Args:
        target_seq: 1-based ``events.seq`` of the event to retract.
    """

    kind: ClassVar[str] = "undo"
    target_seq: int

    def __post_init__(self) -> None:
        if isinstance(self.target_seq, bool) or not isinstance(self.target_seq, int):
            raise ValueError(f"target_seq must be an int, got {self.target_seq!r}")
        if self.target_seq < 1:
            raise ValueError(f"target_seq must be >= 1, got {self.target_seq!r}")


@dataclass(frozen=True, slots=True)
class ServedEvent:
    """Non-evidence event: the API served a selection or a page of recommendations.

    The API appends one whenever it calls ``select_next`` / ``recommend`` and persists the
    result (impression logging for analytics). Applying it with ``update`` never changes the
    evidence; it re-keys the state's RNG to ``RngState.for_served(state.seed, seq)``, a pure
    function of the session seed and the event's ``seq``. Because ``select_next`` /
    ``recommend`` may only change the RNG, the state after "select, then apply ``served``"
    equals the state after "apply ``served``" alone, which is what makes a replay of the full
    log (served events included) reproduce the live state bit-for-bit.

    Args:
        call: ``select_next`` or ``recommend``.
        mode: The interaction mode served (``feed`` for ``recommend``).
        strategy: Name of the strategy that produced the items.
        item_ids: The served ids in display order (pairs flattened ``l0, r0, l1, r1, ...``);
            may be empty when the pool is exhausted. The API appends the event even then
            (it is never skipped), so the persisted state always equals a replay of the log.
        k: The request size: ``k`` for ``select_next`` (pairs in ``pair`` mode), ``n`` for
            ``recommend``.
        diversity: The ``diversity`` argument of ``recommend``; ``None`` for ``select_next``.
    """

    kind: ClassVar[str] = "served"
    call: ServedCall
    mode: InteractionMode
    strategy: str
    item_ids: tuple[str, ...]
    k: int
    diversity: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "call", ServedCall(self.call))
        object.__setattr__(self, "mode", InteractionMode(self.mode))
        object.__setattr__(self, "item_ids", tuple(self.item_ids))
        _check_id("strategy", self.strategy)
        _check_unique("item_ids", self.item_ids)
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 0:
            raise ValueError(f"k must be a non-negative int, got {self.k!r}")
        if self.call is ServedCall.RECOMMEND:
            if self.mode is not InteractionMode.FEED:
                raise ValueError("a recommend served event must have mode 'feed'")
            d = self.diversity
            if isinstance(d, bool) or not isinstance(d, int | float) or not 0.0 <= d <= 1.0:
                raise ValueError(f"diversity must be in [0, 1] for recommend, got {d!r}")
            object.__setattr__(self, "diversity", float(d))
        elif self.diversity is not None:
            raise ValueError("diversity must be None for select_next")
        if self.mode is InteractionMode.PAIR and len(self.item_ids) % 2:
            raise ValueError("a served pair selection must contain an even number of items")


type UserInteraction = SwipeEvent | PairEvent | GridEvent | FeedEvent
"""Events that carry preference evidence (they count towards ``interaction_count``)."""

type EditEvent = (
    RemoveItemEvent | MuteFacetEvent | UnmuteFacetEvent | BoostFacetEvent | SetExplorationEvent
)
"""Profile edits; they change the state but are not preference evidence."""

type FacetEditEvent = MuteFacetEvent | UnmuteFacetEvent | BoostFacetEvent
"""Edits that name a facet id (facet ids are strategy-specific; unknown ids are no-ops)."""

type InteractionEvent = (
    SwipeEvent
    | PairEvent
    | GridEvent
    | FeedEvent
    | RemoveItemEvent
    | MuteFacetEvent
    | UnmuteFacetEvent
    | BoostFacetEvent
    | SetExplorationEvent
    | UndoEvent
    | ServedEvent
)
"""Every event a strategy's ``update`` accepts. Discriminated by the ``kind`` class attribute."""

type LogEvent = InteractionEvent
"""Every event that can appear in a session's append-only log (same union as above)."""

EVENT_KINDS: tuple[str, ...] = (
    "swipe",
    "pair",
    "grid",
    "feed",
    "remove_item",
    "mute_facet",
    "unmute_facet",
    "boost_facet",
    "set_exploration",
    "undo",
    "served",
)
"""Every event ``kind`` in log order of the docs (the OpenAPI ``LogEventKind`` enum and the DB
``events.kind`` CHECK must list exactly these)."""


def is_evidence(event: InteractionEvent) -> bool:
    """Return True if ``event`` is preference evidence (swipe / pair / grid / feed)."""
    return isinstance(event, SwipeEvent | PairEvent | GridEvent | FeedEvent)


def is_edit(event: InteractionEvent) -> bool:
    """Return True if ``event`` is a profile edit (not evidence, ``undo`` or ``served``)."""
    return isinstance(
        event,
        RemoveItemEvent | MuteFacetEvent | UnmuteFacetEvent | BoostFacetEvent | SetExplorationEvent,
    )


def is_facet_edit(event: InteractionEvent) -> bool:
    """Return True if ``event`` names a facet id (mute / unmute / boost)."""
    return isinstance(event, MuteFacetEvent | UnmuteFacetEvent | BoostFacetEvent)


def event_item_ids(event: InteractionEvent) -> tuple[str, ...]:
    """Return every catalog item id referenced by ``event`` (empty for facet / slider / undo)."""
    match event:
        case SwipeEvent(item_id=item_id) | FeedEvent(item_id=item_id):
            return (item_id,)
        case RemoveItemEvent(item_id=item_id):
            return (item_id,)
        case PairEvent(left_id=left, right_id=right):
            return (left, right)
        case GridEvent(shown_ids=shown):
            return shown
        case ServedEvent(item_ids=served):
            return served
        case _:
            return ()


# --------------------------------------------------------------------------------------------
# Strategy outputs
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SelectedItem:
    """One item chosen by ``select_next`` together with a human-readable reason.

    The API maps these fields 1:1 onto the OpenAPI ``SelectedItem`` (``slot`` and ``facet_id``
    are required there; ``tags`` are free-form extras for Lab mode only).

    Args:
        item_id: Catalog id.
        reasoning: Why the strategy chose this item (surfaced in Lab mode), e.g.
            ``"wildcard: exploring unvisited region"``. Must be non-empty.
        slot: Why the item occupies its slot (:class:`SelectionSlot`).
        score: Optional strategy-specific selection score (e.g. expected information gain).
        facet_id: The facet this item was chosen for, if the strategy has facets.
        tags: Optional free-form tags for Lab mode.
    """

    item_id: str
    reasoning: str
    slot: SelectionSlot
    score: float | None = None
    facet_id: str | None = None
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_id("item_id", self.item_id)
        if not isinstance(self.reasoning, str) or not self.reasoning.strip():
            raise ValueError("reasoning must be a non-empty string")
        object.__setattr__(self, "slot", SelectionSlot(self.slot))
        if self.facet_id is not None:
            _check_id("facet_id", self.facet_id)
        if self.score is not None and not math.isfinite(self.score):
            raise ValueError(f"score must be finite or None, got {self.score!r}")
        object.__setattr__(self, "tags", tuple(self.tags))


@dataclass(frozen=True, slots=True)
class Selection:
    """The items to show next for one interaction mode.

    Semantics of ``items`` per mode (``k`` is the argument passed to ``select_next``):

    * ``swipe`` / ``feed``: up to ``k`` cards, in display order (the UI prefetches the tail).
    * ``grid``: up to ``k`` grid cells, in display order.
    * ``pair``: up to ``k`` *pairs*, flattened as ``(left_0, right_0, left_1, right_1, ...)``;
      use :meth:`pairs` to iterate them. ``len(items)`` is therefore always even.

    Fewer than requested items are returned when the candidate pool is exhausted.
    """

    mode: InteractionMode
    strategy: str
    items: tuple[SelectedItem, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", InteractionMode(self.mode))
        object.__setattr__(self, "items", tuple(self.items))
        if self.mode is InteractionMode.PAIR and len(self.items) % 2:
            raise ValueError("a pair selection must contain an even number of items")

    @property
    def item_ids(self) -> tuple[str, ...]:
        """The selected item ids in order."""
        return tuple(item.item_id for item in self.items)

    def pairs(self) -> tuple[tuple[SelectedItem, SelectedItem], ...]:
        """Return ``(left, right)`` tuples for a ``pair`` selection.

        Raises:
            ValueError: If the selection mode is not ``pair``.
        """
        if self.mode is not InteractionMode.PAIR:
            raise ValueError("pairs() is only defined for pair selections")
        it = iter(self.items)
        return tuple(zip(it, it, strict=True))


@dataclass(frozen=True, slots=True)
class Scored:
    """A ranked recommendation.

    Args:
        item_id: Catalog id.
        score: Strategy-specific score; higher is better. Only comparable within one call.
        reasoning: Human-readable explanation ("because you liked these 2 pieces").
        because_item_ids: Liked items that support this recommendation (for thumbnails).
        facet_id: The facet this slot was allocated to, if the strategy has facets.
        tags: Optional free-form tags for Lab mode.
        slot: ``exploit`` (default) or ``explore`` (the UI's "wildcard" tag); mirrors the
            OpenAPI ``ScoredItem.slot``.
    """

    item_id: str
    score: float
    reasoning: str
    because_item_ids: tuple[str, ...] = ()
    facet_id: str | None = None
    tags: tuple[str, ...] = ()
    slot: SelectionSlot = SelectionSlot.EXPLOIT

    def __post_init__(self) -> None:
        _check_id("item_id", self.item_id)
        object.__setattr__(self, "slot", SelectionSlot(self.slot))
        if self.slot not in RECOMMENDATION_SLOTS:
            raise ValueError(f"a recommendation slot must be exploit or explore, got {self.slot}")
        object.__setattr__(self, "because_item_ids", tuple(self.because_item_ids))
        object.__setattr__(self, "tags", tuple(self.tags))
        if not math.isfinite(self.score):
            raise ValueError(f"score must be finite, got {self.score!r}")


@dataclass(frozen=True, slots=True)
class Facet:
    """One mode of the learned taste.

    Args:
        facet_id: Stable id within a session (used by mute/boost edits).
        weight: Share of recommendation slots in [0, 1] before user boosts.
        confidence: Confidence in [0, 1], derived from posterior variance and evidence count.
        supporting_interactions: Number of interactions that provide evidence for this facet.
        representative_item_ids: Items that best represent the facet (for thumbnails).
        muted: True if the user muted the facet.
        boost: Multiplicative user boost (1.0 = none).
        label: Optional zero-shot text label. A *label only* — never used to rank.
    """

    facet_id: str
    weight: float
    confidence: float
    supporting_interactions: int
    representative_item_ids: tuple[str, ...]
    muted: bool = False
    boost: float = 1.0
    label: str | None = None

    def __post_init__(self) -> None:
        _check_id("facet_id", self.facet_id)
        object.__setattr__(self, "representative_item_ids", tuple(self.representative_item_ids))
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError(f"weight must be in [0, 1], got {self.weight!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence!r}")
        if self.supporting_interactions < 0:
            raise ValueError("supporting_interactions must be >= 0")
        if not math.isfinite(self.boost) or self.boost <= 0.0:
            raise ValueError(f"boost must be finite and > 0, got {self.boost!r}")


@dataclass(frozen=True, slots=True)
class TasteProfile:
    """Inspectable, editable summary of a strategy state.

    Args:
        strategy: Name of the strategy that produced the profile.
        facets: Detected facets (may be empty, e.g. for the random baseline).
        liked_item_ids: Items with positive evidence, oldest first.
        disliked_item_ids: Items with negative evidence, oldest first.
        removed_item_ids: Items the user removed from the profile.
        interaction_count: Number of preference interactions (edits excluded).
        exploration: Current exploration slider value in [0, 1].
        notes: Free-form strategy notes shown in Lab mode (e.g. "no facets: random baseline").
    """

    strategy: str
    facets: tuple[Facet, ...]
    liked_item_ids: tuple[str, ...]
    disliked_item_ids: tuple[str, ...]
    removed_item_ids: tuple[str, ...] = ()
    interaction_count: int = 0
    exploration: float = 0.5
    notes: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        for name in (
            "facets",
            "liked_item_ids",
            "disliked_item_ids",
            "removed_item_ids",
            "notes",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.interaction_count < 0:
            raise ValueError("interaction_count must be >= 0")
        if not 0.0 <= self.exploration <= 1.0:
            raise ValueError(f"exploration must be in [0, 1], got {self.exploration!r}")
