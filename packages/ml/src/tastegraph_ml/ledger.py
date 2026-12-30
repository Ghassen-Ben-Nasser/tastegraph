"""``InteractionLedger``: the strategy-independent record of what a user has seen and said.

Every strategy embeds a ledger in its state so that "seen", "liked", "removed" and the
exploration slider mean the same thing everywhere (the API, the profile page and the eval
harness rely on that). Strategy-specific evidence (posteriors, facets) lives next to it.

Event semantics (kept consistent with ADR-0004):

==================  =========================================================================
Event               Ledger effect
==================  =========================================================================
swipe like          ``liked`` (latest verdict on an item wins: it leaves disliked/skipped)
swipe dislike       ``disliked``
swipe skip          ``skipped`` — no preference evidence, but never re-shown
pair left/right     recorded in ``comparisons`` only (a relative judgement is not a "like")
pair both           both items ``liked`` (weak positive unaries) + ``comparisons``
pair neither        both items ``disliked`` (weak negative unaries) + ``comparisons``
grid                picked -> ``liked``; unpicked are only ``seen``
feed like / save    ``liked`` (``save`` also -> ``saved``)
feed dislike        ``disliked``
remove_item         ``removed``; the item's evidence and comparisons are dropped
set_exploration     ``exploration`` = value
mute/unmute/boost   kept in ``history`` only (facets belong to the strategy)
undo(target_seq)    ``target_seq`` leaves ``history``; every derived field is rebuilt from the
                    remaining history (the observation list), so the result is exactly the
                    ledger the session would have without the target event
served              no evidence; only ``event_count`` advances (the strategy re-keys its RNG)
==================  =========================================================================

Every logged event, of any kind, advances ``event_count`` by one: the ledger therefore knows
the ``seq`` of each event (the API numbers logs 1, 2, 3, ... and applies them in order).
``history`` holds the ``(seq, event)`` of every evidence and edit event that is not undone;
``undo`` and ``served`` are never in it, so they cannot be undone.

Every item referenced by a preference event becomes ``seen``. Evidence on an already removed
item is ignored (the item stays removed). ``interaction_count`` counts preference events only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import InvalidUndoError, SerializationError
from tastegraph_ml.serialization import JSONValue, event_from_dict, event_to_dict, require_keys
from tastegraph_ml.types import (
    FeedEvent,
    FeedVerdict,
    GridEvent,
    InteractionEvent,
    PairEvent,
    PairOutcome,
    RemoveItemEvent,
    ServedEvent,
    SetExplorationEvent,
    SwipeEvent,
    UndoEvent,
    event_item_ids,
    is_edit,
)

__all__ = ["DEFAULT_EXPLORATION", "Comparison", "InteractionLedger", "Observation"]

DEFAULT_EXPLORATION = 0.3
"""Initial exploration slider value (the slider position before any ``set_exploration``).

0.3 since 2026-12-30 (was 0.5): chosen by the rule pre-registered in the ADR-0007 amendment of
that date, on the tuning split only (``make eval-tuning``, run key ``51ee172b21c5``). 0.3 was the
only candidate that beat 0.5 on G2 NDCG@24 for both ``bayes_bt`` and ``hybrid`` while keeping
multi-modal facet recovery and at least 90% of the list diversity (ILD@24); 0.1 lost more than
10% of the diversity. See ``docs/DECISIONS_LOG.md``.
"""

type Comparison = tuple[str, str, PairOutcome]
"""``(left_id, right_id, outcome)`` of one pairwise judgement."""

type Observation = tuple[int, InteractionEvent]
"""``(seq, event)`` of one evidence or edit event in :attr:`InteractionLedger.history`."""


class _Builder:
    """Mutable, dict-backed copy of a ledger's derived fields (one replay pass).

    Ordered dicts (``dict[str, None]``) give O(1) membership, append and removal while keeping
    insertion order, so rebuilding the derived fields from ``h`` history events costs O(h)
    instead of the O(h^2) of repeated tuple scans. The effect of each event is exactly the one
    documented in the module table (and bit-identical to the tuple-based reference kept in the
    tests).
    """

    __slots__ = (
        "comparisons",
        "disliked",
        "exploration",
        "interaction_count",
        "liked",
        "removed",
        "saved",
        "seen",
        "skipped",
    )

    def __init__(self, led: InteractionLedger | None = None) -> None:
        src = led if led is not None else InteractionLedger()
        self.liked: dict[str, None] = dict.fromkeys(src.liked)
        self.disliked: dict[str, None] = dict.fromkeys(src.disliked)
        self.skipped: dict[str, None] = dict.fromkeys(src.skipped)
        self.saved: dict[str, None] = dict.fromkeys(src.saved)
        self.removed: dict[str, None] = dict.fromkeys(src.removed)
        self.seen: dict[str, None] = dict.fromkeys(src.seen)
        self.comparisons: list[Comparison] = list(src.comparisons)
        self.interaction_count = src.interaction_count
        self.exploration = src.exploration

    def _verdict(self, items: Iterable[str], verdict: str) -> None:
        kept = [i for i in items if i not in self.removed]
        for i in kept:
            self.liked.pop(i, None)
            self.disliked.pop(i, None)
            self.skipped.pop(i, None)
        target = {"like": self.liked, "dislike": self.disliked}.get(verdict, self.skipped)
        for i in kept:
            target.setdefault(i, None)

    def effect(self, event: InteractionEvent) -> None:  # noqa: PLR0912 (one branch per kind)
        """Apply the derived-field effect of an evidence or edit event (ids already valid)."""
        if is_edit(event):
            self._edit(event)
            return
        for i in event_item_ids(event):
            self.seen.setdefault(i, None)
        self.interaction_count += 1
        match event:
            case SwipeEvent(item_id=item_id, verdict=verdict):
                self._verdict([item_id], verdict.value)
            case FeedEvent(item_id=item_id, verdict=verdict):
                if verdict is FeedVerdict.SAVE and item_id not in self.removed:
                    self.saved.setdefault(item_id, None)
                if verdict is FeedVerdict.DISLIKE:
                    self.saved.pop(item_id, None)
                    self._verdict([item_id], "dislike")
                else:
                    self._verdict([item_id], "like")
            case PairEvent(left_id=left, right_id=right, outcome=outcome):
                if left in self.removed or right in self.removed:
                    return
                self.comparisons.append((left, right, outcome))
                if outcome is PairOutcome.BOTH:
                    self._verdict([left, right], "like")
                elif outcome is PairOutcome.NEITHER:
                    self._verdict([left, right], "dislike")
            case GridEvent(picked_ids=picked):
                if picked:
                    self._verdict(picked, "like")
            case _:  # pragma: no cover (event kinds are closed)
                raise TypeError(f"unsupported event {event!r}")

    def _edit(self, event: InteractionEvent) -> None:
        match event:
            case RemoveItemEvent(item_id=item_id):
                for d in (self.liked, self.disliked, self.skipped, self.saved):
                    d.pop(item_id, None)
                self.removed.setdefault(item_id, None)
                self.comparisons = [c for c in self.comparisons if item_id not in (c[0], c[1])]
            case SetExplorationEvent(value=value):
                self.exploration = value
            case _:
                pass  # facet edits are handled by the strategy

    def freeze(self, base: InteractionLedger) -> InteractionLedger:
        """``base`` with every derived field replaced by this builder's."""
        return replace(
            base,
            liked=tuple(self.liked),
            disliked=tuple(self.disliked),
            skipped=tuple(self.skipped),
            saved=tuple(self.saved),
            removed=tuple(self.removed),
            seen=tuple(self.seen),
            comparisons=tuple(self.comparisons),
            interaction_count=self.interaction_count,
            exploration=self.exploration,
        )


@dataclass(frozen=True, slots=True)
class InteractionLedger:
    """Immutable record of a session's interactions.

    ``liked`` / ``disliked`` / ``skipped`` / ``saved`` are ordered by the *most recent* evidence
    on each item (re-liking an item moves it to the end); ``seen`` and ``removed`` keep
    first-occurrence order; ``comparisons`` is chronological. ``history`` is the observation
    list (evidence and edits, not undone, in seq order); ``undone`` lists retracted seqs.
    """

    liked: tuple[str, ...] = ()
    disliked: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    saved: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    seen: tuple[str, ...] = ()
    comparisons: tuple[Comparison, ...] = ()
    interaction_count: int = 0
    exploration: float = DEFAULT_EXPLORATION
    event_count: int = 0
    history: tuple[Observation, ...] = ()
    undone: tuple[int, ...] = ()

    @property
    def excluded(self) -> frozenset[str]:
        """Items that must not be shown again by ``select_next`` (seen or removed)."""
        return frozenset(self.seen) | frozenset(self.removed)

    def apply(self, event: InteractionEvent, catalog: CatalogView) -> InteractionLedger:
        """Return the ledger after ``event``, which gets ``seq = event_count + 1``.

        Raises:
            UnknownItemError: If the event references an item id not in ``catalog``.
            InvalidUndoError: If an ``undo`` targets a seq that is not in ``history`` (later
                than the undo, a ``served`` / ``undo`` event, already undone or never logged).
        """
        seq = self.event_count + 1
        for item_id in event_item_ids(event):
            catalog.index_of(item_id)  # validates
        if isinstance(event, ServedEvent):
            return replace(self, event_count=seq)
        if isinstance(event, UndoEvent):
            return self._undo(event.target_seq, seq)
        builder = _Builder(self)
        builder.effect(event)
        return replace(builder.freeze(self), event_count=seq, history=(*self.history, (seq, event)))

    def _undo(self, target: int, seq: int) -> InteractionLedger:
        if all(s != target for s, _ in self.history):
            if target in self.undone:
                reason = "is already undone"
            elif target >= seq:
                reason = "is not an earlier event"
            else:
                reason = "is not an evidence or edit event (served / undo cannot be undone)"
            raise InvalidUndoError(f"undo at seq {seq}: seq {target} {reason}")
        kept = tuple(obs for obs in self.history if obs[0] != target)
        builder = _Builder()
        for _, ev in kept:
            builder.effect(ev)
        return replace(
            builder.freeze(InteractionLedger()),
            event_count=seq,
            history=kept,
            undone=tuple(sorted((*self.undone, target))),
        )

    # ---------------------------------------------------------------------------- serialization

    def to_dict(self) -> dict[str, JSONValue]:
        """Encode as a JSON-compatible dict."""
        return {
            "liked": list(self.liked),
            "disliked": list(self.disliked),
            "skipped": list(self.skipped),
            "saved": list(self.saved),
            "removed": list(self.removed),
            "seen": list(self.seen),
            "comparisons": [[a, b, o.value] for a, b, o in self.comparisons],
            "interaction_count": self.interaction_count,
            "exploration": self.exploration,
            "event_count": self.event_count,
            "history": [[seq, event_to_dict(ev)] for seq, ev in self.history],
            "undone": list(self.undone),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InteractionLedger:
        """Decode :meth:`to_dict` output.

        Raises:
            SerializationError: On malformed input.
        """
        names = ("liked", "disliked", "skipped", "saved", "removed", "seen")
        require_keys(
            data,
            {
                *names,
                "comparisons",
                "interaction_count",
                "exploration",
                "event_count",
                "history",
                "undone",
            },
            what="ledger",
        )
        lists: dict[str, tuple[str, ...]] = {}
        for name in names:
            value = data[name]
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise SerializationError(f"ledger.{name}: expected a list of strings")
            lists[name] = tuple(value)
        comps: list[Comparison] = []
        raw = data["comparisons"]
        if not isinstance(raw, list):
            raise SerializationError("ledger.comparisons: expected a list")
        for c in raw:
            if not isinstance(c, list) or len(c) != 3 or not all(isinstance(x, str) for x in c):
                raise SerializationError("ledger.comparisons: expected [left, right, outcome]")
            comps.append((c[0], c[1], PairOutcome(c[2])))
        count = data["interaction_count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise SerializationError("ledger.interaction_count: expected a non-negative int")
        exploration = data["exploration"]
        if isinstance(exploration, bool) or not isinstance(exploration, int | float):
            raise SerializationError("ledger.exploration: expected a number")
        if not 0.0 <= exploration <= 1.0:
            raise SerializationError("ledger.exploration: must be in [0, 1]")
        event_count = data["event_count"]
        if isinstance(event_count, bool) or not isinstance(event_count, int) or event_count < 0:
            raise SerializationError("ledger.event_count: expected a non-negative int")
        history = _decode_history(data["history"], event_count)
        undone = data["undone"]
        if not isinstance(undone, list) or not all(
            isinstance(u, int) and not isinstance(u, bool) and 1 <= u <= event_count for u in undone
        ):
            raise SerializationError("ledger.undone: expected a list of seqs in [1, event_count]")
        return cls(
            liked=lists["liked"],
            disliked=lists["disliked"],
            skipped=lists["skipped"],
            saved=lists["saved"],
            removed=lists["removed"],
            seen=lists["seen"],
            comparisons=tuple(comps),
            interaction_count=count,
            exploration=float(exploration),
            event_count=event_count,
            history=history,
            undone=tuple(undone),
        )


def _decode_history(raw: object, event_count: int) -> tuple[Observation, ...]:
    if not isinstance(raw, list):
        raise SerializationError("ledger.history: expected a list")
    out: list[Observation] = []
    last = 0
    for row in raw:
        if not isinstance(row, list) or len(row) != 2:
            raise SerializationError("ledger.history: expected [seq, event] rows")
        seq, ev = row
        if isinstance(seq, bool) or not isinstance(seq, int) or not last < seq <= event_count:
            raise SerializationError("ledger.history: seqs must increase within [1, event_count]")
        last = seq
        event = event_from_dict(ev)
        if isinstance(event, UndoEvent | ServedEvent):
            raise SerializationError("ledger.history: undo / served events are not observations")
        out.append((seq, event))
    return tuple(out)
