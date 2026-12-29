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

DEFAULT_EXPLORATION = 0.5
"""Initial exploration slider value."""

type Comparison = tuple[str, str, PairOutcome]
"""``(left_id, right_id, outcome)`` of one pairwise judgement."""

type Observation = tuple[int, InteractionEvent]
"""``(seq, event)`` of one evidence or edit event in :attr:`InteractionLedger.history`."""


def _add(seq: tuple[str, ...], items: Iterable[str]) -> tuple[str, ...]:
    """Append ``items`` not already present, preserving first-seen order."""
    present = set(seq)
    out = list(seq)
    for item in items:
        if item not in present:
            present.add(item)
            out.append(item)
    return tuple(out)


def _drop(seq: tuple[str, ...], items: Iterable[str]) -> tuple[str, ...]:
    gone = set(items)
    return tuple(i for i in seq if i not in gone)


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

    def _verdict(self, items: Iterable[str], verdict: str) -> InteractionLedger:
        removed = set(self.removed)
        items = [i for i in items if i not in removed]
        liked = _drop(self.liked, items)
        disliked = _drop(self.disliked, items)
        skipped = _drop(self.skipped, items)
        if verdict == "like":
            liked = _add(liked, items)
        elif verdict == "dislike":
            disliked = _add(disliked, items)
        else:
            skipped = _add(skipped, items)
        return replace(self, liked=liked, disliked=disliked, skipped=skipped)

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
        led = self._effect(event)
        return replace(led, event_count=seq, history=(*self.history, (seq, event)))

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
        led = InteractionLedger()
        for _, ev in kept:
            led = led._effect(ev)
        return replace(
            led,
            event_count=seq,
            history=kept,
            undone=tuple(sorted((*self.undone, target))),
        )

    def _effect(  # noqa: PLR0911 (one return per event kind)
        self, event: InteractionEvent
    ) -> InteractionLedger:
        """Apply the derived-field effect of an evidence or edit event (ids already valid)."""
        if is_edit(event):
            return self._apply_edit(event)
        ids = event_item_ids(event)
        led = replace(self, seen=_add(self.seen, ids), interaction_count=self.interaction_count + 1)
        removed = set(self.removed)
        match event:
            case SwipeEvent(item_id=item_id, verdict=verdict):
                return led._verdict([item_id], verdict.value)
            case FeedEvent(item_id=item_id, verdict=verdict):
                if verdict is FeedVerdict.SAVE and item_id not in removed:
                    led = replace(led, saved=_add(led.saved, [item_id]))
                if verdict is FeedVerdict.DISLIKE:
                    led = replace(led, saved=_drop(led.saved, [item_id]))
                    return led._verdict([item_id], "dislike")
                return led._verdict([item_id], "like")
            case PairEvent(left_id=left, right_id=right, outcome=outcome):
                if left in removed or right in removed:
                    return led
                led = replace(led, comparisons=(*led.comparisons, (left, right, outcome)))
                if outcome is PairOutcome.BOTH:
                    return led._verdict([left, right], "like")
                if outcome is PairOutcome.NEITHER:
                    return led._verdict([left, right], "dislike")
                return led
            case GridEvent(picked_ids=picked):
                return led._verdict(picked, "like") if picked else led
        raise TypeError(f"unsupported event {event!r}")  # pragma: no cover

    def _apply_edit(self, event: InteractionEvent) -> InteractionLedger:
        match event:
            case RemoveItemEvent(item_id=item_id):
                gone = [item_id]
                return replace(
                    self,
                    liked=_drop(self.liked, gone),
                    disliked=_drop(self.disliked, gone),
                    skipped=_drop(self.skipped, gone),
                    saved=_drop(self.saved, gone),
                    removed=_add(self.removed, gone),
                    comparisons=tuple(c for c in self.comparisons if item_id not in (c[0], c[1])),
                )
            case SetExplorationEvent(value=value):
                return replace(self, exploration=value)
        return self  # facet edits are handled by the strategy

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
