"""The dict-backed single-pass ledger rebuild (P2-COR-04) against the original tuple version.

``_reference_effect`` / ``_reference_undo`` are a verbatim copy of the Phase 1 tuple-based
implementation (O(h) per event, so an undo cost O(h^2)). The property test asserts that the
current :class:`~tastegraph_ml.ledger.InteractionLedger` gives exactly the same ledger on
random logs that mix every event kind with undos; the timing test bounds the replay cost.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable
from dataclasses import replace

from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import (
    BoostFacetEvent,
    FeedEvent,
    FeedVerdict,
    GridEvent,
    InteractionEvent,
    MuteFacetEvent,
    PairEvent,
    PairOutcome,
    RemoveItemEvent,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
    UndoEvent,
    event_item_ids,
    is_edit,
)

_CAT = synthetic_catalog(n=12, seed=3)
_IDS = _CAT.item_ids


# ------------------------------------------------------------------ reference (Phase 1 code)


def _add(seq: tuple[str, ...], items: Iterable[str]) -> tuple[str, ...]:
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


def _verdict(led: InteractionLedger, items: list[str], verdict: str) -> InteractionLedger:
    removed = set(led.removed)
    items = [i for i in items if i not in removed]
    liked = _drop(led.liked, items)
    disliked = _drop(led.disliked, items)
    skipped = _drop(led.skipped, items)
    if verdict == "like":
        liked = _add(liked, items)
    elif verdict == "dislike":
        disliked = _add(disliked, items)
    else:
        skipped = _add(skipped, items)
    return replace(led, liked=liked, disliked=disliked, skipped=skipped)


def _reference_effect(  # noqa: PLR0911
    self: InteractionLedger, event: InteractionEvent
) -> InteractionLedger:
    if is_edit(event):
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
        return self
    ids = event_item_ids(event)
    led = replace(self, seen=_add(self.seen, ids), interaction_count=self.interaction_count + 1)
    removed = set(self.removed)
    match event:
        case SwipeEvent(item_id=item_id, verdict=verdict):
            return _verdict(led, [item_id], verdict.value)
        case FeedEvent(item_id=item_id, verdict=verdict):
            if verdict is FeedVerdict.SAVE and item_id not in removed:
                led = replace(led, saved=_add(led.saved, [item_id]))
            if verdict is FeedVerdict.DISLIKE:
                led = replace(led, saved=_drop(led.saved, [item_id]))
                return _verdict(led, [item_id], "dislike")
            return _verdict(led, [item_id], "like")
        case PairEvent(left_id=left, right_id=right, outcome=outcome):
            if left in removed or right in removed:
                return led
            led = replace(led, comparisons=(*led.comparisons, (left, right, outcome)))
            if outcome is PairOutcome.BOTH:
                return _verdict(led, [left, right], "like")
            if outcome is PairOutcome.NEITHER:
                return _verdict(led, [left, right], "dislike")
            return led
        case GridEvent(picked_ids=picked):
            return _verdict(led, list(picked), "like") if picked else led
    raise TypeError(event)  # pragma: no cover


def _reference_apply(led: InteractionLedger, event: InteractionEvent) -> InteractionLedger:
    seq = led.event_count + 1
    if isinstance(event, UndoEvent):
        kept = tuple(obs for obs in led.history if obs[0] != event.target_seq)
        out = InteractionLedger()
        for _, ev in kept:
            out = _reference_effect(out, ev)
        return replace(
            out,
            event_count=seq,
            history=kept,
            undone=tuple(sorted((*led.undone, event.target_seq))),
        )
    out = _reference_effect(led, event)
    return replace(out, event_count=seq, history=(*led.history, (seq, event)))


# ------------------------------------------------------------------------------- strategies

_item = st.sampled_from(_IDS[:6])  # a small pool, so items recur


@st.composite
def _event(draw: st.DrawFn) -> InteractionEvent:  # noqa: PLR0911
    kind = draw(st.integers(0, 7))
    if kind == 0:
        return SwipeEvent(item_id=draw(_item), verdict=draw(st.sampled_from(list(SwipeVerdict))))
    if kind == 1:
        return FeedEvent(item_id=draw(_item), verdict=draw(st.sampled_from(list(FeedVerdict))))
    if kind == 2:
        a, b = draw(st.lists(_item, min_size=2, max_size=2, unique=True))
        return PairEvent(left_id=a, right_id=b, outcome=draw(st.sampled_from(list(PairOutcome))))
    if kind == 3:
        shown = draw(st.lists(_item, min_size=1, max_size=6, unique=True))
        picked = draw(st.lists(st.sampled_from(shown), unique=True, max_size=len(shown)))
        return GridEvent(shown_ids=tuple(shown), picked_ids=tuple(picked))
    if kind == 4:
        return RemoveItemEvent(item_id=draw(_item))
    if kind == 5:
        return SetExplorationEvent(value=draw(st.floats(0.0, 1.0)))
    if kind == 6:
        return MuteFacetEvent(facet_id="f00000000")
    return BoostFacetEvent(facet_id="f00000000", factor=2.0)


@settings(max_examples=400, deadline=None)
@given(
    events=st.lists(_event(), min_size=1, max_size=30),
    undo_picks=st.lists(st.integers(0, 10_000), max_size=10),
    undo_at=st.lists(st.integers(0, 30), max_size=10),
)
def test_rebuild_matches_the_tuple_reference(
    events: list[InteractionEvent], undo_picks: list[int], undo_at: list[int]
) -> None:
    """Same ledger (every field, order included) as the Phase 1 implementation."""
    cat: CatalogView = _CAT
    new = InteractionLedger()
    ref = InteractionLedger()
    undos = dict(zip(undo_at, undo_picks, strict=False))
    for t, ev in enumerate(events):
        new = new.apply(ev, cat)
        ref = _reference_apply(ref, ev)
        assert new == ref
        if t in undos and new.history:
            target = new.history[undos[t] % len(new.history)][0]
            undo = UndoEvent(target_seq=target)
            new = new.apply(undo, cat)
            ref = _reference_apply(ref, undo)
            assert new == ref


def test_undo_heavy_replay_is_linear() -> None:
    """1,000 likes then 1,000 undos replay in well under a second (was ~O(h^3), many seconds)."""
    cat = synthetic_catalog(n=1200, dim=16, seed=1)
    led = InteractionLedger()
    start = time.process_time()
    for i in range(1000):
        led = led.apply(SwipeEvent(item_id=cat.item_ids[i], verdict=SwipeVerdict.LIKE), cat)
    for seq in range(1000, 0, -1):
        led = led.apply(UndoEvent(target_seq=seq), cat)
    elapsed = time.process_time() - start
    assert led.liked == ()
    assert led.history == ()
    assert led.event_count == 2000
    # 1 s untraced (measured ~0.5 s); line tracing (coverage) slows the loop ~4x. The Phase 1
    # implementation needed ~10 s untraced for this log, so either bound separates them.
    budget = 1.0 if sys.gettrace() is None and "coverage" not in sys.modules else 4.0
    assert elapsed < budget, f"replay took {elapsed:.2f} s of CPU (budget {budget} s)"


def test_order_rules_match_the_reference() -> None:
    """Re-liking moves an item to the end; re-saving keeps its place; undo rebuilds both."""
    a, b, c = _IDS[:3]
    log: list[InteractionEvent] = [
        SwipeEvent(item_id=a, verdict=SwipeVerdict.LIKE),
        SwipeEvent(item_id=b, verdict=SwipeVerdict.LIKE),
        SwipeEvent(item_id=a, verdict=SwipeVerdict.LIKE),
        FeedEvent(item_id=a, verdict=FeedVerdict.SAVE),
        FeedEvent(item_id=b, verdict=FeedVerdict.SAVE),
        FeedEvent(item_id=a, verdict=FeedVerdict.SAVE),
        PairEvent(left_id=a, right_id=c, outcome=PairOutcome.NEITHER),
        RemoveItemEvent(item_id=b),
        UndoEvent(target_seq=7),
        UndoEvent(target_seq=8),
    ]
    new, ref = InteractionLedger(), InteractionLedger()
    for ev in log:
        new, ref = new.apply(ev, _CAT), _reference_apply(ref, ev)
        assert new == ref
    assert new.liked == (b, a)
    assert new.saved == (a, b)
