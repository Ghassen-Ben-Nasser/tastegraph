"""What the API actually shows: the selection / recommendation page builders.

Every selection and recommendation page the API serves, and every Lab comparison entry, goes
through this module, so the same rules apply everywhere (the Lab's active entry equals
``GET .../recommendations``, review COR-03):

* **Inactive items are never served** (review COR-02). The catalog view keeps items the
  pipeline deactivated, so logs that reference them still replay; they are dropped from every
  strategy output here.
* **Family cap** on recommendation pages (review UX4-01): at most :data:`FAMILY_CAP` items of
  one product family (:func:`tastegraph_api.catalog_store.family_key`) per
  :data:`FAMILY_WINDOW` ranks. The near-identical variants a strategy cannot tell apart in
  embedding space (70 "12-inch Wall Clock" listings) no longer fill a page.
* **Category coverage** on recommendation pages (Phase 5 re-review UX4-04, N1): when the user's
  likes span two or more categories (each with a weight of at least :data:`MIN_GROUP_WEIGHT`,
  see :func:`liked_groups`), every block of :data:`COVERAGE_WINDOW` ranks is shared across
  those categories in proportion to their weight, and no category holds more than
  :data:`CATEGORY_CAP` of a block. A user who liked lamps *and* rugs gets both on the first
  screen, and passing a run of recommended chairs lowers only the chairs' share instead of
  emptying the other liked categories.
* **Facet edits on top of coverage** (Phase 5 verification P5V-01). Without this,
  per-category quotas fixed each liked category's slots. A boosted facet that lines up with a
  category could not grow, and a muted facet's category was refilled from items outside the
  facet. Now (:func:`facet_boosts`):

  - **Boost.** Each liked category's weight and per-block cap are scaled by the mean boost of
    the facets behind its best-ranked items (:func:`_boosted`). A boosted look gets more of
    every block, up to a whole block, while the other liked categories keep at least one slot.
  - **Mute.** While any facet is muted, coverage is off. The page is the strategy's own
    ranking, which already leaves the muted facet out, so no category is guaranteed slots on
    the muted facet's behalf.
  - Unmuting, undoing the edits, or boosting every facet alike brings back plain coverage.

The family cap and the inactive mask only *drop* items from a strategy's output, in rank order.
When something was dropped the strategy is asked again for a longer list (at most
:data:`MAX_REFILLS` times, never more than the catalog) and the page is back-filled from its
next-ranked items. With nothing to drop and coverage inactive (likes in at most one category,
or a muted facet), the strategy is called exactly once with the requested size, so such
a session behaves exactly as before (and as the evaluation harness, which calls the strategies
directly; the offline metrics are measured before these page rules, ADR-0007 Phase 5 re-review
note). With coverage
active the strategy is asked once for :data:`COVERAGE_DEPTH` items and the page is chosen from
that list: every served item keeps the strategy's own score and reasoning, and items keep the
strategy's relative order inside each block.

Only the frozen public ``Strategy`` protocol is used: ``select_next`` / ``recommend`` may only
change the RNG and a ``served`` event re-keys it (ADR-0005), so the served row records what was
shown (the filtered ids) and replay stays exact.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from tastegraph_api.catalog_store import LoadedCatalog
from tastegraph_ml import (
    InteractionMode,
    Scored,
    SelectedItem,
    Selection,
    Served,
    ServedCall,
    ServedEvent,
    Strategy,
    StrategyState,
)
from tastegraph_ml.ledger import InteractionLedger
from tastegraph_ml.types import (
    BoostFacetEvent,
    FeedEvent,
    FeedVerdict,
    GridEvent,
    MuteFacetEvent,
    PairEvent,
    PairOutcome,
    SwipeEvent,
    SwipeVerdict,
    event_item_ids,
)

__all__ = [
    "CATEGORY_CAP",
    "COVERAGE_DEPTH",
    "COVERAGE_WINDOW",
    "FAMILY_CAP",
    "FAMILY_WINDOW",
    "MAX_REFILLS",
    "MIN_GROUP_WEIGHT",
    "PASS_WEIGHT",
    "POSITIVE_REACTIONS",
    "coverage_quotas",
    "facet_boosts",
    "facet_edits_in_effect",
    "liked_groups",
    "reactions_of",
    "recommend_page",
    "select_page",
    "serve_page",
    "serve_select",
]

FAMILY_CAP = 2
"""Items of one product family allowed per :data:`FAMILY_WINDOW` ranks."""
FAMILY_WINDOW = 24
"""The cap is cumulative: ranks ``1..24`` hold at most 2 of a family, ``1..48`` at most 4."""
MAX_REFILLS = 3
"""Extra, longer strategy calls when filtering left a page short."""
COVERAGE_WINDOW = 12
"""Ranks per coverage block: the first screen of the recommendations grid."""
CATEGORY_CAP = 6
"""With coverage active, at most this many items of one category per block."""
MIN_GROUP_WEIGHT = 2.0
"""A liked category takes part in coverage from this weight on (two likes, :func:`liked_groups`)."""
PASS_WEIGHT = 0.5
"""What a pass (dislike) on an item of a category subtracts from that category's weight."""
COVERAGE_DEPTH = 240
"""How deep the strategy's ranking is read when coverage is active."""
POSITIVE_REACTIONS = frozenset({"liked", "saved", "pair_won", "grid_picked"})
"""``ItemReaction.reaction`` values that count as a like."""


def _reaction(event: Any, item_id: str) -> str | None:  # noqa: PLR0911 (one per outcome)
    """The ``ItemReaction.reaction`` an evidence event expresses about ``item_id``."""
    match event:
        case SwipeEvent(verdict=verdict):
            if verdict is SwipeVerdict.LIKE:
                return "liked"
            return "disliked" if verdict is SwipeVerdict.DISLIKE else None
        case FeedEvent(verdict=verdict):
            if verdict is FeedVerdict.SAVE:
                return "saved"
            return "liked" if verdict is FeedVerdict.LIKE else "disliked"
        case PairEvent(left_id=left, outcome=outcome):
            if outcome is PairOutcome.BOTH:
                return "liked"
            if outcome is PairOutcome.NEITHER:
                return "disliked"
            won = (outcome is PairOutcome.LEFT) == (item_id == left)
            return "pair_won" if won else "pair_lost"
        case GridEvent(picked_ids=picked):
            return "grid_picked" if item_id in picked else "grid_passed"
    return None


def reactions_of(state: StrategyState) -> dict[str, tuple[str, int]] | None:
    """``item_id -> (reaction, seq)`` from the state's observation list (latest event wins).

    Uses the strategy-independent :class:`~tastegraph_ml.ledger.InteractionLedger` every
    built-in state embeds (``state.ledger``): undone events are already gone from its history,
    removed items are left out, skips carry no reaction. Ordered by the latest seq. Returns None
    for a state without a ledger.
    """
    ledger = getattr(state, "ledger", None)
    if not isinstance(ledger, InteractionLedger):
        return None
    removed = set(ledger.removed)
    latest: dict[str, tuple[str, int]] = {}
    for seq, event in ledger.history:
        for item_id in event_item_ids(event):
            if item_id in removed:
                continue
            reaction = _reaction(event, item_id)
            if reaction is None:
                latest.pop(item_id, None)
            else:
                latest.pop(item_id, None)
                latest[item_id] = (reaction, seq)
    return latest


def liked_groups(state: StrategyState, cat: LoadedCatalog) -> dict[str, float]:
    """``category -> weight`` of the categories that take part in coverage.

    A category's weight is its number of positive reactions (:data:`POSITIVE_REACTIONS`,
    latest reaction per item, undone and removed items left out) minus :data:`PASS_WEIGHT` per
    pass on an item of that category. Categories below :data:`MIN_GROUP_WEIGHT` are left out.
    Empty unless at least two categories qualify (then coverage is inactive).
    """
    reactions = reactions_of(state)
    if not reactions:
        return {}
    view = cat.view
    weights: dict[str, float] = {}
    for item_id, (reaction, _) in reactions.items():
        if item_id not in view:
            continue
        if reaction in POSITIVE_REACTIONS:
            delta = 1.0
        elif reaction == "disliked":
            delta = -PASS_WEIGHT
        else:
            continue
        category = view.categories[view.index_of(item_id)]
        weights[category] = weights.get(category, 0.0) + delta
    groups = {c: w for c, w in weights.items() if w >= MIN_GROUP_WEIGHT}
    return groups if len(groups) >= 2 else {}


def facet_boosts[S: StrategyState](strategy: Strategy[S], state: S) -> dict[str, float] | None:
    """The facet edits in effect, as coverage needs them.

    ``{}`` when no edit changes the facet mix (no mute / boost in the log, or every unmuted
    facet carries the same boost); ``None`` when a facet is muted; otherwise each unmuted
    facet's boost relative to the smallest one (so the least-boosted facets count 1.0).

    Read from the strategy's own ``profile`` (facet ids are strategy-specific; an edit naming an
    unknown facet is a no-op there and here). The profile is only built when the observation
    list holds a mute or boost edit, so sessions without edits pay nothing.
    """
    ledger = getattr(state, "ledger", None)
    if not isinstance(ledger, InteractionLedger) or not any(
        isinstance(event, MuteFacetEvent | BoostFacetEvent) for _, event in ledger.history
    ):
        return {}
    facets = strategy.profile(state).facets
    if any(f.muted for f in facets):
        return None
    if not facets:
        return {}
    low = min(f.boost for f in facets)
    if all(math.isclose(f.boost, low) for f in facets):
        return {}
    return {f.facet_id: f.boost / low for f in facets}


def facet_edits_in_effect[S: StrategyState](strategy: Strategy[S], state: S) -> bool:
    """True while the session's facet edits change the mix of facets the strategy serves: a
    facet is muted, or the unmuted facets do not all carry the same boost (see
    :func:`facet_boosts`)."""
    return facet_boosts(strategy, state) != {}


def coverage_quotas(
    groups: Mapping[str, float], size: int, caps: Mapping[str, int] | None = None
) -> dict[str, int]:
    """Guaranteed slots per liked category in a block of ``size`` ranks: proportional to the
    weight, at least 1, at most the category's cap (``caps``, default :data:`CATEGORY_CAP`),
    the heaviest ``size`` categories only, summing to at most ``size``."""
    ranked = sorted(groups.items(), key=lambda cw: (-cw[1], cw[0]))[:size]
    total = sum(w for _, w in ranked)
    if total <= 0:
        return {}
    limit = caps or {}
    quotas = {
        c: min(limit.get(c, CATEGORY_CAP), max(1, math.floor(size * w / total))) for c, w in ranked
    }
    while sum(quotas.values()) > size:
        heaviest = max(quotas, key=lambda c: (quotas[c], -groups[c], c))
        quotas[heaviest] -= 1
    return {c: q for c, q in quotas.items() if q > 0}


def _family_ok(cat: LoadedCatalog, counts: dict[str, int], item_id: str, position: int) -> bool:
    family = cat.families.get(item_id)
    if family is None:
        return True
    allowed = FAMILY_CAP * (position // FAMILY_WINDOW + 1)
    return counts.get(family, 0) < allowed


def _keep_recs(
    cat: LoadedCatalog, recs: Sequence[Scored], n: int
) -> tuple[list[Scored], list[Scored]]:
    """Servable items in rank order, family-capped; an item cut by the cap is reconsidered
    (before any lower-ranked item) as soon as a later window allows its family again.
    Returns ``(page, still deferred)``."""
    kept: list[Scored] = []
    counts: dict[str, int] = {}
    deferred: list[Scored] = []
    remaining = iter(r for r in recs if cat.servable(r.item_id))
    while len(kept) < n:
        position = len(kept)
        pick = next((d for d in deferred if _family_ok(cat, counts, d.item_id, position)), None)
        if pick is not None:
            deferred.remove(pick)
        else:
            candidate = next(remaining, None)
            if candidate is None:
                break
            if not _family_ok(cat, counts, candidate.item_id, position):
                deferred.append(candidate)
                continue
            pick = candidate
        kept.append(pick)
        family = cat.families.get(pick.item_id)
        if family is not None:
            counts[family] = counts.get(family, 0) + 1
    return kept, deferred


class _Coverage:
    """Mutable bookkeeping of :func:`_covered` (family and category counts so far)."""

    def __init__(self, cat: LoadedCatalog, pool: Sequence[Scored]) -> None:
        view = cat.view
        self.cat = cat
        self.pool = pool
        self.category = [view.categories[view.index_of(r.item_id)] for r in pool]
        self.used = [False] * len(pool)
        self.families: dict[str, int] = {}
        self.categories: dict[str, int] = {}

    def take(self, j: int, block: list[int], start: int, caps: Mapping[str, int] | None) -> bool:
        """Add ``pool[j]`` to ``block`` unless used, family-capped at ``start`` or (``caps``
        not None) its category already holds its cap (``caps``, default :data:`CATEGORY_CAP`)
        per block so far."""
        item_id = self.pool[j].item_id
        if self.used[j] or not _family_ok(self.cat, self.families, item_id, start):
            return False
        c = self.category[j]
        blocks = start // COVERAGE_WINDOW + 1
        if caps is not None and self.categories.get(c, 0) >= caps.get(c, CATEGORY_CAP) * blocks:
            return False
        self.used[j] = True
        block.append(j)
        family = self.cat.families.get(item_id)
        if family is not None:
            self.families[family] = self.families.get(family, 0) + 1
        self.categories[c] = self.categories.get(c, 0) + 1
        return True


def _boosted(
    groups: Mapping[str, float], st: _Coverage, boosts: Mapping[str, float]
) -> tuple[dict[str, float], dict[str, int]]:
    """Coverage weights and per-block caps with the user's facet boosts on top (P5V-01).

    A category's boost is the mean boost of the facets behind its best-ranked
    :data:`COVERAGE_WINDOW` items in the strategy's ranking (an item without a facet counts
    1.0). Its weight and its cap (:data:`CATEGORY_CAP`, at most a whole block) are scaled by
    it, so a boosted look that lines up with a category gets more of each block."""
    weights: dict[str, float] = {}
    caps: dict[str, int] = {}
    for c, w in groups.items():
        top = [j for j, cj in enumerate(st.category) if cj == c][:COVERAGE_WINDOW]
        b = sum(boosts.get(st.pool[j].facet_id or "", 1.0) for j in top) / len(top) if top else 1.0
        weights[c] = w * b
        caps[c] = min(COVERAGE_WINDOW, math.floor(CATEGORY_CAP * b))
    return weights, caps


def _covered(
    cat: LoadedCatalog,
    recs: Sequence[Scored],
    n: int,
    groups: Mapping[str, float],
    *,
    exhausted: bool,
    boosts: Mapping[str, float] | None = None,
) -> list[Scored]:
    """Choose ``n`` of ``recs`` block by block: each block of :data:`COVERAGE_WINDOW` ranks
    first takes the best-ranked items of each liked category up to its quota, then fills up
    in rank order; the family cap and the category caps (:data:`CATEGORY_CAP`, scaled by
    ``boosts``, see :func:`_boosted`) hold throughout (the category cap gives way before a
    block runs short). Items keep their rank order inside a block. When ``recs`` is the whole
    catalog (``exhausted``) and the family cap left the page short, it is topped up with the
    family-capped items in rank order, as without coverage."""
    pool = [r for r in recs if cat.servable(r.item_id)]
    st = _Coverage(cat, pool)
    caps: dict[str, int] = {}
    if boosts:
        groups, caps = _boosted(groups, st, boosts)
    page: list[Scored] = []
    while len(page) < n:
        start = len(page)
        size = min(COVERAGE_WINDOW, n - start)
        block: list[int] = []
        for c, quota in coverage_quotas(groups, size, caps).items():
            wanted = [j for j, cj in enumerate(st.category) if cj == c and not st.used[j]]
            got = 0
            for j in wanted:
                if got >= quota:
                    break
                got += st.take(j, block, start, caps)
        for limit in (caps, None):
            for j in range(len(pool)):
                if len(block) >= size:
                    break
                st.take(j, block, start, limit)
        if not block:
            break
        page.extend(pool[j] for j in sorted(block))
    if exhausted and len(page) < n:  # a short page is worse than a third look-alike
        page += [pool[j] for j in range(len(pool)) if not st.used[j]][: n - len(page)]
    return page[:n]


def recommend_page[S: StrategyState](
    strategy: Strategy[S], state: S, n: int, diversity: float, cat: LoadedCatalog
) -> list[Scored]:
    """``recommend`` with the inactive mask, the family cap and category coverage applied (at
    most ``n``; see the module docstring)."""
    size = cat.view.size
    groups = liked_groups(state, cat)
    boosts = facet_boosts(strategy, state) if groups else {}
    if boosts is None:
        groups = {}  # P5V-01: a muted look gets no guaranteed slots; the strategy decides
    if groups:
        ask = min(size, max(COVERAGE_DEPTH, 10 * n))
        for _ in range(MAX_REFILLS + 1):
            recs, _ = strategy.recommend(state, ask, diversity)
            exhausted = len(recs) < ask or ask >= size
            page = _covered(cat, recs, n, groups, exhausted=exhausted, boosts=boosts)
            if len(page) >= n or exhausted:
                return page
            ask = min(size, 2 * ask)
        return page
    ask = min(n, size)
    recs, _ = strategy.recommend(state, ask, diversity)
    kept, deferred = _keep_recs(cat, recs, n)
    for _ in range(MAX_REFILLS):
        if len(kept) >= n or len(recs) < ask or ask >= size:
            break
        ask = min(size, max(2 * ask, ask + 2 * (n - len(kept))))
        recs, _ = strategy.recommend(state, ask, diversity)
        kept, deferred = _keep_recs(cat, recs, n)
    if len(kept) < n and (len(recs) < ask or ask >= size):
        # The catalog ran out: a short page is worse than a third look-alike.
        kept += deferred[: n - len(kept)]
    return kept


def serve_page[S: StrategyState](
    strategy: Strategy[S], state: S, n: int, diversity: float, cat: LoadedCatalog
) -> Served[list[Scored], S]:
    """:func:`recommend_page` plus its ``served`` event and the state after it (cf.
    :func:`tastegraph_ml.serve_recommendations`)."""
    recs = recommend_page(strategy, state, n, diversity, cat)
    event = ServedEvent(
        call=ServedCall.RECOMMEND,
        mode=InteractionMode.FEED,
        strategy=strategy.name,
        item_ids=tuple(r.item_id for r in recs),
        k=n,
        diversity=diversity,
    )
    return Served(result=recs, event=event, state=strategy.update(state, event))


def _keep_selection(cat: LoadedCatalog, selection: Selection, k: int) -> tuple[SelectedItem, ...]:
    if selection.mode is InteractionMode.PAIR:
        pairs = [
            (left, right)
            for left, right in selection.pairs()
            if cat.servable(left.item_id) and cat.servable(right.item_id)
        ][:k]
        return tuple(item for pair in pairs for item in pair)
    return tuple(i for i in selection.items if cat.servable(i.item_id))[:k]


def select_page[S: StrategyState](
    strategy: Strategy[S], state: S, mode: InteractionMode, k: int, cat: LoadedCatalog
) -> Selection:
    """``select_next`` without inactive items (``k`` pairs in pair mode, else ``k`` cards)."""
    selection, _ = strategy.select_next(state, mode, k)
    if not cat.inactive:
        return selection
    per = 2 if mode is InteractionMode.PAIR else 1
    items = _keep_selection(cat, selection, k)
    ask = k
    limit = max(k, cat.view.size // per)
    for _ in range(MAX_REFILLS):
        if len(items) >= k * per or len(selection.items) < ask * per or ask >= limit:
            break
        ask = min(limit, max(2 * ask, ask + len(cat.inactive)))
        selection, _ = strategy.select_next(state, mode, ask)
        items = _keep_selection(cat, selection, k)
    return replace(selection, items=items)


def serve_select[S: StrategyState](
    strategy: Strategy[S], state: S, mode: InteractionMode, k: int, cat: LoadedCatalog
) -> Served[Selection, S]:
    """:func:`select_page` plus its ``served`` event and the state after it (cf.
    :func:`tastegraph_ml.serve_selection`)."""
    selection = select_page(strategy, state, mode, k, cat)
    event = ServedEvent(
        call=ServedCall.SELECT_NEXT,
        mode=selection.mode,
        strategy=selection.strategy,
        item_ids=selection.item_ids,
        k=k,
    )
    return Served(result=selection, event=event, state=strategy.update(state, event))
