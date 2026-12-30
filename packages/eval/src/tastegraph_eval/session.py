"""One simulated session through the frozen ``Strategy`` protocol (the API's code path).

The schedule follows the product's stage order: Stage 1 swipes, Stage 2 pairs (with both /
neither), Stage 3 3x3 grids, then the feed. The stage *lengths* are the eval config's
``[schedule]``, which need not equal the API's ``stage_targets``: the full config runs **4**
grids, while the product moves to the feed after **1** (P2-COR-06; ADR-0007 amendment
2026-12-30). Learning curves are indexed by interaction budget, so budgets past the product's
Stage 3 describe the simulated schedule, not the product flow. Selections are served exactly as
the API serves them (:func:`tastegraph_ml.replay.serve_selection`, which appends a ``served``
event), answers are
applied with ``Strategy.update``; nothing here touches strategy internals.

Measurement calls (``recommend`` at each budget checkpoint, ``profile`` at the end) use the
returned *ranking* but discard the returned state, so measuring never changes the session.

Checkpoint recommendations are taken at the diversity the product serves
(``MeasureConfig.diversity``, default :data:`tastegraph_ml.defaults.DEFAULT_DIVERSITY`; review
COR-04 / P4-ML-06), with ``<metric>|div=<d>`` secondary curves at each
``secondary_diversity``. Facet recovery and pairwise accuracy use ``recommend(state, 500, 0)``
(ADR-0007: they score the strategy's ranking, not the diversified page).

Category references (review P4-ML-02), at every checkpoint, when ``category_reference``:

* ``catadj_precision@K``: the within-category precision lift of the served list
  (:func:`~tastegraph_eval.metrics.category_adjusted_precision_at_k`);
* ``category_oracle:<metric>``: the expected NDCG / precision of the best ranking that uses
  only an item's category and the *hidden* relevance (categories ordered by their mean gain /
  relevant rate among unseen items, uniformly random order inside a category): an upper bound
  of every category-only ranker;
* ``liked_category:<metric>``: the expected NDCG / precision of ranking unseen items by how
  often the simulated user answered positively about their category in this session (likes,
  pair winners and "both", grid picks, feed likes and saves; ties broken by fewer negatives,
  then uniformly at random): a category-only ranker trained on the same answers.
"""

from __future__ import annotations

import time
import weakref
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tastegraph_eval.config import ResponseConfig, ScheduleConfig
from tastegraph_eval.metrics import (
    category_adjusted_precision_at_k,
    category_codes,
    category_means,
    expected_tiered_ndcg_precision,
    facet_precision_matrix,
    facet_recovery,
    intra_list_distance,
    mean_utility_at_k,
    ndcg_at_k,
    pairwise_accuracy_detail,
    precision_at_k,
)
from tastegraph_eval.responses import Responder, keyed_uniform
from tastegraph_eval.users import SimUser, Truth
from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.defaults import DEFAULT_DIVERSITY
from tastegraph_ml.protocol import Strategy
from tastegraph_ml.replay import serve_selection
from tastegraph_ml.types import (
    FeedEvent,
    FeedVerdict,
    GridEvent,
    InteractionEvent,
    InteractionMode,
    PairEvent,
    PairOutcome,
    Scored,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
)

__all__ = [
    "PROBABILISTIC_SCORES",
    "MeasureConfig",
    "SessionResult",
    "heldout_pairs",
    "run_session",
    "simulate",
    "stage_of",
]

_ALL = "__all__"
PROBABILISTIC_SCORES = frozenset({"bayes_bt", "multifacet", "hybrid"})
"""Strategies whose recommendation ``score`` is a predictive ``P(like)`` (MLR-12)."""
_CONF_DIGITS = 9  # facet confidences are rounded: last-ulp BLAS noise must not flip a bin
_NEG_TIEBREAK = 1e-3  # liked-category score = positives - 1e-3 * negatives (< 1000 answers)
_CODES: weakref.WeakKeyDictionary[CatalogView, NDArray[np.int64]] = weakref.WeakKeyDictionary()


def catalog_category_codes(catalog: CatalogView) -> NDArray[np.int64]:
    """Integer category code per row of ``catalog`` (cached per view)."""
    codes = _CODES.get(catalog)
    if codes is None:
        codes = category_codes(catalog.categories)
        codes.setflags(write=False)
        _CODES[catalog] = codes
    return codes


def liked_category_score(
    positives: NDArray[np.float64], negatives: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Per-category score of the liked-category reference: positives first, then fewer
    negatives (``positives - 1e-3 * negatives``; exact while a session has < 1000 answers)."""
    return np.asarray(positives - _NEG_TIEBREAK * negatives, dtype=np.float64)


def diversity_suffix(d: float) -> str:
    """Curve-key suffix of a secondary diversity, e.g. ``|div=0``."""
    return f"|div={d:g}"


@dataclass(frozen=True)
class MeasureConfig:
    """What to measure at checkpoints."""

    rec_k: tuple[int, ...] = (10, 24)
    facet_n: int = 20
    facet_theta: float = 0.5
    facet_pool: int = 500
    heldout_pairs: int = 200
    diversity: float = DEFAULT_DIVERSITY
    secondary_diversity: tuple[float, ...] = (0.0,)
    category_reference: bool = True


@dataclass
class SessionResult:
    """Everything one session produced (JSON-friendly except numpy-free lists)."""

    strategy: str
    user_id: str
    family: str
    user_type: str
    replicate: int
    n_modes: int
    budgets: list[int] = field(default_factory=list)
    curve: dict[str, list[float]] = field(default_factory=dict)
    final: dict[str, Any] = field(default_factory=dict)
    latency_ms: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    final_rec_rows: list[int] = field(default_factory=list)


def stage_of(t: int, schedule: ScheduleConfig) -> InteractionMode:
    """The interaction mode of 0-based interaction ``t`` under ``schedule``."""
    if t < schedule.swipes:
        return InteractionMode.SWIPE
    if t < schedule.swipes + schedule.pairs:
        return InteractionMode.PAIR
    if t < schedule.swipes + schedule.pairs + schedule.grids:
        return InteractionMode.GRID
    return InteractionMode.FEED


def _timed[R](bucket: list[float], fn: Callable[[], R]) -> R:
    start = time.perf_counter_ns()
    out = fn()
    bucket.append((time.perf_counter_ns() - start) / 1e6)
    return out


def _session_seed(user: SimUser, replicate: int) -> int:
    return int(keyed_uniform(user.seed, "strategy-seed", str(replicate)) * 2**31)


def heldout_pairs(truth: Truth, seen: set[int], n_pairs: int, seed: int) -> NDArray[np.int64]:
    """Held-out pairs over items not in ``seen`` (the runner passes the union over a task's
    strategies, so every strategy is scored on the same pairs; MLR-11)."""
    rng = np.random.default_rng(seed)
    pool = np.array(sorted(set(range(truth.utility.shape[0])) - seen), dtype=np.int64)
    if pool.size < 2:
        return np.zeros((0, 2), dtype=np.int64)
    # Half the pairs contain a relevant item, so the estimate is not all "irrelevant vs
    # irrelevant" ties on sparse (G1) utilities.
    rel = pool[truth.relevant[pool]]
    out: list[tuple[int, int]] = []
    tries = 0
    while len(out) < n_pairs and tries < n_pairs * 20:
        tries += 1
        a = (
            int(rel[rng.integers(0, rel.size)])
            if rel.size and len(out) % 2 == 0
            else int(pool[rng.integers(0, pool.size)])
        )
        b = int(pool[rng.integers(0, pool.size)])
        if a != b and truth.utility[a] != truth.utility[b]:
            out.append((a, b))
    return np.array(out, dtype=np.int64).reshape(-1, 2)


class _Session:
    def __init__(  # noqa: PLR0917 (private helper)
        self,
        strategy: Strategy[Any],
        catalog: CatalogView,
        user: SimUser,
        replicate: int,
        responses: ResponseConfig,
        eval_space: NDArray[np.float32],
    ) -> None:
        self.strategy = strategy
        self.catalog = catalog
        self.user = user
        self.responder = Responder(user, replicate, responses, catalog.item_ids)
        self.eval_space = eval_space
        self.result = SessionResult(
            strategy=strategy.name,
            user_id=user.user_id,
            family=user.family,
            user_type=user.user_type,
            replicate=replicate,
            n_modes=user.n_modes,
        )
        self.lat = self.result.latency_ms
        self.counts = self.result.counts
        self.state = _timed(
            self.lat["init_state"],
            lambda: strategy.init_state(catalog, _session_seed(user, replicate)),
        )
        self.seen: set[int] = set()
        self.codes = catalog_category_codes(catalog)
        n_cat = int(self.codes.max()) + 1
        self.cat_pos = np.zeros(n_cat, dtype=np.float64)
        self.cat_neg = np.zeros(n_cat, dtype=np.float64)

    def answered(self, positive: Sequence[int] = (), negative: Sequence[int] = ()) -> None:
        """Count the simulated user's answers per category (the liked-category reference)."""
        for r in positive:
            self.cat_pos[self.codes[r]] += 1.0
        for r in negative:
            self.cat_neg[self.codes[r]] += 1.0

    def apply(self, event: InteractionEvent) -> None:
        self.state = _timed(self.lat["update"], lambda: self.strategy.update(self.state, event))

    def serve(self, mode: InteractionMode, k: int) -> list[int]:
        served = _timed(
            self.lat[f"select_next:{mode.value}"],
            lambda: serve_selection(self.strategy, self.state, mode, k),
        )
        self.state = served.state
        rows = [self.catalog.index_of(i) for i in served.result.item_ids]
        self.seen.update(rows)
        return rows

    def recommend(self, n: int, diversity: float, *, timed: bool = True) -> list[Scored]:
        if not timed:
            return self.strategy.recommend(self.state, n, diversity)[0]
        recs, _ = _timed(
            self.lat["recommend"], lambda: self.strategy.recommend(self.state, n, diversity)
        )
        return recs

    def interact(self, t: int, mode: InteractionMode, grid_size: int) -> bool:
        """Run interaction ``t``; False when the strategy has nothing left to show."""
        ids = self.catalog.item_ids
        r = self.responder
        if mode is InteractionMode.SWIPE:
            rows = self.serve(mode, 1)
            if not rows:
                return False
            verdict = r.swipe(rows[0], t)
            self.counts[f"swipe_{verdict.value}"] += 1
            self.answered(*_swipe_answer(verdict, rows[0]))
            self.apply(SwipeEvent(item_id=ids[rows[0]], verdict=verdict))
        elif mode is InteractionMode.PAIR:
            rows = self.serve(mode, 1)
            if len(rows) < 2:
                return False
            outcome = r.pair(rows[0], rows[1], t)
            self.counts[f"pair_{outcome.value}"] += 1
            self.answered(*_pair_answer(outcome, rows[0], rows[1]))
            self.apply(PairEvent(left_id=ids[rows[0]], right_id=ids[rows[1]], outcome=outcome))
        elif mode is InteractionMode.GRID:
            rows = self.serve(mode, grid_size)
            if not rows:
                return False
            picked = r.grid(rows, t)
            self.counts["grid_shown"] += len(rows)
            self.counts["grid_picked"] += len(picked)
            self.answered(positive=picked)
            self.apply(
                GridEvent(
                    shown_ids=tuple(ids[x] for x in rows), picked_ids=tuple(ids[x] for x in picked)
                )
            )
        else:
            rows = self.serve(mode, 1)
            if not rows:
                return False
            fv = r.feed(rows[0], t)
            self.counts[f"feed_{fv.value}"] += 1
            self.answered(*((), rows[:1]) if fv is FeedVerdict.DISLIKE else (rows[:1], ()))
            self.apply(FeedEvent(item_id=ids[rows[0]], verdict=fv))
        return True

    def checkpoint(self, budget: int, measure: MeasureConfig) -> None:
        truth = self.user.truth_at(budget)
        kmax = max(measure.rec_k)
        recs = self.recommend(kmax, measure.diversity)
        rows = [self.catalog.index_of(s.item_id) for s in recs]
        res = self.result
        res.budgets.append(budget)
        unseen = np.ones(self.catalog.size, dtype=np.bool_)
        unseen[list(self.seen)] = False
        self._list_metrics(rows, truth, unseen, measure, "", with_utility=True)
        for d in measure.secondary_diversity:
            other = self.recommend(kmax, d, timed=False)
            other_rows = [self.catalog.index_of(s.item_id) for s in other]
            self._list_metrics(other_rows, truth, unseen, measure, diversity_suffix(d))
        if measure.category_reference:
            self._category_reference(rows, truth, unseen, measure)
        res.final_rec_rows = rows

    def _add(self, key: str, value: float) -> None:
        self.result.curve.setdefault(key, []).append(value)

    def _list_metrics(
        self,
        rows: Sequence[int],
        truth: Truth,
        unseen: NDArray[np.bool_],
        measure: MeasureConfig,
        suffix: str,
        *,
        with_utility: bool = False,
    ) -> None:
        kmax = max(measure.rec_k)
        for k in measure.rec_k:
            self._add(f"ndcg@{k}{suffix}", ndcg_at_k(rows, truth.gains, k, available=unseen))
            self._add(f"precision@{k}{suffix}", precision_at_k(rows, truth.relevant, k))
        if with_utility:
            self._add(f"mean_utility@{kmax}", mean_utility_at_k(rows, truth.utility, kmax))
        self._add(f"ild@{kmax}{suffix}", intra_list_distance(rows, self.eval_space, kmax))

    def _category_reference(
        self,
        rows: Sequence[int],
        truth: Truth,
        unseen: NDArray[np.bool_],
        measure: MeasureConfig,
    ) -> None:
        codes = self.codes
        rel = truth.relevant.astype(np.float64)
        oracle_gain = category_means(codes, truth.gains, unseen)[codes]
        oracle_rel = category_means(codes, rel, unseen)[codes]
        liked = liked_category_score(self.cat_pos, self.cat_neg)[codes]
        for k in measure.rec_k:
            self._add(
                f"catadj_precision@{k}",
                category_adjusted_precision_at_k(rows, truth.relevant, codes, k, unseen),
            )
            for name, (sg, sr) in (
                ("category_oracle", (oracle_gain, oracle_rel)),
                ("liked_category", (liked, liked)),
            ):
                nd, pr = expected_tiered_ndcg_precision(
                    score_gain=sg,
                    score_rel=sr,
                    gains=truth.gains,
                    relevant=truth.relevant,
                    available=unseen,
                    k=k,
                )
                self._add(f"{name}:ndcg@{k}", nd)
                self._add(f"{name}:precision@{k}", pr)

    def finish(self, measure: MeasureConfig, pairs: NDArray[np.int64] | None = None) -> None:
        """End-of-session metrics. ``pairs``: shared held-out pairs (default: own unseen)."""
        truth = self.user.final_truth()
        recs = self.recommend(min(measure.facet_pool, self.catalog.size), 0.0)
        rows = [self.catalog.index_of(s.item_id) for s in recs]
        if pairs is None:
            pairs = heldout_pairs(truth, self.seen, measure.heldout_pairs, self.responder.seed)
        # Facet groups: wildcards (no facet id) are not a facet when the strategy has facets
        # (MLR-10); a strategy without facet ids is one group.
        faceted = any(s.facet_id for s in recs)
        groups: dict[str, list[int]] = {}
        for s, row in zip(recs, rows, strict=True):
            if faceted and not s.facet_id:
                continue
            groups.setdefault(s.facet_id or _ALL, []).append(row)
        facet_ids = sorted(groups)
        prec = facet_precision_matrix(
            [groups[f] for f in facet_ids], truth.mode_relevant, measure.facet_n
        )
        rec = facet_recovery(prec, measure.facet_theta)
        profile = _timed(self.lat["profile"], lambda: self.strategy.profile(self.state))
        calib: list[tuple[float, bool]] = []
        for facet in profile.facets:
            if facet.facet_id in groups:
                lst = groups[facet.facet_id]
            elif set(groups) == {_ALL} and len(profile.facets) == 1:
                lst = groups[_ALL]
            else:
                lst = [self.catalog.index_of(i) for i in facet.representative_item_ids]
            p = facet_precision_matrix([lst], truth.mode_relevant, measure.facet_n)
            calib.append(
                (round(float(facet.confidence), _CONF_DIGITS), bool(p.max() >= measure.facet_theta))
            )
        acc = pairwise_accuracy_detail(rows, truth.utility, pairs, len(rows))
        self.result.final = {
            "pairwise_accuracy": acc["accuracy"],
            "pairwise_accuracy_ranked_only": acc["ranked_only"],
            "pairwise_tie_fraction": acc["tie_fraction"],
            "n_heldout_pairs": int(pairs.shape[0]),
            "facet_recovered_fraction": rec.recovered_fraction,
            "facet_matched_precision": rec.mean_matched_precision,
            "n_strategy_facets": len(facet_ids),
            "n_profile_facets": len(profile.facets),
            "facet_oversegmentation": len(profile.facets) - self.user.n_modes,
            "calibration": calib,
            "predictive": self._predictive(recs, rows, truth),
            "relevant_size": int(truth.relevant.sum()),
            "relevant_top_category_share": _top_category_share(self.codes, truth.relevant),
            "random_like_rate": float(truth.like_prob().mean()),
        }

    def _predictive(
        self, recs: Sequence[Scored], rows: Sequence[int], truth: Truth
    ) -> list[tuple[float, float]] | None:
        """``(predicted P(like), true P(like))`` per recommended item (MLR-12), or None.

        Only for strategies whose score is a probability; ``true`` is the simulated user's
        swipe-like probability (Responder model) at the end of the session.
        """
        if self.strategy.name not in PROBABILISTIC_SCORES:
            return None
        p_true = truth.like_prob()
        return [
            (round(float(s.score), _CONF_DIGITS), round(float(p_true[r]), _CONF_DIGITS))
            for s, r in zip(recs, rows, strict=True)
        ]


def _swipe_answer(verdict: SwipeVerdict, row: int) -> tuple[list[int], list[int]]:
    """``(positive, negative)`` rows of a swipe answer (a skip is neither)."""
    if verdict is SwipeVerdict.LIKE:
        return [row], []
    if verdict is SwipeVerdict.DISLIKE:
        return [], [row]
    return [], []


def _pair_answer(outcome: PairOutcome, left: int, right: int) -> tuple[list[int], list[int]]:
    """``(positive, negative)`` rows of a pair answer: the winner, both, or neither."""
    if outcome is PairOutcome.LEFT:
        return [left], []
    if outcome is PairOutcome.RIGHT:
        return [right], []
    if outcome is PairOutcome.BOTH:
        return [left, right], []
    return [], [left, right]


def _top_category_share(codes: NDArray[np.int64], relevant: NDArray[np.bool_]) -> float:
    """Share of the hidden relevant set that falls in its single most common category."""
    n = int(relevant.sum())
    if n == 0:
        return float("nan")
    return float(np.bincount(codes[relevant]).max()) / n


def simulate(
    strategy: Strategy[Any],
    catalog: CatalogView,
    user: SimUser,
    replicate: int,
    *,
    schedule: ScheduleConfig,
    responses: ResponseConfig,
    measure: MeasureConfig,
    eval_space: NDArray[np.float32],
    exploration: float | None = None,
) -> _Session:
    """Run the interactions and budget checkpoints of one session (no end-of-session metrics)."""
    s = _Session(strategy, catalog, user, replicate, responses, eval_space)
    if exploration is not None:
        s.apply(SetExplorationEvent(value=exploration))
    budgets: Sequence[int] = schedule.budgets
    t = 0
    for budget in budgets:
        while t < budget:
            if not s.interact(t, stage_of(t, schedule), schedule.grid_size):
                break
            t += 1
        s.checkpoint(budget, measure)
    s.result.counts["interactions"] = t
    return s


def finish(
    s: _Session, measure: MeasureConfig, pairs: NDArray[np.int64] | None = None
) -> SessionResult:
    """End-of-session metrics of a :func:`simulate` session."""
    s.finish(measure, pairs)
    likes = s.counts.get("swipe_like", 0)
    answered = likes + s.counts.get("swipe_dislike", 0)
    s.result.final["swipe_like_rate"] = likes / answered if answered else float("nan")
    return s.result


def run_session(
    strategy: Strategy[Any],
    catalog: CatalogView,
    user: SimUser,
    replicate: int,
    *,
    schedule: ScheduleConfig,
    responses: ResponseConfig,
    measure: MeasureConfig,
    eval_space: NDArray[np.float32],
    exploration: float | None = None,
    pairs: NDArray[np.int64] | None = None,
) -> SessionResult:
    """Run one full session and return its measurements.

    ``eval_space`` is the (strategy-independent) embedding used for intra-list distance; the
    harness passes the held-out CLIP space so diversity is comparable across tested spaces.
    """
    s = simulate(
        strategy,
        catalog,
        user,
        replicate,
        schedule=schedule,
        responses=responses,
        measure=measure,
        eval_space=eval_space,
        exploration=exploration,
    )
    return finish(s, measure, pairs)
