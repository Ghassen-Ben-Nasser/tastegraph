"""Score parts (P2-COR-05, Phase 3): every strategy reports additive parts of ``Scored.score``.

The parts travel in the frozen ``Scored.tags`` field and are read back by
:func:`tastegraph_ml.score_parts`. Each test is written so that dropping the tags, renaming a
part, or computing a part that does not add up to the score fails it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.special import expit

from tastegraph_ml import SCORE_PART_PREFIX, registry, score_part_tags, score_parts
from tastegraph_ml.strategies.bayes_bt import BayesBTStrategy
from tastegraph_ml.strategies.popularity import PopularityStrategy
from tastegraph_ml.strategies.rocchio_mmr import RocchioMMRStrategy
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import (
    InteractionEvent,
    PairEvent,
    PairOutcome,
    Scored,
    SwipeEvent,
    SwipeVerdict,
)

CATALOG = synthetic_catalog(n=60, dim=16, reduced_dim=6, seed=11)
IDS = CATALOG.item_ids

EXPECTED = {
    "random": {"random"},
    "popularity": {"similarity", "popularity_prior"},
    "rocchio_mmr": {"prior", "likes", "dislikes", "pairs"},
    "bayes_bt": {"taste_match", "uncertainty"},
    "multifacet": {"taste_match", "uncertainty"},
    "hybrid": {"taste_match", "uncertainty"},
}

WARM: list[InteractionEvent] = [
    *(SwipeEvent(IDS[i], SwipeVerdict.LIKE if i % 3 else SwipeVerdict.DISLIKE) for i in range(12)),
    PairEvent(IDS[20], IDS[21], PairOutcome.LEFT),
    PairEvent(IDS[22], IDS[23], PairOutcome.RIGHT),
]


def _recs(name: str, events: list[InteractionEvent], n: int = 15) -> list[Scored]:
    strategy = registry.create(name)
    state = strategy.init_state(CATALOG, 3)
    for ev in events:
        state = strategy.update(state, ev)
    recs, _ = strategy.recommend(state, n, 0.3)
    return recs


def test_every_registered_strategy_is_covered() -> None:
    assert set(registry.available()) == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
@pytest.mark.parametrize("warm", [False, True])
def test_parts_add_up_to_the_score(name: str, warm: bool) -> None:
    recs = _recs(name, WARM if warm else [])
    assert recs
    for r in recs:
        parts = score_parts(r)
        assert parts is not None, (name, r.item_id)
        # hybrid ranks with rocchio_mmr until the first like ("Rocchio early")
        want = EXPECTED["rocchio_mmr"] if (name, warm) == ("hybrid", False) else EXPECTED[name]
        assert set(parts) == want
        assert math.fsum(parts.values()) == pytest.approx(r.score, abs=1e-6)


def test_posterior_parts_are_mean_probability_and_moderation() -> None:
    strategy = BayesBTStrategy()
    state = strategy.init_state(CATALOG, 3)
    for ev in WARM:
        state = strategy.update(state, ev)
    recs, _ = strategy.recommend(state, 10, 0.0)
    post = state.posterior
    for r in recs:
        row = CATALOG.index_of(r.item_id)
        mean = float(post.space.z[row] @ post.w + post.b)
        parts = score_parts(r)
        assert parts is not None
        assert parts["taste_match"] == pytest.approx(float(expit(mean)), abs=1e-9)
        # MacKay moderation pulls P(like) toward 1/2: the uncertainty part has the opposite
        # sign of (taste_match - 1/2).
        assert parts["uncertainty"] * (parts["taste_match"] - 0.5) <= 1e-12


def test_popularity_prior_part_without_likes_is_the_whole_score() -> None:
    recs = _recs("popularity", [])
    for r in recs:
        parts = score_parts(r)
        assert parts == {"similarity": 0.0, "popularity_prior": pytest.approx(r.score, abs=1e-9)}
    warm = _recs("popularity", WARM)
    beta = PopularityStrategy().params.beta
    assert any(abs(score_parts(r)["similarity"]) > 1e-6 for r in warm)  # type: ignore[index]
    for r in warm:
        parts = score_parts(r)
        assert parts is not None
        assert 0.0 <= parts["popularity_prior"] <= beta + 1e-9


def test_rocchio_parts_follow_the_evidence() -> None:
    cold = _recs("rocchio_mmr", [])
    for r in cold:
        parts = score_parts(r)
        assert parts is not None
        assert parts["likes"] == parts["dislikes"] == parts["pairs"] == 0.0
    recs = _recs("rocchio_mmr", WARM)
    strategy = RocchioMMRStrategy()
    state = strategy.init_state(CATALOG, 3)
    for ev in WARM:
        state = strategy.update(state, ev)
    ev = state.evidence
    norm = float(np.linalg.norm(ev.taste))
    comps = dict(ev.components)
    assert np.allclose(sum(comps.values()), ev.taste)
    for r in recs:
        x = CATALOG.embeddings[CATALOG.index_of(r.item_id)].astype(np.float64)
        parts = score_parts(r)
        assert parts is not None
        for name in ("prior", "likes", "dislikes", "pairs"):
            assert parts[name] == pytest.approx(float(x @ comps[name]) / norm, abs=1e-8)
    assert any(score_parts(r)["pairs"] != 0.0 for r in recs)  # type: ignore[index]


def test_random_has_one_zero_part() -> None:
    for r in _recs("random", WARM):
        assert score_parts(r) == {"random": 0.0}


# ------------------------------------------------------------------------- encode / decode

names = st.text(
    alphabet=st.characters(min_codepoint=97, max_codepoint=122) | st.sampled_from("_-"),
    min_size=1,
    max_size=12,
)


@settings(max_examples=80, deadline=None)
@given(
    parts=st.dictionaries(
        names, st.floats(allow_nan=False, allow_infinity=False, width=64), max_size=6
    )
)
def test_round_trip(parts: dict[str, float]) -> None:
    tags = score_part_tags(parts)
    assert len(tags) == len(parts)
    assert all(t.startswith(SCORE_PART_PREFIX) for t in tags)
    scored = Scored(item_id=IDS[0], score=0.0, reasoning="r", tags=("lab", *tags))
    decoded = score_parts(scored)
    if not parts:
        assert decoded is None
        return
    assert decoded is not None
    assert list(decoded) == list(parts)
    for k, v in parts.items():
        assert decoded[k] == pytest.approx(round(v, 9), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("bad", ["", " x", "a=b", "a:b"])
def test_bad_names_raise(bad: str) -> None:
    with pytest.raises(ValueError, match="score-part name"):
        score_part_tags({bad: 1.0})


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_non_finite_values_raise(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        score_part_tags({"x": value})


def test_malformed_and_foreign_tags_are_skipped() -> None:
    tags = (
        "explore",
        f"{SCORE_PART_PREFIX}noequals",
        f"{SCORE_PART_PREFIX}=1.0",
        f"{SCORE_PART_PREFIX}x=notanumber",
        f"{SCORE_PART_PREFIX}y=inf",
        f"{SCORE_PART_PREFIX}ok=0.25",
    )
    assert score_parts(Scored(item_id=IDS[0], score=0.25, reasoning="r", tags=tags)) == {"ok": 0.25}
    assert score_parts(Scored(item_id=IDS[0], score=0.0, reasoning="r")) is None
    assert score_parts(object()) is None

    class Weird:
        tags = "score_part:a=1"

    assert score_parts(Weird()) is None


def test_exploration_default_is_the_tuning_split_choice() -> None:
    """ADR-0007 amendment 2026-12-30 (Phase 3): the default slider position is 0.3."""
    from tastegraph_ml.ledger import DEFAULT_EXPLORATION, InteractionLedger  # noqa: PLC0415

    assert DEFAULT_EXPLORATION == 0.3
    assert InteractionLedger().exploration == 0.3
    for name in sorted(EXPECTED):
        strategy = registry.create(name)
        state = strategy.init_state(CATALOG, 0)
        assert strategy.profile(state).exploration == 0.3
