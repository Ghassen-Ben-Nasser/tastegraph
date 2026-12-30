"""Zero-shot facet labels (UX2-03): phrase choice, fallback, and "labels never rank"."""

from __future__ import annotations

import numpy as np
import pytest

from tastegraph_ml.labels import DEFAULT_PHRASES, PROMPT_TEMPLATE, LabelVocabulary, probe_prompts
from tastegraph_ml.strategies.bayes_bt import BayesBTStrategy, facet_label
from tastegraph_ml.strategies.hybrid import HybridStrategy
from tastegraph_ml.strategies.multi_facet import MultiFacetStrategy
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import InteractionMode, PairEvent, PairOutcome, SwipeEvent, SwipeVerdict

CAT = synthetic_catalog(n=60, dim=16, reduced_dim=5, seed=11)
IDS = CAT.item_ids


def vocabulary(margin: float = 0.02) -> LabelVocabulary:
    """Phrase k sits exactly on the image vector of item k (items 0..3); the rest are random."""
    rng = np.random.default_rng(0)
    phrases = ("warm walnut", "industrial black metal", "soft boucle", "sculptural", "rattan")
    vecs = np.vstack([CAT.embeddings[:4].astype(np.float64), rng.standard_normal((1, CAT.dim))])
    return LabelVocabulary(phrases, vecs, IDS, CAT.embeddings, margin=margin)


def test_vocabulary_and_prompts() -> None:
    assert 60 <= len(DEFAULT_PHRASES) <= 120
    assert len(set(DEFAULT_PHRASES)) == len(DEFAULT_PHRASES)
    prompts = probe_prompts()
    assert prompts[0] == PROMPT_TEMPLATE.format(DEFAULT_PHRASES[0])
    assert all(p.startswith("a photo of ") for p in prompts)


def test_label_is_the_nearest_phrases_to_the_mean_image_vector() -> None:
    voc = vocabulary()
    assert voc.label([IDS[0]]).split(" · ")[0] == "warm walnut"
    assert voc.label([IDS[1]]).split(" · ")[0] == "industrial black metal"
    both = voc.label([IDS[0], IDS[1]])
    assert set(both.split(" · ")) == {"warm walnut", "industrial black metal"}
    assert voc.size == 5
    s = voc.scores([IDS[2]])
    assert s is not None
    assert int(np.argmax(s)) == 2


def test_margin_falls_back_to_category_words() -> None:
    strict = vocabulary(margin=1.99)
    assert strict.label([IDS[0]]) is None
    rows = [0, 1, 2]
    cats = facet_label(CAT, rows, None)
    assert facet_label(CAT, rows, None, strict) == cats  # nothing clears: categories
    loose = vocabulary(margin=0.0)
    assert facet_label(CAT, rows, None, loose) == loose.label([IDS[r] for r in rows])
    assert facet_label(CAT, rows, None, loose) != cats
    assert vocabulary().label(["not-an-item"]) is None
    assert facet_label(CAT, [], None, vocabulary()) is None


def test_from_mapping_and_validation() -> None:
    vecs = {i: CAT.embeddings[k] for k, i in enumerate(IDS[:5])}
    voc = LabelVocabulary.from_mapping(["a", "b"], CAT.embeddings[:2], vecs, top=1)
    assert voc.item_ids == tuple(sorted(IDS[:5]))
    assert voc.label([IDS[1]]) == "b"
    bad = [
        {"phrases": ("a",), "phrase_vectors": CAT.embeddings[:2]},
        {"phrases": ("a", ""), "phrase_vectors": CAT.embeddings[:2]},
        {"phrase_vectors": np.zeros((2, CAT.dim))},
        {"phrase_vectors": np.ones((2, 3))},
        {"phrase_vectors": np.full((2, CAT.dim), np.nan)},
        {"top": 0},
        {"margin": -0.1},
        {"item_ids": IDS[:3]},
    ]
    for override in bad:
        kwargs = {
            "phrases": ("a", "b"),
            "phrase_vectors": CAT.embeddings[:2],
            "item_ids": IDS,
            "item_vectors": CAT.embeddings,
            **override,
        }
        with pytest.raises(ValueError, match=r"must|margin|top|zero row"):
            LabelVocabulary(**kwargs)


@pytest.mark.parametrize("make", [BayesBTStrategy, MultiFacetStrategy, HybridStrategy])
def test_labels_never_rank(make: type) -> None:
    """Same selections, recommendations and scores with or without a vocabulary; only labels."""
    plain, probed = make(), make(label_vocabulary=vocabulary(margin=0.0))
    events = [SwipeEvent(IDS[i], SwipeVerdict.LIKE) for i in (0, 1, 2, 5, 6)]
    events += [SwipeEvent(IDS[i], SwipeVerdict.DISLIKE) for i in (30, 31)]
    events += [PairEvent(IDS[7], IDS[40], PairOutcome.LEFT)]
    sa, sb = plain.init_state(CAT, 3), probed.init_state(CAT, 3)
    for ev in events:
        sa, sb = plain.update(sa, ev), probed.update(sb, ev)
    ra, _ = plain.recommend(sa, 12, 0.3)
    rb, _ = probed.recommend(sb, 12, 0.3)
    assert [(r.item_id, r.score, r.slot, r.facet_id) for r in ra] == [
        (r.item_id, r.score, r.slot, r.facet_id) for r in rb
    ]
    for mode in InteractionMode:
        xa, _ = plain.select_next(sa, mode, 3)
        xb, _ = probed.select_next(sb, mode, 3)
        assert [i.item_id for i in xa.items] == [i.item_id for i in xb.items]
    pa, pb = plain.profile(sa), probed.profile(sb)
    assert [f.facet_id for f in pa.facets] == [f.facet_id for f in pb.facets]
    assert [f.weight for f in pa.facets] == [f.weight for f in pb.facets]
    labels = {f.label for f in pb.facets}
    assert labels - {None}  # at least one facet is named by its phrases
    assert labels <= {
        None,
        *(" · ".join(p) for p in _pairs(vocabulary().phrases)),
        *vocabulary().phrases,
    }


def _pairs(phrases: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(a, b) for a in phrases for b in phrases if a != b]


def test_one_facet_gets_the_same_name_under_every_strategy() -> None:
    """QA3 (Phase 3): a facet holding the same likes is named the same by B, C and hybrid.

    B used to name its facet from its 5 highest-utility likes and C from the 4 likes nearest
    its centroid, so one taste could show two names after a Lab switch.
    """
    vocab = vocabulary(margin=0.0)
    sims = CAT.embeddings @ CAT.embeddings[0]
    liked = [int(r) for r in np.argsort(-sims, kind="stable")[:8]]  # item 0 and its neighbours
    events = [SwipeEvent(IDS[i], SwipeVerdict.LIKE) for i in liked]
    labels: dict[str, set[str | None]] = {}
    for make in (BayesBTStrategy, MultiFacetStrategy, HybridStrategy):
        strat = make(label_vocabulary=vocab)
        state = strat.init_state(CAT, 3)
        for ev in events:
            state = strat.update(state, ev)
        prof = strat.profile(state)
        labels[strat.name] = {f.label for f in prof.facets}
    multi = MultiFacetStrategy(label_vocabulary=vocab)
    st_m = multi.init_state(CAT, 3)
    for ev in events:
        st_m = multi.update(st_m, ev)
    facets = st_m.facets.facets
    assert len(facets) == 1
    assert sorted(int(r) for r in facets[0].members) == sorted(liked)
    expected = facet_label(CAT, liked, None, vocab)
    assert expected is not None
    assert labels == {"bayes_bt": {expected}, "multifacet": {expected}, "hybrid": {expected}}


def test_every_strategy_labels_a_facet_from_all_its_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA3: the label's input is the facet's whole member set, not a strategy-specific subset."""
    import tastegraph_ml.strategies.bayes_bt as bb  # noqa: PLC0415
    import tastegraph_ml.strategies.multi_facet as mf  # noqa: PLC0415

    seen: list[list[int]] = []

    def spy(catalog: object, rows: list[int], *args: object) -> str:
        seen.append(sorted(int(r) for r in rows))
        return "x"

    monkeypatch.setattr(bb, "facet_label", spy)
    monkeypatch.setattr(mf, "facet_label", spy)
    sims = CAT.embeddings @ CAT.embeddings[0]
    liked = sorted(int(r) for r in np.argsort(-sims, kind="stable")[:8])
    for make in (BayesBTStrategy, MultiFacetStrategy, HybridStrategy):
        strat = make()
        state = strat.init_state(CAT, 3)
        for i in liked:
            state = strat.update(state, SwipeEvent(IDS[i], SwipeVerdict.LIKE))
        seen.clear()
        strat.profile(state)
        assert seen, make
        assert seen == [liked] * len(seen), make
