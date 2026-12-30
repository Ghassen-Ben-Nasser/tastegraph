from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from tastegraph_eval.bundle import EvalBundle, ItemAttributes
from tastegraph_eval.config import ResponseConfig, UsersConfig
from tastegraph_eval.users import (
    AttributeIndex,
    UserFactory,
    dense_truth,
    g1_truth,
    item_tokens,
    stable_parity,
)


def test_item_tokens_normalization() -> None:
    a = ItemAttributes(
        "chair", material_bucket="Stone", color="Gray", style="Modern", brand="Stone & Beam"
    )
    assert item_tokens(a) == frozenset({"color=grey", "style=modern"})  # stone leak dropped
    b = ItemAttributes("chair", material_bucket="stone", color="multi", brand="Other")
    assert item_tokens(b) == frozenset({"material=stone"})
    assert item_tokens(ItemAttributes("x")) == frozenset()
    assert stable_parity("a") in (0, 1)
    assert stable_parity("a") == stable_parity("a")


def _attrs() -> list[ItemAttributes]:
    rows = []
    for i in range(40):
        rows.append(
            ItemAttributes(
                "chair",
                material_bucket="wood" if i < 20 else "metal",
                color="black" if i % 2 == 0 else "white",
            )
        )
    return rows


def test_g1_truth_hand_computed() -> None:
    idx = AttributeIndex.build(_attrs(), min_support=5)
    sets = {s for v in idx.feasible.values() for s in v}
    assert ("material=wood",) in sets
    assert ("color=black", "material=wood") in sets
    resp = ResponseConfig()
    truth = g1_truth(idx, [(("material=wood", "color=black"), [0.6, 0.4])], "color=white", resp)
    # item 0: wood+black -> 1.0 (relevant, gain 3); item 1: wood+white -> 0.6 - 0.5 = 0.1
    # item 20: metal+black -> 0.4 (gain 0); item 21: metal+white -> -0.5
    assert truth.utility[[0, 1, 20, 21]] == pytest.approx([1.0, 0.1, 0.4, -0.5])
    assert truth.relevant[[0, 1, 20, 21]].tolist() == [True, False, False, False]
    assert truth.gains[[0, 1, 20, 21]].tolist() == [3.0, 0.0, 0.0, 0.0]
    assert truth.tau == 0.5
    assert truth.temperature == 0.1
    p = truth.like_prob()
    assert p[0] == pytest.approx(1 / (1 + np.exp(-5)))
    assert p[20] == pytest.approx(1 / (1 + np.exp(1)))
    partial = g1_truth(idx, [(("material=wood", "color=black"), [0.6, 0.4])], None, resp)
    assert partial.gains[1] == 1.0  # 0.6 >= 0.5: partial match


def test_dense_truth_properties() -> None:
    rng = np.random.default_rng(0)
    u = rng.standard_normal(1000)
    t = dense_truth([u], ResponseConfig(), 0.05)
    assert t.relevant.sum() == 50
    assert (t.gains == 3).sum() == 10
    assert (t.gains == 2).sum() == 15
    assert t.utility.mean() == pytest.approx(0.0, abs=1e-9)
    assert t.utility.std() == pytest.approx(1.0)
    assert np.mean(t.utility > t.tau) == pytest.approx(0.15, abs=0.002)
    assert t.mode_relevant[0].sum() == 50
    flat = dense_truth([np.zeros(10)], ResponseConfig(), 0.1)
    assert np.all(np.isfinite(flat.utility))


@pytest.mark.parametrize(
    ("family", "user_type"),
    [
        ("g1_attributes", "unimodal"),
        ("g1_attributes", "multimodal"),
        ("g1_attributes", "drifting"),
        ("g2_heldout", "unimodal"),
        ("g2_heldout", "multimodal"),
        ("g2_heldout", "text_persona"),
        ("g2_heldout", "drifting"),
        ("g2_heldout", "noisy_20"),
        ("g2_heldout", "fatigued"),
        ("g2_heldout", "position_biased"),
        ("g3_inspace", "unimodal"),
        ("g3_inspace", "multimodal"),
    ],
)
def test_factory_users(
    bundle: EvalBundle, users_cfg: UsersConfig, family: str, user_type: str
) -> None:
    f = UserFactory(bundle, users_cfg, ResponseConfig(), space="hybrid")
    u = f.make(family, user_type, 0)
    again = UserFactory(bundle, users_cfg, ResponseConfig(), space="hybrid").make(
        family, user_type, 0
    )
    assert u.seed == again.seed
    assert u.spec == again.spec
    np.testing.assert_array_equal(u.truth.utility, again.truth.utility)
    assert u.spec["family"] == family
    assert u.spec["user_type"] == user_type
    json.dumps(u.spec)  # JSON-serializable spec
    assert u.truth.relevant.any()
    if user_type == "multimodal":
        assert u.n_modes in (2, 3)
    if user_type == "drifting":
        assert u.drift_at is not None
        assert u.drift_truth is not None
        assert u.truth_at(u.drift_at - 1) is u.truth
        assert u.truth_at(u.drift_at) is u.drift_truth
        assert u.final_truth() is u.drift_truth
    else:
        assert u.final_truth() is u.truth
    if user_type == "noisy_20":
        assert u.epsilon == 0.2
    assert u.fatigued == (user_type == "fatigued")
    assert (u.position_bias > 0) == (user_type == "position_biased")
    other = f.make(family, user_type, 1)
    assert other.seed != u.seed


def test_g1_relevant_set_size_and_disjoint_modes(
    bundle: EvalBundle, users_cfg: UsersConfig
) -> None:
    f = UserFactory(bundle, users_cfg, ResponseConfig())
    for i in range(10):
        u = f.make("g1_attributes", "multimodal", i)
        assert u.truth.relevant.sum() >= users_cfg.g1_min_relevant
        toks = [set(m["tokens"]) for m in u.spec["modes"]]
        for a in range(len(toks)):
            for b in range(a + 1, len(toks)):
                assert not toks[a] & toks[b]


def test_tuning_and_evaluation_splits_differ(bundle: EvalBundle, users_cfg: UsersConfig) -> None:
    ev = UserFactory(bundle, users_cfg, ResponseConfig())
    tu = UserFactory(bundle, replace(users_cfg, split="tuning"), ResponseConfig())
    assert ev.split_index == 1
    assert tu.split_index == 0
    feasible = ev.attribute_index.feasible
    assert not set(feasible["tuning"]) & set(feasible["evaluation"])
    a, b = ev.make("g1_attributes", "unimodal", 0), tu.make("g1_attributes", "unimodal", 0)
    assert a.seed != b.seed
    assert tuple(a.spec["modes"][0]["tokens"]) in feasible["evaluation"]
    assert tuple(b.spec["modes"][0]["tokens"]) in feasible["tuning"]
    pe, pt = ev.personas(), tu.personas()
    assert pe is not None
    assert pt is not None
    assert not set(pe[1]) & set(pt[1])


def test_personas_missing(bundle: EvalBundle, users_cfg: UsersConfig) -> None:
    nb = EvalBundle(
        ids=bundle.ids,
        embeddings=bundle.embeddings,
        cluster=bundle.cluster,
        attributes=bundle.attributes,
        manifest={**bundle.manifest, "personas": None},
        extras={},
    )
    f = UserFactory(nb, users_cfg, ResponseConfig())
    assert f.personas() is None
    with pytest.raises(ValueError, match="persona"):
        f.make("g2_heldout", "text_persona", 0)


def test_infeasible_g1_raises(bundle: EvalBundle, users_cfg: UsersConfig) -> None:
    f = UserFactory(bundle, replace(users_cfg, g1_min_support=10**6), ResponseConfig())
    with pytest.raises(ValueError, match="feasible"):
        f.make("g1_attributes", "unimodal", 0)
    g = UserFactory(
        bundle, replace(users_cfg, g1_min_relevant=10**6, g1_max_resamples=2), ResponseConfig()
    )
    with pytest.raises(ValueError, match="relevant set"):
        g.make("g1_attributes", "unimodal", 0)
