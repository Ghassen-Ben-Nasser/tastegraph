"""ADR-0007 threat 3 (missing != disliked): the kNN imputation sensitivity option.

Checked against hand-computed neighbourhoods, so imputing known values, voting over the wrong
space, ignoring k, imputing colour "multi" or not wiring the option into the G1 index fails a
test.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_eval.bundle import HELDOUT_SPACE, EvalBundle, ItemAttributes
from tastegraph_eval.config import ConfigError, ResponseConfig, UsersConfig, parse_config
from tastegraph_eval.users import (
    AttributeIndex,
    UserFactory,
    field_tokens,
    imputed_tokens,
    item_tokens,
)


def _unit(rows: list[list[float]]) -> np.ndarray:
    x = np.asarray(rows, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_field_tokens_distinguish_missing_from_known_without_token() -> None:
    a = ItemAttributes("chair", material_bucket="Stone", color="multi", brand="Stone & Beam")
    assert field_tokens(a) == {"material": None, "color": "", "style": None}
    b = ItemAttributes("chair", material_bucket="wood", color="Gray", style="Modern")
    assert field_tokens(b) == {
        "material": "material=wood",
        "color": "color=grey",
        "style": "style=modern",
    }
    for attr in (a, b, ItemAttributes("x")):
        assert item_tokens(attr) == frozenset(t for t in field_tokens(attr).values() if t)


def test_imputation_by_hand() -> None:
    attrs = [
        ItemAttributes("c", material_bucket="wood", color="black"),  # 0 near 4
        ItemAttributes("c", material_bucket="wood", color="multi"),  # 1 near 4, colour known
        ItemAttributes("c", material_bucket="metal", color="white"),  # 2 far
        ItemAttributes("c", material_bucket="metal", color="white"),  # 3 far
        ItemAttributes("c"),  # 4: everything missing
        ItemAttributes("c", color="multi"),  # 5: colour known (multi), material missing
    ]
    emb = _unit([[1, 0.1, 0], [1, 0.2, 0], [0, 1, 0.1], [0, 1, 0.2], [1, 0.15, 0], [0.1, 1, 0.15]])
    out = imputed_tokens(attrs, emb, k=2)
    # known values never change
    for i in range(4):
        assert out[i] == item_tokens(attrs[i])
    # item 4: material from {0, 1} = wood; colour donors exclude "multi" item 1 -> {0, 2}/{0, 3}:
    # nearest donors by cosine are 0 (black) then 2 or 3 (white): a tie broken by similarity
    assert "material=wood" in out[4]
    assert out[4] & {"color=black", "color=white"}
    assert not any(t.startswith("style=") for t in out[4])  # nobody has a style
    # item 5: colour stays untokenised (multi is known); material from its neighbours 2, 3
    assert out[5] == frozenset({"material=metal"})
    # k = 1: item 4's colour is its single nearest colour donor, item 0
    assert "color=black" in imputed_tokens(attrs, emb, k=1)[4]


def test_majority_beats_similarity() -> None:
    attrs = [
        ItemAttributes("c", style="modern"),
        ItemAttributes("c", style="rustic"),
        ItemAttributes("c", style="rustic"),
        ItemAttributes("c"),
    ]
    emb = _unit([[1, 0.0], [1, 0.4], [1, 0.5], [1, 0.01]])
    assert imputed_tokens(attrs, emb, k=3)[3] == frozenset({"style=rustic"})
    assert imputed_tokens(attrs, emb, k=1)[3] == frozenset({"style=modern"})


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), k=st.integers(1, 8), p_missing=st.floats(0.0, 0.8))
def test_imputation_only_adds_one_token_per_missing_field(
    seed: int, k: int, p_missing: float
) -> None:
    rng = np.random.default_rng(seed)
    n = 30
    mats, cols, stys = ["wood", "metal"], ["black", "white", "multi"], ["modern", "rustic"]
    attrs = [
        ItemAttributes(
            "c",
            material_bucket=None if rng.random() < p_missing else mats[rng.integers(2)],
            color=None if rng.random() < p_missing else cols[rng.integers(3)],
            style=None if rng.random() < p_missing else stys[rng.integers(2)],
        )
        for _ in range(n)
    ]
    emb = rng.standard_normal((n, 6))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    out = imputed_tokens(attrs, emb, k)
    assert out == imputed_tokens(attrs, emb, k)  # deterministic
    for a, toks in zip(attrs, out, strict=True):
        known = field_tokens(a)
        assert item_tokens(a) <= toks
        for field in ("material", "color", "style"):
            mine = {t for t in toks if t.startswith(f"{field}=")}
            if known[field] is None:
                has_donor = any(field_tokens(b)[field] for b in attrs)
                assert len(mine) == (1 if has_donor else 0)
            elif known[field] == "":
                assert not mine
            else:
                assert mine == {known[field]}


def test_option_is_wired_into_the_g1_index(bundle: EvalBundle, users_cfg: UsersConfig) -> None:
    plain = UserFactory(bundle, users_cfg, ResponseConfig())
    knn_cfg = replace(users_cfg, g1_impute="knn", g1_impute_k=5)
    knn = UserFactory(bundle, knn_cfg, ResponseConfig())
    expect = AttributeIndex.build(
        bundle.attributes,
        users_cfg.g1_min_support,
        imputed_tokens(bundle.attributes, bundle.embeddings[HELDOUT_SPACE], 5),
    )
    assert set(knn.attribute_index.masks) == set(expect.masks)
    for tok, mask in expect.masks.items():
        np.testing.assert_array_equal(knn.attribute_index.masks[tok], mask)
    missing = sum(1 for a in bundle.attributes if field_tokens(a)["material"] is None)
    assert missing > 0  # the synthetic bundle leaves values missing, so imputation matters
    n_plain = sum(int(m.sum()) for m in plain.attribute_index.masks.values())
    n_knn = sum(int(m.sum()) for m in knn.attribute_index.masks.values())
    assert n_knn > n_plain


def test_config_validation() -> None:
    base = {"name": "x", "runs": [{"name": "main"}]}
    cfg = parse_config({**base, "users": {"g1_impute": "knn", "g1_impute_k": 7}})
    assert cfg.users.g1_impute == "knn"
    assert cfg.users.g1_impute_k == 7
    assert parse_config(base).users.g1_impute == "none"
    for bad in ({"g1_impute": "mean"}, {"g1_impute_k": 0}, {"g1_impute_k": True}):
        with pytest.raises(ConfigError, match="g1_impute"):
            parse_config({**base, "users": bad})
