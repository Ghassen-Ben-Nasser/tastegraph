from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from tastegraph_eval.config import ResponseConfig
from tastegraph_eval.responses import Responder, keyed_uniform, sigmoid
from tastegraph_eval.users import SimUser
from tastegraph_ml.types import FeedVerdict, PairOutcome, SwipeVerdict

MakeUser = Callable[..., SimUser]

N = 6000
IDS = [f"i{j}" for j in range(N)]


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values)


def test_keyed_uniform_and_sigmoid() -> None:
    a = keyed_uniform(1, "like", "x")
    assert a == keyed_uniform(1, "like", "x")
    assert a != keyed_uniform(2, "like", "x")
    draws = [keyed_uniform(0, "p", str(i)) for i in range(5000)]
    assert min(draws) >= 0.0
    assert max(draws) < 1.0
    assert np.mean(draws) == pytest.approx(0.5, abs=0.02)
    assert sigmoid(0.0) == 0.5
    assert sigmoid(800.0) == 1.0
    assert sigmoid(-800.0) == pytest.approx(0.0)
    assert sigmoid(-2.0) == pytest.approx(1 / (1 + math.e**2))


def test_swipe_like_and_skip_probabilities(make_user: MakeUser) -> None:
    # u = 1, tau = 0, T = 1 -> p = sigma(1) = 0.731; skip = 0.15 * (1 - |2p - 1|)
    user = make_user(np.ones(N), tau=0.0, temperature=1.0)
    cfg = ResponseConfig(skip_rate=0.15)
    r = Responder(user, 0, cfg, IDS)
    p = sigmoid(1.0)
    assert r.like_prob(0, 0) == pytest.approx(p)
    out = [r.swipe(j, j) for j in range(N)]
    skip = 0.15 * (1 - abs(2 * p - 1))
    assert _rate([o is SwipeVerdict.SKIP for o in out]) == pytest.approx(skip, abs=0.015)
    answered = [o for o in out if o is not SwipeVerdict.SKIP]
    assert _rate([o is SwipeVerdict.LIKE for o in answered]) == pytest.approx(p, abs=0.025)


def test_noise_flips_and_fatigue(make_user: MakeUser) -> None:
    # p ~ 1 for every item; with eps = 0.2 about 20% of answers become dislikes.
    user = make_user(np.full(N, 50.0), epsilon=0.2)
    r = Responder(user, 0, ResponseConfig(skip_rate=0.0), IDS)
    out = [r.swipe(j, j) for j in range(N)]
    assert _rate([o is SwipeVerdict.DISLIKE for o in out]) == pytest.approx(0.2, abs=0.02)
    cfg = ResponseConfig()
    tired = Responder(make_user(np.ones(4), fatigued=True), 0, cfg, IDS[:4])
    assert tired.epsilon(0) == pytest.approx(cfg.fatigue_eps0)
    assert tired.epsilon(10_000) == pytest.approx(cfg.fatigue_eps_max)
    truth = tired.user.truth
    assert tired.temperature(truth, 0) == pytest.approx(truth.temperature)
    assert tired.temperature(truth, 10_000) == pytest.approx(
        truth.temperature * cfg.fatigue_temperature_factor
    )
    plain = Responder(make_user(np.ones(4)), 0, cfg, IDS[:4])
    assert plain.temperature(truth, 50) == truth.temperature


def test_pair_semantics(make_user: MakeUser) -> None:
    cfg = ResponseConfig(both_rate=0.5, neither_rate=0.7)
    hi = make_user(np.full(N, 50.0))
    r = Responder(hi, 0, cfg, IDS)
    out = [r.pair(2 * j, 2 * j + 1, j) for j in range(N // 2)]
    assert _rate([o is PairOutcome.BOTH for o in out]) == pytest.approx(0.5, abs=0.04)
    assert PairOutcome.NEITHER not in out
    lo = Responder(make_user(np.full(N, -50.0)), 0, cfg, IDS)
    out = [lo.pair(2 * j, 2 * j + 1, j) for j in range(N // 2)]
    assert _rate([o is PairOutcome.NEITHER for o in out]) == pytest.approx(0.7, abs=0.04)
    # Exactly one liked -> always choose it.
    u = np.where(np.arange(N) % 2 == 0, 50.0, -50.0)
    one = Responder(make_user(u), 0, cfg, IDS)
    assert all(one.pair(2 * j, 2 * j + 1, j) is PairOutcome.LEFT for j in range(200))
    assert all(one.pair(2 * j + 1, 2 * j, j) is PairOutcome.RIGHT for j in range(200))


def test_pair_bt_choice_and_position_bias(make_user: MakeUser) -> None:
    # Both liked, never "both": BT choice with P(left) = sigma((u_l - u_r) / T).
    cfg = ResponseConfig(both_rate=0.0)
    u = np.where(np.arange(N) % 2 == 0, 51.0, 50.0)
    r = Responder(make_user(u, temperature=1.0), 0, cfg, IDS)
    out = [r.pair(2 * j, 2 * j + 1, j) for j in range(N // 2)]
    assert _rate([o is PairOutcome.LEFT for o in out]) == pytest.approx(sigmoid(1.0), abs=0.03)
    # Same pair shown either way round -> same underlying choice (sorted-pair keying).
    flipped = [r.pair(2 * j + 1, 2 * j, j) for j in range(N // 2)]
    swap = {PairOutcome.LEFT: PairOutcome.RIGHT, PairOutcome.RIGHT: PairOutcome.LEFT}
    assert [swap[o] for o in flipped] == out
    # Position bias pushes toward the left on equal utilities.
    eq = np.full(N, 50.0)
    biased = Responder(make_user(eq, temperature=1.0, position_bias=1.0), 0, cfg, IDS)
    out = [biased.pair(2 * j, 2 * j + 1, j) for j in range(N // 2)]
    assert _rate([o is PairOutcome.LEFT for o in out]) == pytest.approx(sigmoid(1.0), abs=0.03)
    noisy = Responder(make_user(np.full(N, 50.0), epsilon=1.0), 0, ResponseConfig(), IDS)
    assert {noisy.pair(0, 1, 0), noisy.pair(2, 3, 1)} <= {
        PairOutcome.NEITHER,
        PairOutcome.LEFT,
        PairOutcome.RIGHT,
    }


def test_grid_and_feed(make_user: MakeUser) -> None:
    u = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.4, 0.3, 0.2] + [-50.0] * 9)
    user = make_user(u * 20, tau=0.0)
    r = Responder(user, 0, ResponseConfig(max_grid_picks=4), IDS[:18])
    picked = r.grid([8, 7, 6, 5, 4, 3, 2, 1, 0], 0)
    assert picked == [3, 2, 1, 0]  # four best, in display order
    assert r.grid(list(range(9, 18)), 1) == []
    flip_all = Responder(make_user(u * 20, epsilon=1.0), 0, ResponseConfig(), IDS[:18])
    assert len(flip_all.grid(list(range(9, 18)), 0)) == 4
    hi = Responder(make_user(np.full(N, 50.0)), 0, ResponseConfig(), IDS)
    assert all(hi.feed(j, j) is FeedVerdict.SAVE for j in range(100))  # p^2 ~ 1
    mid = Responder(make_user(np.zeros(N)), 0, ResponseConfig(), IDS)
    out = [mid.feed(j, j) for j in range(N)]
    assert _rate([o is FeedVerdict.SAVE for o in out]) == pytest.approx(0.25, abs=0.02)
    assert _rate([o is FeedVerdict.DISLIKE for o in out]) == pytest.approx(0.5, abs=0.02)


def test_common_random_numbers_and_replicates(make_user: MakeUser) -> None:
    user = make_user(np.zeros(N))
    a = Responder(user, 0, ResponseConfig(), IDS)
    b = Responder(user, 0, ResponseConfig(), IDS)
    c = Responder(user, 1, ResponseConfig(), IDS)
    sa = [a.swipe(j, 0) for j in range(300)]
    assert sa == [b.swipe(j, 0) for j in range(300)]
    assert sa != [c.swipe(j, 0) for j in range(300)]
