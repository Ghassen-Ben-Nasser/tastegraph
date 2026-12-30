"""Probabilistic response model of a simulated designer (ADR-0007, "Response model").

``p_i = sigma((u_i - tau) / T)``. Answers follow the product's semantics (ADR-0004): "both" =
both items above the acceptance threshold, "neither" = both below, skip is not evidence.

Common random numbers: every base draw is a keyed uniform, a pure function of
``(session seed, purpose, key)``. Base Bernoulli draws are keyed by item id (or the sorted
pair), noise flips by the interaction index ``t``. Two strategies that show the same item to the
same user at the same replicate therefore get the same answer, which reduces the variance of
paired comparisons.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

from tastegraph_eval.config import ResponseConfig
from tastegraph_eval.users import SimUser, Truth
from tastegraph_ml.types import FeedVerdict, PairOutcome, SwipeVerdict

__all__ = ["Responder", "keyed_uniform", "sigmoid"]

_SCALE = float(2**64)


def keyed_uniform(seed: int, purpose: str, key: str) -> float:
    """A uniform draw in ``[0, 1)`` that is a pure function of its arguments."""
    digest = hashlib.blake2b(f"{seed}|{purpose}|{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") / _SCALE


def sigmoid(x: float) -> float:
    """Numerically safe logistic function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass(frozen=True, eq=False)
class Responder:
    """Answers swipes, pairs, grids and feed cards for one (user, replicate) session.

    Args:
        user: The simulated designer.
        replicate: Replicate index; changes every draw but not the hidden taste.
        cfg: Response-model parameters.
        item_ids: Catalog ids, row-aligned with the truth arrays.
    """

    user: SimUser
    replicate: int
    cfg: ResponseConfig
    item_ids: Sequence[str]

    @property
    def seed(self) -> int:
        """The session's draw seed."""
        return self.user.seed * 1009 + self.replicate

    def _u(self, purpose: str, key: str) -> float:
        return keyed_uniform(self.seed, purpose, key)

    def epsilon(self, t: int) -> float:
        """Flip probability at interaction ``t`` (fatigue raises it towards ``eps_max``)."""
        if self.user.fatigued:
            c = self.cfg
            return c.fatigue_eps0 + (c.fatigue_eps_max - c.fatigue_eps0) * (
                1.0 - math.exp(-t / c.fatigue_kappa)
            )
        return self.user.epsilon

    def temperature(self, truth: Truth, t: int) -> float:
        """Logistic temperature at interaction ``t`` (fatigue raises it the same way)."""
        if not self.user.fatigued:
            return truth.temperature
        growth = 1.0 - math.exp(-t / self.cfg.fatigue_kappa)
        return truth.temperature * (1.0 + (self.cfg.fatigue_temperature_factor - 1.0) * growth)

    def like_prob(self, row: int, t: int, bias: float = 0.0) -> float:
        """``p = sigma((u - tau)/T + bias)`` of catalog row ``row`` at interaction ``t``."""
        truth = self.user.truth_at(t)
        temp = self.temperature(truth, t)
        return sigmoid((float(truth.utility[row]) - truth.tau) / temp + bias)

    def _flip(self, t: int, sub: str = "") -> bool:
        eps = self.epsilon(t)
        return eps > 0.0 and self._u("flip", f"{t}:{sub}") < eps

    def _liked(self, row: int, t: int, bias: float = 0.0) -> bool:
        return self._u("like", self.item_ids[row]) < self.like_prob(row, t, bias)

    def swipe(self, row: int, t: int) -> SwipeVerdict:
        """Like / dislike / skip one card. Skip prob = ``s * (1 - |2p - 1|)``; skips never flip."""
        p = self.like_prob(row, t)
        key = self.item_ids[row]
        if self._u("skip", key) < self.cfg.skip_rate * (1.0 - abs(2.0 * p - 1.0)):
            return SwipeVerdict.SKIP
        liked = self._liked(row, t)
        if self._flip(t):
            liked = not liked
        return SwipeVerdict.LIKE if liked else SwipeVerdict.DISLIKE

    def pair(self, left: int, right: int, t: int) -> PairOutcome:
        """Left / right / both / neither (ADR-0007 pair model; position bias on the left)."""
        truth = self.user.truth_at(t)
        temp = self.temperature(truth, t)
        bias = self.user.position_bias / temp
        like_l = self._liked(left, t, bias)
        like_r = self._liked(right, t)
        a, b = sorted((self.item_ids[left], self.item_ids[right]))
        pair_key = f"{a}|{b}"
        if like_l != like_r:
            outcome = PairOutcome.LEFT if like_l else PairOutcome.RIGHT
        else:
            rate = self.cfg.both_rate if like_l else self.cfg.neither_rate
            if self._u("tie", pair_key) < rate:
                outcome = PairOutcome.BOTH if like_l else PairOutcome.NEITHER
            else:
                diff = float(truth.utility[left] - truth.utility[right])
                p_left = sigmoid(diff / temp + bias)
                # The BT draw is keyed by the sorted pair; orient it so the same pair shown
                # either way round gets the same underlying draw.
                u = self._u("bt", pair_key)
                left_is_a = self.item_ids[left] == a
                pick_left = (u < p_left) if left_is_a else (1.0 - u < p_left)
                outcome = PairOutcome.LEFT if pick_left else PairOutcome.RIGHT
        if self._flip(t):
            outcome = {
                PairOutcome.LEFT: PairOutcome.RIGHT,
                PairOutcome.RIGHT: PairOutcome.LEFT,
                PairOutcome.BOTH: PairOutcome.NEITHER,
                PairOutcome.NEITHER: PairOutcome.BOTH,
            }[outcome]
        return outcome

    def grid(self, rows: Sequence[int], t: int) -> list[int]:
        """Rows picked from a grid: independent ``Bern(p)``, noise flips per cell, then at most
        ``max_grid_picks`` kept (highest utility first). A zero-pick grid is valid."""
        truth = self.user.truth_at(t)
        picked: list[int] = []
        for j, row in enumerate(rows):
            liked = self._liked(row, t)
            if self._flip(t, f"cell{j}"):
                liked = not liked
            if liked:
                picked.append(row)
        if len(picked) > self.cfg.max_grid_picks:
            picked.sort(key=lambda r: (-float(truth.utility[r]), r))
            picked = picked[: self.cfg.max_grid_picks]
        order = {r: j for j, r in enumerate(rows)}
        return sorted(picked, key=order.__getitem__)

    def feed(self, row: int, t: int) -> FeedVerdict:
        """Like / dislike a recommended card; a like becomes a save with prob ``p`` (so
        ``P(save) = p^2``)."""
        p = self.like_prob(row, t)
        liked = self._liked(row, t)
        if self._flip(t):
            liked = not liked
        if not liked:
            return FeedVerdict.DISLIKE
        return FeedVerdict.SAVE if self._u("save", self.item_ids[row]) < p else FeedVerdict.LIKE
