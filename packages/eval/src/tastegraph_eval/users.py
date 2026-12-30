"""Simulated designers with hidden ground-truth taste (ADR-0007).

Three families, reported separately and never blended:

* ``g1_attributes`` (G1): utilities over ABO metadata tokens (material / colour / style);
  raw utility in ``[-0.5, 1]``, threshold ``tau = 0.5``, temperature ``T = 0.1``.
* ``g2_heldout`` (G2): taste directions in the held-out CLIP B/32 space, which no strategy ever
  runs in (the honest dense test). Utilities are z-scored per user.
* ``g3_inspace`` (G3): the same generators inside the tested strategy's own space. An **upper
  bound** only: a strategy is graded on its own geometry.

User *types* are base shapes x behaviour modifiers (unimodal, multimodal, text persona, noisy,
fatigued, drifting, position-biased). Every user is fully determined by
``(root_seed, split, family, type, index)`` and serializes to a JSON spec.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.cluster.vq import kmeans2

from tastegraph_eval.bundle import HELDOUT_SPACE, EvalBundle, ItemAttributes
from tastegraph_eval.config import FAMILIES, USER_TYPES, ResponseConfig, UsersConfig

__all__ = [
    "G1_FIELDS",
    "AttributeIndex",
    "SimUser",
    "Truth",
    "UserFactory",
    "dense_truth",
    "field_tokens",
    "g1_truth",
    "imputed_tokens",
    "item_tokens",
    "stable_parity",
    "taste_group",
]

F64 = NDArray[np.float64]
BoolArr = NDArray[np.bool_]
G1_DISLIKE_WEIGHT = -0.5
_NOISY = {"noisy_05": 0.05, "noisy_10": 0.10, "noisy_20": 0.20}


def stable_parity(text: str) -> int:
    """0 or 1 from a stable hash of ``text`` (used for the tuning / evaluation split)."""
    return hashlib.blake2b(text.encode(), digest_size=8).digest()[0] & 1


G1_FIELDS: tuple[str, ...] = ("material", "color", "style")
_KNOWN_NO_TOKEN = ""  # a value that is present but gives no token (colour "multi")


def field_tokens(attr: ItemAttributes) -> dict[str, str | None]:
    """Per G1 field: its token, ``""`` if the value is known but gives no token, None if missing.

    Colour ``gray`` is merged into ``grey`` and ``multi`` gives no token; the Stone & Beam
    ``material == "stone"`` brand leak is treated as missing (ADR-0007).
    """
    material = (attr.material_bucket or "").strip().lower()
    if material == "stone" and "stone & beam" in (attr.brand or "").lower():
        material = ""
    color = (attr.color or "").strip().lower().replace("gray", "grey")
    style = (attr.style or "").strip().lower()
    return {
        "material": f"material={material}" if material else None,
        "color": (_KNOWN_NO_TOKEN if color == "multi" else f"color={color}") if color else None,
        "style": f"style={style}" if style else None,
    }


def item_tokens(attr: ItemAttributes) -> frozenset[str]:
    """Visual attribute tokens of one item (missing values contribute no token).

    Colour ``gray`` is merged into ``grey`` and ``multi`` is dropped; the Stone & Beam
    ``material == "stone"`` brand leak is treated as missing (ADR-0007).
    """
    return frozenset(t for t in field_tokens(attr).values() if t)


def imputed_tokens(
    attributes: Sequence[ItemAttributes], embeddings: NDArray[np.floating[Any]], k: int
) -> list[frozenset[str]]:
    """Item tokens with every *missing* field imputed by its ``k`` nearest donors (threat 3).

    For each field, the donors are the items whose value is known (``multi`` counts as known
    and is never imputed nor donated as a token). A missing value becomes the majority token
    among the ``k`` most cosine-similar donors in ``embeddings`` (the held-out CLIP space, which
    no tested strategy sees). Ties: larger summed similarity, then the token string. Known
    values are never changed. Deterministic.
    """
    per_item = [field_tokens(a) for a in attributes]
    out = [set(t for t in f.values() if t) for f in per_item]
    x = np.asarray(embeddings, dtype=np.float64)
    for name in G1_FIELDS:
        donors = np.asarray([i for i, f in enumerate(per_item) if f[name]], dtype=np.int64)
        missing = [i for i, f in enumerate(per_item) if f[name] is None]
        if donors.size == 0 or not missing:
            continue
        values = [per_item[int(d)][name] for d in donors]
        kk = min(k, donors.size)
        sims = x[missing] @ x[donors].T
        near = np.argsort(-sims, axis=1, kind="stable")[:, :kk]
        for row, i in enumerate(missing):
            votes: dict[str, list[float]] = {}
            for j in near[row]:
                tok = values[int(j)]
                assert tok is not None  # donors have a known token  # noqa: S101
                votes.setdefault(tok, [0.0, 0.0])
                votes[tok][0] += 1.0
                votes[tok][1] += float(sims[row, j])
            best = min(votes, key=lambda t: (-votes[t][0], -votes[t][1], t))
            out[i].add(best)
    return [frozenset(t) for t in out]


@dataclass(frozen=True, eq=False)
class Truth:
    """Hidden ground truth of a user at one point of the session.

    Attributes:
        utility: Response utility per item (G1 raw, dense z-scored).
        tau: Acceptance threshold on ``utility``.
        temperature: Logistic temperature.
        gains: Graded NDCG gains per item.
        relevant: The hidden relevant set (mask).
        mode_relevant: One relevant mask per hidden mode (facet recovery).
    """

    utility: F64
    tau: float
    temperature: float
    gains: F64
    relevant: BoolArr
    mode_relevant: tuple[BoolArr, ...]

    def like_prob(self, temperature: float | None = None) -> F64:
        """``sigma((u - tau) / T)`` for every item."""
        t = self.temperature if temperature is None else temperature
        z = np.clip((self.utility - self.tau) / t, -60.0, 60.0)
        return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class SimUser:
    """A simulated designer: hidden truth plus behaviour modifiers."""

    user_id: str
    family: str
    user_type: str
    seed: int
    truth: Truth
    spec: dict[str, Any]
    epsilon: float = 0.0
    fatigued: bool = False
    position_bias: float = 0.0
    drift_at: int | None = None
    drift_truth: Truth | None = None
    resamples: int = 0

    @property
    def n_modes(self) -> int:
        """Number of hidden modes before any drift."""
        return len(self.truth.mode_relevant)

    def truth_at(self, t: int) -> Truth:
        """The truth governing interaction ``t`` (0-based) and metrics after ``t`` answers."""
        if self.drift_truth is not None and self.drift_at is not None and t >= self.drift_at:
            return self.drift_truth
        return self.truth

    def final_truth(self) -> Truth:
        """The truth at the end of the session."""
        return self.drift_truth if self.drift_truth is not None else self.truth


# ----------------------------------------------------------------------------------- G1


@dataclass(frozen=True, eq=False)
class AttributeIndex:
    """Token masks and the feasible constraint sets of a catalog (G1)."""

    masks: dict[str, BoolArr]
    feasible: dict[str, tuple[tuple[str, ...], ...]]  # split -> constraint sets
    singles: tuple[str, ...]

    @classmethod
    def build(
        cls,
        attributes: Sequence[ItemAttributes],
        min_support: int,
        tokens: Sequence[frozenset[str]] | None = None,
    ) -> AttributeIndex:
        """Index tokens; feasible sets are single tokens and cross-field pairs with
        ``>= min_support`` items, split 50/50 by a stable hash of the canonical string.

        ``tokens`` overrides :func:`item_tokens` per item (the imputation sensitivity run).
        """
        tokens = list(tokens) if tokens is not None else [item_tokens(a) for a in attributes]
        vocab = sorted({t for ts in tokens for t in ts})
        masks = {t: np.array([t in ts for ts in tokens], dtype=np.bool_) for t in vocab}
        singles = tuple(t for t in vocab if int(masks[t].sum()) >= min_support)
        sets: list[tuple[str, ...]] = [(t,) for t in singles]
        for i, a in enumerate(singles):
            for b in singles[i + 1 :]:
                if a.split("=")[0] == b.split("=")[0]:
                    continue
                if int((masks[a] & masks[b]).sum()) >= min_support:
                    sets.append((a, b))
        feasible: dict[str, list[tuple[str, ...]]] = {"tuning": [], "evaluation": []}
        for s in sets:
            split = "evaluation" if stable_parity("&".join(s)) else "tuning"
            feasible[split].append(s)
        return cls(
            masks=masks,
            feasible={k: tuple(v) for k, v in feasible.items()},
            singles=singles,
        )


def g1_truth(
    index: AttributeIndex,
    modes: Sequence[tuple[tuple[str, ...], Sequence[float]]],
    disliked: str | None,
    resp: ResponseConfig,
) -> Truth:
    """G1 truth: ``u = max_m sum_a w_a 1[token_a] - 0.5 * 1[disliked]``.

    Relevant = full match of some mode and no disliked token; gains 3 (full) / 1 (u >= 0.5).
    """
    n = next(iter(index.masks.values())).shape[0]
    dis = index.masks[disliked] if disliked else np.zeros(n, dtype=np.bool_)
    mode_u = []
    mode_rel = []
    for tokens, weights in modes:
        u = np.zeros(n, dtype=np.float64)
        full = np.ones(n, dtype=np.bool_)
        for tok, w in zip(tokens, weights, strict=True):
            u += float(w) * index.masks[tok]
            full &= index.masks[tok]
        mode_u.append(u)
        mode_rel.append(full & ~dis)
    utility = np.max(np.stack(mode_u), axis=0) + G1_DISLIKE_WEIGHT * dis
    relevant = np.any(np.stack(mode_rel), axis=0)
    gains = np.where(relevant, 3.0, np.where(utility >= 0.5, 1.0, 0.0))
    return Truth(
        utility=utility,
        tau=resp.g1_tau,
        temperature=resp.g1_temperature,
        gains=gains,
        relevant=relevant,
        mode_relevant=tuple(mode_rel),
    )


# -------------------------------------------------------------------------------- dense


def _zscore(x: F64) -> F64:
    sd = float(x.std())
    return (x - x.mean()) / (sd if sd > 0 else 1.0)


def _top_mask(x: F64, fraction: float) -> BoolArr:
    k = max(1, round(fraction * x.shape[0]))
    order = np.argsort(-x, kind="stable")
    mask = np.zeros(x.shape[0], dtype=np.bool_)
    mask[order[:k]] = True
    return mask


def dense_truth(mode_utils: Sequence[F64], resp: ResponseConfig, relevant_fraction: float) -> Truth:
    """Dense (G2 / G3) truth from per-mode raw utilities (cosines).

    ``u = z(max_m u_m)``; tau = per-user percentile; relevant = top ``relevant_fraction``;
    gains 3 / 2 / 1 for the top 1% / 2.5% / ``relevant_fraction``.
    """
    raw = np.max(np.stack(mode_utils), axis=0)
    z = _zscore(raw)
    return _dense_from_z(z, [np.asarray(u) for u in mode_utils], resp, relevant_fraction)


def _dense_from_z(
    z: F64, mode_utils: Sequence[F64], resp: ResponseConfig, fraction: float
) -> Truth:
    relevant = _top_mask(z, fraction)
    gains = np.where(
        _top_mask(z, min(fraction, 0.01)),
        3.0,
        np.where(_top_mask(z, min(fraction, 0.025)), 2.0, np.where(relevant, 1.0, 0.0)),
    )
    return Truth(
        utility=z,
        tau=float(np.percentile(z, resp.dense_tau_percentile)),
        temperature=resp.dense_temperature,
        gains=gains,
        relevant=relevant,
        mode_relevant=tuple(_top_mask(u, fraction) for u in mode_utils),
    )


def _unit(v: F64) -> F64:
    return v / max(float(np.linalg.norm(v)), 1e-12)


@dataclass(eq=False)
class _DenseSpace:
    emb: F64
    clusters: dict[str, tuple[NDArray[np.int64], ...]]  # split -> member arrays


def _dense_space(emb: NDArray[np.float32], k: int) -> _DenseSpace:
    x = emb.astype(np.float64)
    k = max(2, min(k, x.shape[0] // 3))
    _, labels = kmeans2(x, k, seed=np.random.default_rng(12345), minit="++")
    clusters: dict[str, list[NDArray[np.int64]]] = {"tuning": [], "evaluation": []}
    for c in range(k):
        members = np.flatnonzero(labels == c).astype(np.int64)
        if members.size >= 3:
            clusters["evaluation" if c % 2 else "tuning"].append(members)
    return _DenseSpace(emb=x, clusters={s: tuple(v) for s, v in clusters.items()})


# ------------------------------------------------------------------------------ factory


@dataclass(eq=False)
class UserFactory:
    """Deterministic generator of :class:`SimUser` over one bundle.

    G3 users are generated in ``space`` (the tested strategy's space); G2 users always in the
    held-out CLIP space.
    """

    bundle: EvalBundle
    users: UsersConfig
    responses: ResponseConfig
    space: str = "hybrid"
    _attr: AttributeIndex | None = field(default=None, init=False)
    _dense: dict[str, _DenseSpace] = field(default_factory=dict, init=False)

    @property
    def split_index(self) -> int:
        """0 = tuning, 1 = evaluation (``SeedSequence(root).spawn(2)`` order)."""
        return 1 if self.users.split == "evaluation" else 0

    @property
    def attribute_index(self) -> AttributeIndex:
        """Lazily built G1 index."""
        if self._attr is None:
            tokens = None
            if self.users.g1_impute == "knn":
                tokens = imputed_tokens(
                    self.bundle.attributes,
                    self.bundle.embeddings[HELDOUT_SPACE],
                    self.users.g1_impute_k,
                )
            self._attr = AttributeIndex.build(
                self.bundle.attributes, self.users.g1_min_support, tokens
            )
        return self._attr

    def dense_space(self, family: str) -> _DenseSpace:
        """The held-out (G2) or in-space (G3) embedding with its k-means seed clusters."""
        key = "clip_heldout" if family == "g2_heldout" else self.space
        if key not in self._dense:
            self._dense[key] = _dense_space(
                self.bundle.space_embeddings(key), self.users.dense_kmeans_k
            )
        return self._dense[key]

    def personas(self) -> tuple[F64, tuple[str, ...]] | None:
        """Persona text embeddings of this split, or None when the bundle has none."""
        emb = self.bundle.extras.get("persona_text_emb")
        meta = self.bundle.manifest.get("personas")
        if emb is None or not isinstance(meta, list) or len(meta) != emb.shape[0]:
            return None
        rows = [i for i, p in enumerate(meta) if p.get("split") == self.users.split]
        if not rows:
            return None
        prompts = tuple(str(meta[i].get("prompt", "")) for i in rows)
        return np.asarray(emb[rows], dtype=np.float64), prompts

    def seed_sequence(self, family: str, user_type: str, index: int) -> np.random.SeedSequence:
        """The user's seed sequence: one stream per (split, family, type, index).

        A non-zero ``users.evaluation_salt`` is appended to the spawn key of *evaluation* users
        only (review P3-INT-06): a fresh salt draws new evaluation users from the same
        evaluation taste pool, and leaves the tuning users and the unsalted streams unchanged.
        """
        key: tuple[int, ...] = (
            self.split_index,
            FAMILIES.index(family),
            USER_TYPES.index(user_type),
            index,
        )
        if self.users.evaluation_salt and self.users.split == "evaluation":
            key = (*key, self.users.evaluation_salt)
        return np.random.SeedSequence(self.users.root_seed, spawn_key=key)

    def make(self, family: str, user_type: str, index: int) -> SimUser:
        """Generate user ``index`` of ``(family, user_type)``."""
        ss = self.seed_sequence(family, user_type, index)
        seed = int(ss.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1))
        rng = np.random.default_rng(ss)
        n_modes = int(rng.integers(2, 4)) if user_type == "multimodal" else 1
        if family == "g1_attributes":
            truth, spec, resamples = self._g1(rng, n_modes)
        elif user_type == "text_persona":
            truth, spec, resamples = self._persona(rng)
        else:
            truth, spec, resamples = self._dense_user(rng, family, n_modes)
        mods: dict[str, Any] = {}
        drift_at: int | None = None
        drift_truth: Truth | None = None
        if user_type == "drifting":
            lo, hi = self.responses.drift_window
            drift_at = int(rng.integers(lo, hi + 1))
            drift_truth, drift_spec = self._drift(rng, family, truth, spec)
            mods = {"drift_at": drift_at, "drift_to": drift_spec}
        user_id = f"{self.users.split[:4]}-{family}-{user_type}-{index:04d}"
        spec = {
            "user_id": user_id,
            "family": family,
            "user_type": user_type,
            "space": "clip_heldout"
            if family == "g2_heldout"
            else (self.space if family == "g3_inspace" else "attributes"),
            "seed": seed,
            "split": self.users.split,
            **spec,
            **mods,
        }
        return SimUser(
            user_id=user_id,
            family=family,
            user_type=user_type,
            seed=seed,
            truth=truth,
            spec=spec,
            epsilon=_NOISY.get(user_type, 0.0),
            fatigued=user_type == "fatigued",
            position_bias=self.responses.position_bias if user_type == "position_biased" else 0.0,
            drift_at=drift_at,
            drift_truth=drift_truth,
            resamples=resamples,
        )

    # -- G1 ---------------------------------------------------------------------------

    def _g1_modes(
        self, rng: np.random.Generator, n_modes: int, avoid: frozenset[str] = frozenset()
    ) -> list[tuple[tuple[str, ...], list[float]]] | None:
        sets = self.attribute_index.feasible[self.users.split]
        if not sets:
            raise ValueError(f"no feasible G1 constraint sets in the {self.users.split} split")
        used: set[str] = set(avoid)
        modes: list[tuple[tuple[str, ...], list[float]]] = []
        for _ in range(n_modes):
            choices = [s for s in sets if not used.intersection(s)]
            if not choices:
                return None
            tokens = choices[int(rng.integers(0, len(choices)))]
            weights = rng.dirichlet(np.ones(len(tokens))).tolist()
            modes.append((tokens, weights))
            used.update(tokens)
        return modes

    def _g1(self, rng: np.random.Generator, n_modes: int) -> tuple[Truth, dict[str, Any], int]:
        idx = self.attribute_index
        for attempt in range(self.users.g1_max_resamples + 1):
            modes = self._g1_modes(rng, n_modes)
            if modes is None:
                continue
            used = {t for toks, _ in modes for t in toks}
            disliked = None
            if rng.random() < self.users.g1_dislike_prob:
                options = [t for t in idx.singles if t not in used]
                if options:
                    disliked = options[int(rng.integers(0, len(options)))]
            truth = g1_truth(idx, modes, disliked, self.responses)
            if int(truth.relevant.sum()) >= self.users.g1_min_relevant:
                spec = {
                    "modes": [{"tokens": list(t), "weights": w} for t, w in modes],
                    "disliked_token": disliked,
                }
                return truth, spec, attempt
        raise ValueError("could not sample a feasible G1 user (relevant set too small)")

    # -- dense ------------------------------------------------------------------------

    def _dense_modes(
        self, rng: np.random.Generator, family: str, n_modes: int, avoid: Sequence[F64] = ()
    ) -> tuple[list[F64], list[dict[str, Any]], int]:
        space = self.dense_space(family)
        clusters = space.clusters[self.users.split]
        if not clusters:
            raise ValueError(f"no dense seed clusters in the {self.users.split} split")
        dim = space.emb.shape[1]
        for attempt in range(200):
            dirs: list[F64] = []
            specs: list[dict[str, Any]] = []
            for _ in range(n_modes):
                c = int(rng.integers(0, len(clusters)))
                seeds = rng.choice(clusters[c], size=3, replace=False)
                jitter = (
                    _unit(np.asarray(rng.standard_normal((dim,)), dtype=np.float64))
                    * self.users.dense_jitter
                )
                t = _unit(_unit(space.emb[seeds].mean(axis=0)) + jitter)
                dirs.append(t)
                specs.append({"seed_items": [self.bundle.ids[int(i)] for i in seeds], "cluster": c})
            others = [*avoid, *dirs]
            ok = all(
                float(a @ b) < self.users.dense_max_mode_cos
                for i, a in enumerate(others)
                for b in others[i + 1 :]
            )
            if ok or n_modes + len(avoid) == 1:
                return dirs, specs, attempt
        raise ValueError("could not sample separated dense modes")

    def _dense_user(
        self, rng: np.random.Generator, family: str, n_modes: int
    ) -> tuple[Truth, dict[str, Any], int]:
        dirs, specs, attempts = self._dense_modes(rng, family, n_modes)
        emb = self.dense_space(family).emb
        truth = dense_truth(
            [emb @ d for d in dirs], self.responses, self.users.dense_relevant_fraction
        )
        return truth, {"modes": specs}, attempts

    def _persona(self, rng: np.random.Generator) -> tuple[Truth, dict[str, Any], int]:
        personas = self.personas()
        if personas is None:
            raise ValueError("bundle has no persona text embeddings for this split")
        mat, prompts = personas
        n = 2 if (rng.random() < 0.5 and len(prompts) >= 2) else 1
        rows = rng.choice(len(prompts), size=n, replace=False)
        emb = self.dense_space("g2_heldout").emb
        truth = dense_truth(
            [emb @ _unit(mat[int(r)]) for r in rows],
            self.responses,
            self.users.dense_relevant_fraction,
        )
        return truth, {"modes": [{"persona": prompts[int(r)]} for r in rows]}, 0

    # -- drift ------------------------------------------------------------------------

    def _drift(
        self, rng: np.random.Generator, family: str, before: Truth, spec: dict[str, Any]
    ) -> tuple[Truth, dict[str, Any]]:
        lam = self.responses.drift_lambda
        if family == "g1_attributes":
            used = frozenset(t for m in spec["modes"] for t in m["tokens"])
            modes = self._g1_modes(rng, 1, avoid=used)
            if modes is None:
                raise ValueError("no fresh G1 mode for the drift target")
            target = g1_truth(self.attribute_index, modes, None, self.responses)
            utility = (1.0 - lam) * before.utility + lam * target.utility
            relevant = target.relevant
            gains = np.where(relevant, 3.0, np.where(utility >= 0.5, 1.0, 0.0))
            truth = Truth(
                utility=utility,
                tau=before.tau,
                temperature=before.temperature,
                gains=gains,
                relevant=relevant,
                mode_relevant=target.mode_relevant,
            )
            return truth, {"tokens": list(modes[0][0]), "weights": modes[0][1]}
        emb = self.dense_space(family).emb
        dirs, specs, _ = self._dense_modes(rng, family, 1)
        u_b = emb @ dirs[0]
        z = _zscore((1.0 - lam) * before.utility + lam * _zscore(u_b))
        return _dense_from_z(z, [u_b], self.responses, self.users.dense_relevant_fraction), specs[0]


def taste_group(user: SimUser) -> str:
    """The hidden-taste seed a user was drawn from (the cluster-bootstrap unit; MLR-08).

    G1: the sorted constraint-set tokens of the first mode; G2 / G3: the first mode's seed
    cluster (``family:cluster``); text personas: the first persona prompt. Users that share a
    group share most of their hidden taste, so they are not independent draws.
    """
    modes = user.spec.get("modes") or [{}]
    first = modes[0]
    if "tokens" in first:
        return "g1:" + ",".join(sorted(first["tokens"]))
    if "persona" in first:
        return "persona:" + str(first["persona"])
    if "cluster" in first:
        return f"{user.family}:cluster{first['cluster']}"
    return f"user:{user.user_id}"
