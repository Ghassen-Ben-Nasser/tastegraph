"""Zero-shot facet labels: aesthetic words picked by text-probe similarity (UX2-03).

A facet's label used to be its dominant catalog categories ("table", "rug · wall art"), which
reads as a rigid category and undercuts "taste without style categories". The brief asks for
zero-shot text probes instead: embed a vocabulary of descriptive phrases once with the
**text tower of the image model** (SigLIP 2, the served image space shares its embedding
space with its text tower), and name a facet by the phrases closest to the mean image vector
of its representative items.

* :data:`DEFAULT_PHRASES` is the curated vocabulary (materials, colours, forms, eras, moods);
  :func:`probe_prompts` wraps each phrase in :data:`PROMPT_TEMPLATE` for the text tower.
* The pipeline embeds the prompts and ships them with the catalog (phrases, ``(P, D)``
  L2-normalized phrase vectors, and the per-item image vectors of the same model, keyed by
  item id); the API / eval harness build a :class:`LabelVocabulary` and pass it to a strategy
  as ``label_vocabulary``.
* :meth:`LabelVocabulary.label` returns the top phrases whose cosine to the facet's mean
  image vector clears ``margin`` above the vocabulary's median cosine (image-text cosines of
  contrastive models are small and shifted, so an absolute threshold would not transfer
  between models). Below the margin it returns ``None`` and the caller falls back to the
  category words.

Labels are **words only**: nothing here is ever used to rank, select or score items (tested).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DEFAULT_PHRASES",
    "PROMPT_TEMPLATE",
    "LabelVocabulary",
    "probe_prompts",
]

PROMPT_TEMPLATE = "a photo of {} furniture"
"""Prompt wrapped around each phrase before it is embedded with the text tower."""

DEFAULT_PHRASES: tuple[str, ...] = (
    # wood and natural materials
    "warm walnut",
    "light oak",
    "pale birch",
    "dark espresso wood",
    "reclaimed rustic wood",
    "bamboo",
    "rattan and woven cane",
    "natural fibre and jute",
    "wicker",
    "live-edge wood",
    "painted wood",
    # metal, stone, glass
    "industrial black metal",
    "brushed brass",
    "polished chrome",
    "copper",
    "wrought iron",
    "white marble",
    "concrete and stone",
    "travertine",
    "smoked glass",
    "clear glass and acrylic",
    "mirrored",
    # textiles and upholstery
    "tufted velvet",
    "soft boucle",
    "linen upholstery",
    "leather",
    "distressed leather",
    "shaggy textured wool",
    "knitted and chunky",
    "faux fur",
    "quilted",
    # colour and palette
    "minimal white",
    "all black",
    "warm beige and cream",
    "soft grey",
    "earthy terracotta",
    "sage green",
    "deep emerald green",
    "navy blue",
    "dusty pink",
    "mustard yellow",
    "bold primary colours",
    "pastel colours",
    "monochrome",
    "colourful patterned",
    # form and silhouette
    "sculptural",
    "curved and rounded",
    "geometric",
    "low and simple",
    "tall and slender",
    "chunky and oversized",
    "sleek and streamlined",
    "boxy and rectilinear",
    "spindle and slatted",
    "tapered legs",
    "hairpin legs",
    "pedestal base",
    "channel tufted",
    "arched",
    "ornate carved",
    "minimalist",
    "modular",
    "compact space-saving",
    # styles and eras
    "mid-century modern",
    "scandinavian",
    "japandi",
    "industrial",
    "farmhouse",
    "rustic",
    "bohemian",
    "coastal",
    "art deco",
    "hollywood regency",
    "traditional",
    "victorian",
    "french country",
    "shabby chic",
    "contemporary",
    "brutalist",
    "postmodern memphis",
    "retro seventies",
    "glam",
    "wabi-sabi",
    "mediterranean",
    "colonial",
    "transitional",
    "modern luxury",
    # mood and use
    "cosy and inviting",
    "airy and light",
    "moody and dark",
    "playful",
    "elegant",
    "utilitarian",
    "outdoor and weatherproof",
    "kids and nursery",
    "office and workspace",
    "vintage",
    "handmade artisan",
)
"""The curated label vocabulary (about 100 phrases; never used for ranking)."""


def probe_prompts(phrases: Sequence[str] = DEFAULT_PHRASES) -> list[str]:
    """The text-tower prompts for ``phrases`` (:data:`PROMPT_TEMPLATE` applied)."""
    return [PROMPT_TEMPLATE.format(p) for p in phrases]


def _unit_rows(x: NDArray[np.floating], what: str) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{what} must be a finite, non-empty 2-D array")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError(f"{what} has a zero row")
    out: NDArray[np.float64] = arr / norms
    return out


@dataclass(frozen=True, eq=False)
class LabelVocabulary:
    """Phrase vectors plus per-item image vectors of the same (image-text) model.

    Args:
        phrases: The vocabulary (``P`` phrases).
        phrase_vectors: ``(P, D)`` text-tower embeddings of :func:`probe_prompts` (normalized
            here).
        item_ids: Ids of the items that have an image vector.
        item_vectors: ``(N, D)`` image embeddings of those items, same model (normalized here).
        top: Phrases in a label (at most).
        margin: A phrase is used only if its cosine exceeds the vocabulary's median cosine by
            at least this much (**Proposed**; set from the phrase-score spread of the served
            model).
    """

    phrases: tuple[str, ...]
    phrase_vectors: NDArray[np.floating]
    item_ids: tuple[str, ...]
    item_vectors: NDArray[np.floating]
    top: int = 2
    margin: float = 0.02
    _index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        phrases = tuple(self.phrases)
        ids = tuple(self.item_ids)
        pv = _unit_rows(self.phrase_vectors, "phrase_vectors")
        iv = _unit_rows(self.item_vectors, "item_vectors")
        if len(phrases) != pv.shape[0] or not all(isinstance(p, str) and p for p in phrases):
            raise ValueError("phrases must be non-empty strings, one per phrase vector")
        if len(ids) != iv.shape[0] or len(set(ids)) != len(ids):
            raise ValueError("item_ids must be unique, one per item vector")
        if pv.shape[1] != iv.shape[1]:
            raise ValueError("phrase and item vectors must have the same dimension")
        if isinstance(self.top, bool) or not isinstance(self.top, int) or self.top < 1:
            raise ValueError("top must be an int >= 1")
        if not (0.0 <= float(self.margin) < 2.0):
            raise ValueError("margin must be in [0, 2)")
        pv.setflags(write=False)
        iv.setflags(write=False)
        object.__setattr__(self, "phrases", phrases)
        object.__setattr__(self, "item_ids", ids)
        object.__setattr__(self, "phrase_vectors", pv)
        object.__setattr__(self, "item_vectors", iv)
        object.__setattr__(self, "_index", {i: k for k, i in enumerate(ids)})

    @classmethod
    def from_mapping(
        cls,
        phrases: Sequence[str],
        phrase_vectors: NDArray[np.floating],
        item_vectors: Mapping[str, NDArray[np.floating]],
        **kwargs: float,
    ) -> LabelVocabulary:
        """Build from ``{item_id: vector}`` (sorted by id for a canonical order)."""
        ids = tuple(sorted(item_vectors))
        mat = np.vstack([np.asarray(item_vectors[i], dtype=np.float64) for i in ids])
        return cls(tuple(phrases), phrase_vectors, ids, mat, **kwargs)  # type: ignore[arg-type]

    @cached_property
    def size(self) -> int:
        """Number of phrases ``P``."""
        return len(self.phrases)

    def scores(self, item_ids: Sequence[str]) -> NDArray[np.float64] | None:
        """Cosine of every phrase to the normalized mean image vector of ``item_ids``.

        Items without an image vector are ignored; ``None`` if none has one.
        """
        rows = [self._index[i] for i in item_ids if i in self._index]
        if not rows:
            return None
        mean = np.asarray(self.item_vectors)[rows].mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if norm < 1e-12:
            return None
        out: NDArray[np.float64] = np.asarray(self.phrase_vectors) @ (mean / norm)
        return out

    def label(self, item_ids: Sequence[str]) -> str | None:
        """Up to :attr:`top` phrases joined by ``" · "``, or ``None`` (nothing clears the margin).

        Ties break by vocabulary order, so the result is deterministic.
        """
        s = self.scores(item_ids)
        if s is None:
            return None
        cut = float(np.median(s)) + float(self.margin)
        order = np.argsort(-s, kind="stable")[: self.top]
        words = [self.phrases[int(j)] for j in order if float(s[int(j)]) >= cut]
        return " · ".join(words) if words else None
