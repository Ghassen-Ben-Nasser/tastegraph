"""Additive score components of a recommendation, carried in the frozen ``Scored.tags`` field.

Phase 3 (review P2-COR-05). ``Explanation.score_parts`` in the API needs the parts a strategy's
``score`` is made of. The frozen :class:`~tastegraph_ml.types.Scored` has no field for them, so
every shipped strategy writes them into ``Scored.tags`` (free-form, Lab-only until now) as
``"score_part:<name>=<value>"`` entries, and :func:`score_parts` reads them back. The parts of
one item add up to its ``score`` (to float rounding); each strategy documents its names:

=================  =====================================================================
Strategy           Parts (sum = ``score``)
=================  =====================================================================
``random``         ``random`` (the score, 0: not meaningful)
``popularity``     ``similarity`` ((1 - beta) cos to the like centroid) + ``popularity_prior``
                   (beta x density prior)
``rocchio_mmr``    the cosine of ``x`` to the unit taste vector, split by the terms of ``q``:
                   ``prior`` + ``likes`` + ``dislikes`` + ``pairs``
``bayes_bt``,      ``taste_match`` (``sigma(w^T z + b)``, the posterior-mean like probability)
``multifacet``,    + ``uncertainty`` (the MacKay moderation: moderated ``P(like)`` minus
``hybrid``         ``taste_match``; negative when the posterior is unsure about a liked-looking
                   item)
=================  =====================================================================
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

__all__ = ["SCORE_PART_PREFIX", "score_part_tags", "score_parts"]

SCORE_PART_PREFIX = "score_part:"
"""Prefix of a score-part tag: ``"score_part:<name>=<value>"``."""

_DIGITS = 9  # rounded like the eval's session rows (MLR-07): byte-stable across runs


def score_part_tags(parts: Mapping[str, float]) -> tuple[str, ...]:
    """Encode ``parts`` (name -> finite number) as tags, in the mapping's order.

    Raises:
        ValueError: On an empty or malformed name, or a non-finite value.
    """
    out: list[str] = []
    for name, value in parts.items():
        if not name or "=" in name or ":" in name or name != name.strip():
            raise ValueError(f"bad score-part name {name!r}")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"score part {name!r} must be finite, got {value!r}")
        out.append(f"{SCORE_PART_PREFIX}{name}={round(number, _DIGITS)!r}")
    return tuple(out)


def score_parts(scored: object) -> dict[str, float] | None:
    """The parts encoded in ``scored.tags`` (a ``Scored`` or anything with ``tags``), or None.

    Tags without the prefix are ignored; a malformed part tag is skipped, not raised.
    """
    tags = getattr(scored, "tags", ())
    if not isinstance(tags, Iterable) or isinstance(tags, str | bytes):
        return None
    out: dict[str, float] = {}
    for tag in tags:
        if not isinstance(tag, str) or not tag.startswith(SCORE_PART_PREFIX):
            continue
        name, sep, raw = tag[len(SCORE_PART_PREFIX) :].partition("=")
        if not sep or not name:
            continue
        try:
            number = float(raw)
        except ValueError:
            continue
        if math.isfinite(number):
            out[name] = number
    return out or None
