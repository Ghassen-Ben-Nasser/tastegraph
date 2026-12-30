"""Serving defaults shared by the API, the web client and the evaluation harness.

One source of truth per value, so the harness measures the configuration the product serves
(review COR-04 / P4-ML-06: the evaluation measured ``diversity = 0`` while the product served
0.3).

* :data:`DEFAULT_DIVERSITY`: the ``diversity`` argument of ``Strategy.recommend`` that the
  product uses when the caller passes none (``GET …/recommendations``, the Lab compare call).
  The evaluation harness's ``measure_diversity`` defaults to it (ADR-0007, amendment
  2026-12-30, Phase 5).
* :data:`DEFAULT_EXPLORATION`: the exploration slider before any ``set_exploration`` event
  (defined in :mod:`tastegraph_ml.ledger`, re-exported here).
"""

from __future__ import annotations

from tastegraph_ml.ledger import DEFAULT_EXPLORATION

__all__ = ["DEFAULT_DIVERSITY", "DEFAULT_EXPLORATION"]

DEFAULT_DIVERSITY: float = 0.3
"""MMR diversity the product serves recommendations at (``lambda = 1 - diversity``).

The API route default (``services/api`` ``routes.py``) and the web client (``api.ts``) used the
literal 0.3 before this constant existed; they should import / mirror this value. A change is a
product change and needs a dated ADR-0007 amendment, because the evaluation headline is
measured at it.
"""
