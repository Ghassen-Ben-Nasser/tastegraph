"""Strategy registry: name -> factory, plus the state class used to load persisted states.

The API and eval harness create strategies by name (``create("random")``) and restore persisted
sessions with :func:`load_state`, which dispatches on the ``"strategy"`` key of the stored dict.

Built-in names are frozen in :data:`STRATEGY_NAMES`; all six are registered lazily on first
use. Registering a name outside that list is allowed
(for experiments) but must be explicit via ``allow_unknown=True``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import StateSchemaError, UnknownStrategyError
from tastegraph_ml.protocol import Strategy
from tastegraph_ml.serialization import StrategyState

__all__ = [
    "STRATEGY_NAMES",
    "RegistryEntry",
    "StrategyFactory",
    "available",
    "create",
    "load_state",
    "register",
    "unregister",
]

STRATEGY_NAMES: tuple[str, ...] = (
    "random",
    "popularity",
    "rocchio_mmr",
    "bayes_bt",
    "multifacet",
    "hybrid",
)
"""Canonical strategy names (frozen in Phase 0).

* ``random`` — uniform baseline (:mod:`tastegraph_ml.strategies.random_baseline`).
* ``popularity`` — the brief's "popularity/centroid" baseline (ADR-0004, amendment
  2026-12-29). ABO has no popularity, sales or rating signal, so "popularity" is a **proxy**:
  a non-personalized prior equal to the embedding-density score of each item, i.e. the size of
  its k-medoids cluster (``CatalogView.cluster_labels``) divided by the largest cluster size,
  computed once at strategy init (no ``CatalogView`` change). With no likes yet, items are
  ranked by that prior. After at least one like, ``recommend`` re-ranks by cosine similarity
  to the centroid of the liked embeddings, blended with the prior. It measures "dense regions
  plus the average of what you liked", not real-world popularity.
  Implemented in :mod:`tastegraph_ml.strategies.popularity`.
* ``rocchio_mmr`` — model A, a Rocchio taste vector with MMR re-ranking
  (:mod:`tastegraph_ml.strategies.rocchio_mmr`).
* ``bayes_bt`` — model B, a Bayesian Bradley-Terry / logistic model with a Laplace posterior,
  EIG pair selection and Thompson sampling (:mod:`tastegraph_ml.strategies.bayes_bt`, ADR-0004).
* ``multifacet`` — model C, a mixture of taste facets (online DP-means over the likes) with a
  Laplace posterior per facet (:mod:`tastegraph_ml.strategies.multi_facet`).
* ``hybrid`` — v2 (Phase 3): ``bayes_bt``'s posterior ranks inside ``multifacet``'s facet
  slots; facets and profile from ``multifacet`` (:mod:`tastegraph_ml.strategies.hybrid`).
"""

type StrategyFactory = Callable[..., Strategy[Any]]
"""Callable returning a configured strategy; keyword arguments are strategy hyperparameters."""


@dataclass(frozen=True, slots=True)
class RegistryEntry:
    """A registered strategy."""

    name: str
    factory: StrategyFactory
    state_type: type[StrategyState]


_REGISTRY: dict[str, RegistryEntry] = {}


def register(
    name: str,
    factory: StrategyFactory,
    state_type: type[StrategyState],
    *,
    replace: bool = False,
    allow_unknown: bool = False,
) -> None:
    """Register a strategy factory under ``name``.

    Args:
        name: Strategy name; must equal ``state_type.STRATEGY``.
        factory: Callable returning a strategy instance.
        state_type: The strategy's :class:`StrategyState` subclass (for :func:`load_state`).
        replace: Allow overwriting an existing registration (tests only).
        allow_unknown: Allow a name not in :data:`STRATEGY_NAMES`.

    Raises:
        ValueError: Duplicate name, unknown name, or a name / state type mismatch.
    """
    if name not in STRATEGY_NAMES and not allow_unknown:
        raise ValueError(f"{name!r} is not a canonical strategy name {STRATEGY_NAMES}")
    if name in _REGISTRY and not replace:
        raise ValueError(f"strategy {name!r} is already registered")
    if name != state_type.STRATEGY:
        raise ValueError(f"state_type.STRATEGY={state_type.STRATEGY!r} does not match {name!r}")
    _REGISTRY[name] = RegistryEntry(name=name, factory=factory, state_type=state_type)


def unregister(name: str) -> None:
    """Remove a registration (no-op if absent). Intended for tests."""
    _REGISTRY.pop(name, None)


def _ensure_builtins() -> None:
    # Imported lazily so that strategy modules can import the registry without a cycle.
    if "random" not in _REGISTRY:
        from tastegraph_ml.strategies.random_baseline import (  # noqa: PLC0415 (cycle)
            RandomState,
            RandomStrategy,
        )

        register("random", RandomStrategy, RandomState)
    if "popularity" not in _REGISTRY:
        from tastegraph_ml.strategies.popularity import (  # noqa: PLC0415 (cycle)
            PopularityState,
            PopularityStrategy,
        )

        register("popularity", PopularityStrategy, PopularityState)
    if "rocchio_mmr" not in _REGISTRY:
        from tastegraph_ml.strategies.rocchio_mmr import (  # noqa: PLC0415 (cycle)
            RocchioMMRStrategy,
            RocchioState,
        )

        register("rocchio_mmr", RocchioMMRStrategy, RocchioState)
    if "bayes_bt" not in _REGISTRY:
        from tastegraph_ml.strategies.bayes_bt import (  # noqa: PLC0415 (cycle)
            BayesBTStrategy,
            BayesState,
        )

        register("bayes_bt", BayesBTStrategy, BayesState)
    if "multifacet" not in _REGISTRY:
        from tastegraph_ml.strategies.multi_facet import (  # noqa: PLC0415 (cycle)
            MultiFacetState,
            MultiFacetStrategy,
        )

        register("multifacet", MultiFacetStrategy, MultiFacetState)
    if "hybrid" not in _REGISTRY:
        from tastegraph_ml.strategies.hybrid import (  # noqa: PLC0415 (cycle)
            HybridState,
            HybridStrategy,
        )

        register("hybrid", HybridStrategy, HybridState)


def available() -> tuple[str, ...]:
    """Return the registered strategy names, canonical names first, in canonical order."""
    _ensure_builtins()
    canonical = [n for n in STRATEGY_NAMES if n in _REGISTRY]
    extra = sorted(n for n in _REGISTRY if n not in STRATEGY_NAMES)
    return (*canonical, *extra)


def _entry(name: str) -> RegistryEntry:
    _ensure_builtins()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise UnknownStrategyError(
            f"unknown strategy {name!r}; available: {', '.join(available())}"
        ) from None


def create(name: str, **params: Any) -> Strategy[Any]:
    """Instantiate the strategy registered under ``name`` with hyperparameters ``params``.

    Raises:
        UnknownStrategyError: If ``name`` is not registered.
    """
    return _entry(name).factory(**params)


def load_state(data: Mapping[str, Any], catalog: CatalogView) -> StrategyState:
    """Restore a persisted state by dispatching on its ``"strategy"`` key.

    Raises:
        StateSchemaError: If ``data`` has no string ``strategy`` key.
        UnknownStrategyError: If the strategy is not registered.
        SerializationError / CatalogMismatchError: From the state class' ``from_dict``.
    """
    name = data.get("strategy") if isinstance(data, Mapping) else None
    if not isinstance(name, str):
        raise StateSchemaError("state: missing 'strategy' key")
    return _entry(name).state_type.from_dict(data, catalog)
