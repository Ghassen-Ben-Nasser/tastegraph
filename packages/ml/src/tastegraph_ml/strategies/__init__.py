"""Strategy implementations. Each module registers nothing on import; see ``registry``."""

from tastegraph_ml.strategies.random_baseline import RandomState, RandomStrategy

__all__ = ["RandomState", "RandomStrategy"]
