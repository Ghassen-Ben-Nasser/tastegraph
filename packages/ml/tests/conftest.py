"""Shared fixtures: small synthetic catalogs (no real data needed for library tests)."""

from __future__ import annotations

import pytest

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.testing import synthetic_catalog


@pytest.fixture
def catalog() -> CatalogView:
    """A default 40-item synthetic catalog."""
    return synthetic_catalog()
