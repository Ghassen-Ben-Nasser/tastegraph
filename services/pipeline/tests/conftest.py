"""Shared fixtures (helpers live in ``tastegraph_pipeline.testing``)."""

from __future__ import annotations

import pathlib

import pytest

from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.testing import build_abo


@pytest.fixture
def abo_paths(tmp_path: pathlib.Path) -> Paths:
    abo = tmp_path / "abo"
    abo.mkdir()
    build_abo(abo)
    return Paths(abo_dir=abo, derived_dir=tmp_path / "derived", media_dir=tmp_path / "media")
