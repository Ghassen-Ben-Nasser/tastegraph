"""Shared fixtures for the eval harness tests (synthetic data only)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pytest

from tastegraph_eval.bundle import EvalBundle, synthetic_bundle
from tastegraph_eval.config import ResponseConfig, UsersConfig
from tastegraph_eval.users import SimUser, Truth


@pytest.fixture(scope="session")
def bundle() -> EvalBundle:
    return synthetic_bundle(600, seed=3)


@pytest.fixture
def users_cfg() -> UsersConfig:
    return UsersConfig(
        users_per_type=2,
        replicates=1,
        g1_min_support=10,
        g1_min_relevant=10,
        dense_kmeans_k=8,
    )


def _make_user(
    utility: Sequence[float],
    *,
    tau: float = 0.0,
    temperature: float = 1.0,
    epsilon: float = 0.0,
    fatigued: bool = False,
    position_bias: float = 0.0,
    seed: int = 11,
) -> SimUser:
    u = np.asarray(utility, dtype=np.float64)
    rel = u > tau
    truth = Truth(
        utility=u,
        tau=tau,
        temperature=temperature,
        gains=rel.astype(np.float64),
        relevant=rel,
        mode_relevant=(rel,),
    )
    return SimUser(
        user_id="u",
        family="g2_heldout",
        user_type="unimodal",
        seed=seed,
        truth=truth,
        spec={},
        epsilon=epsilon,
        fatigued=fatigued,
        position_bias=position_bias,
    )


@pytest.fixture
def resp_cfg() -> ResponseConfig:
    return ResponseConfig()


type MakeUser = Callable[..., SimUser]


@pytest.fixture
def make_user() -> MakeUser:
    return _make_user
