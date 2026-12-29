"""Tastegraph HTTP API.

BLAS is pinned to one thread per process before numpy is imported (ADR-0006: multithreaded
BLAS made tail latency worse for these small matrices; concurrency comes from processes and
async I/O). Explicit environment settings win.
"""

import os

for _var in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

__all__ = ["__version__"]

__version__ = "0.1.0"
