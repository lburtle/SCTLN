"""Copyright (c) 2026 Landon Burtle. All rights reserved.

sctln: CTLN / SCTLN model and training code for the SCTLN paper.
"""

from __future__ import annotations

__version__ = "0.1.0"

from sctln.ctln import (
    SoftNetworkSpec,
    build_W,
    extract_adjacency,
    gate_matrix,
    init_params,
    make_param_to_model,
    simulate,
)
from sctln.search import openai_es

__all__ = [
    "SoftNetworkSpec",
    "__version__",
    "build_W",
    "extract_adjacency",
    "gate_matrix",
    "init_params",
    "make_param_to_model",
    "openai_es",
    "simulate",
]
