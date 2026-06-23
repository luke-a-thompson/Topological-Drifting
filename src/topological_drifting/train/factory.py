"""Model factory for topological drifting.

A single entry point that sizes a model to a signal domain. The model maps a
flattened 0-cochain or latent vector to a generated signal of the same size,
matching the conventions used by the drifting loss.
"""

from __future__ import annotations

from jax import Array

from topological_drifting.models import ResidualNN


def make_residual_nn(
    signal_size: int,
    *,
    width_size: int = 256,
    depth: int = 3,
    key: Array,
) -> ResidualNN:
    """Build a residual drift model for a domain with ``signal_size`` cells."""

    return ResidualNN(signal_size, signal_size, width_size, depth, key=key)
