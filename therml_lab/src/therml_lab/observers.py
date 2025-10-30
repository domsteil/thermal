from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import jax.numpy as jnp


def make_moment_observer(
    node_tuples: Sequence[Tuple[object, ...]],
    edge_pairs: Sequence[Tuple[object, object]] | None = None,
):
    """Build a MomentAccumulatorObserver for selected nodes/edges."""
    try:
        from thrml.observers import MomentAccumulatorObserver
        from thrml.block_management import Block
    except ImportError as exc:  # pragma: no cover - helper guard
        raise RuntimeError("THRML observers are unavailable (package not installed).") from exc

    first = [[node] for node in node_tuples]
    second = list(edge_pairs or [])
    spec = first + [second] if second else first
    return MomentAccumulatorObserver(spec)


def autocorrelation_1d(series: jnp.ndarray, max_lag: int = 50) -> jnp.ndarray:
    """Lag-k autocorrelation for a 1D series."""
    centered = series - series.mean()
    denom = jnp.dot(centered, centered)
    acf = []
    for lag in range(max_lag + 1):
        shifted = centered[: series.size - lag]
        current = centered[lag:]
        acf.append(jnp.dot(shifted, current) / denom)
    return jnp.stack(acf)


def energy_from_spins(
    spins: jnp.ndarray,
    u_idx: jnp.ndarray,
    v_idx: jnp.ndarray,
    J_edges: jnp.ndarray,
    h_nodes: jnp.ndarray,
) -> jnp.ndarray:
    """Ising energy given spins in {-1, +1}."""
    pair = -jnp.sum(J_edges * spins[..., u_idx] * spins[..., v_idx], axis=-1)
    field = -jnp.sum(h_nodes * spins, axis=-1)
    return pair + field


def cut_value(
    spins: jnp.ndarray,
    u_idx: jnp.ndarray,
    v_idx: jnp.ndarray,
    weights: jnp.ndarray,
) -> jnp.ndarray:
    """Compute weighted cut value for spins in {-1, +1}."""
    return jnp.sum(weights * (1.0 - spins[..., u_idx] * spins[..., v_idx]) * 0.5, axis=-1)
