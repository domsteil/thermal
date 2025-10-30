from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ..framework import ExperimentContext, ExperimentRunner
from ..programs import (
    boolean_spins_to_pm1,
    build_spin_sampling_inputs,
    spin_program_from_graph,
    spin_schedule_from_config,
)
from ..config import SamplingConfig
from .base import BaseExperiment, ExperimentOutput


def _random_psd_matrix(n: int, seed: int) -> jnp.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n, n))
    cov = mat.T @ mat
    cov /= n
    return jnp.array(cov, dtype=jnp.float32)


def _qubo_to_ising(Q: jnp.ndarray, c: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, float]:
    assert Q.shape[0] == Q.shape[1]
    n = Q.shape[0]
    Q = (Q + Q.T) / 2.0
    ones = jnp.ones((n,), dtype=Q.dtype)
    u_idx = []
    v_idx = []
    J_vals = []
    for i in range(n):
        for j in range(i + 1, n):
            if Q[i, j] != 0.0:
                u_idx.append(i)
                v_idx.append(j)
                J_vals.append(-0.5 * Q[i, j])
    J_edges = jnp.array(J_vals, dtype=Q.dtype)
    h_nodes = -0.5 * (Q @ ones + c)
    const = 0.25 * ones @ Q @ ones + 0.5 * (c @ ones)
    return (jnp.array(u_idx, dtype=jnp.int32), jnp.array(v_idx, dtype=jnp.int32), J_edges, h_nodes, float(const))


def _build_graph_nodes(n: int):
    nodes = [object() for _ in range(n)]
    return nodes


def _ising_energy(spins_pm1: jnp.ndarray, u_idx, v_idx, J_edges, h_nodes):
    pair = -jnp.sum(J_edges * spins_pm1[..., u_idx] * spins_pm1[..., v_idx], axis=-1)
    field = -jnp.sum(h_nodes * spins_pm1, axis=-1)
    return pair + field


@dataclass
class PortfolioConfig:
    num_assets: int = 40
    risk_aversion: float = 0.7
    return_scale: float = 0.15
    chains: int = 64
    restarts: int = 128
    warmup: int = 40
    steps_per_sample: int = 80
    samples: int = 2
    seed: int = 0


class PortfolioExperiment(BaseExperiment):
    name = "portfolio"

    def __init__(self, config: PortfolioConfig):
        self.config = config

    def execute(self, context: ExperimentContext) -> ExperimentOutput:
        cfg = self.config
        n = cfg.num_assets
        cov = _random_psd_matrix(n, cfg.seed)
        rng = np.random.default_rng(cfg.seed + 1)
        mu = jnp.array(rng.uniform(0.01, cfg.return_scale, size=(n,)), dtype=jnp.float32)

        Q = cfg.risk_aversion * cov
        c = -mu
        u_idx, v_idx, J_edges, h_nodes, const = _qubo_to_ising(Q, c)

        nodes = _build_graph_nodes(n)
        u_nodes = [nodes[i] for i in u_idx]
        v_nodes = [nodes[j] for j in v_idx]
        bundle = spin_program_from_graph(
            G=_complete_graph(nodes),
            u_nodes=u_nodes,
            v_nodes=v_nodes,
            J_edges=J_edges,
            h_nodes=h_nodes,
        )

        schedule = spin_schedule_from_config(
            SamplingConfig(
                warmup=cfg.warmup,
                samples=cfg.samples,
                steps_per_sample=cfg.steps_per_sample,
            )
        )
        init_state, key, _ = build_spin_sampling_inputs(bundle.spec, cfg.restarts, cfg.seed)
        keys = jax.random.split(key, cfg.restarts)
        samples = bundle.sample_states(schedule, init_state, keys)[0][:, -1, :]

        spins = boolean_spins_to_pm1(samples)

        polished = _greedy_bitflip(spins, u_idx, v_idx, J_edges, h_nodes)
        energies = _ising_energy(polished, u_idx, v_idx, J_edges, h_nodes)

        x = 0.5 * (polished + 1.0)
        portfolio_return = jnp.dot(x, mu)
        portfolio_risk = jnp.einsum("bi,ij,bj->b", x, cov, x)
        objective = cfg.risk_aversion * portfolio_risk - portfolio_return

        best_idx = int(jnp.argmin(objective))
        best_x = jax.device_get(x[best_idx])
        best_return = float(portfolio_return[best_idx])
        best_risk = float(portfolio_risk[best_idx])

        sample_path = context.paths.output_dir / "portfolio_selection.npy"
        np.save(sample_path, best_x.astype(np.float32))

        metrics = {
            "assets": n,
            "risk_aversion": cfg.risk_aversion,
            "best_return": best_return,
            "best_risk": best_risk,
            "objective": float(objective[best_idx]),
            "ising_energy": float(energies[best_idx] + const),
        }
        artifacts = {
            "selection_path": str(sample_path),
            "expected_returns": np.array(mu),
            "covariance": np.array(cov),
        }
        return ExperimentOutput(metrics=metrics, artifacts=artifacts)


def _complete_graph(nodes):
    import networkx as nx

    G = nx.Graph()
    for node in nodes:
        G.add_node(node)
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            G.add_edge(nodes[i], nodes[j])
    return G


def _greedy_bitflip(
    spins: jnp.ndarray,
    u_idx: jnp.ndarray,
    v_idx: jnp.ndarray,
    J_edges: jnp.ndarray,
    h_nodes: jnp.ndarray,
    passes: int = 10,
) -> jnp.ndarray:
    def bitflip(state):
        field = h_nodes + jnp.zeros_like(state)
        field = field.at[u_idx].add(J_edges * state[v_idx])
        field = field.at[v_idx].add(J_edges * state[u_idx])
        delta = 2.0 * state * field
        flips = delta < 0.0
        return jnp.where(flips, -state, state)

    def polish_one(state):
        def body(_, s):
            return bitflip(s)

        return jax.lax.fori_loop(0, passes, body, state)

    return jax.vmap(polish_one)(spins)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Portfolio optimization with p-bit samplers.")
    parser.add_argument("--assets", type=int, default=40)
    parser.add_argument("--risk-aversion", type=float, default=0.7)
    parser.add_argument("--return-scale", type=float, default=0.15)
    parser.add_argument("--restarts", type=int, default=128)
    parser.add_argument("--chains", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="outputs/portfolio")
    return parser


def main(argv=None):
    parser = build_argparser()
    args = parser.parse_args(argv)
    config = PortfolioConfig(
        num_assets=args.assets,
        risk_aversion=args.risk_aversion,
        return_scale=args.return_scale,
        restarts=args.restarts,
        chains=args.chains,
        warmup=args.warmup,
        steps_per_sample=args.steps,
        samples=args.samples,
        seed=args.seed,
    )
    experiment = PortfolioExperiment(config)
    context = ExperimentContext(output_dir=args.output_dir, seed=args.seed)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    print(result.summary())


if __name__ == "__main__":  # pragma: no cover
    main()
