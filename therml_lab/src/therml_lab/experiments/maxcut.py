from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ..framework import ExperimentContext, ExperimentRunner
from ..graphs import erdos_renyi_graph
from ..observers import cut_value, energy_from_spins
from ..programs import (
    boolean_spins_to_pm1,
    build_spin_sampling_inputs,
    spin_program_from_graph,
)
from .base import BaseExperiment, ExperimentOutput


@dataclass
class MaxCutConfig:
    nodes: int = 200
    edge_prob: float = 0.15
    weight_range: Tuple[float, float] = (0.5, 2.0)
    beta: float = 3.0
    warmup: int = 50
    steps: int = 300
    restarts: int = 128
    balanced_penalty: float = 0.0
    seed: int = 0


class MaxCutExperiment(BaseExperiment):
    name = "maxcut"

    def __init__(self, config: MaxCutConfig):
        self.config = config

    def execute(self, context: ExperimentContext) -> ExperimentOutput:
        cfg = self.config
        G, u_nodes, v_nodes, node_order = erdos_renyi_graph(cfg.nodes, cfg.edge_prob, cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        weights = jnp.array(
            rng.uniform(cfg.weight_range[0], cfg.weight_range[1], size=len(u_nodes)),
            dtype=jnp.float32,
        )
        J_edges = -0.5 * weights
        if cfg.balanced_penalty:
            J_edges = J_edges + (2.0 * cfg.balanced_penalty)
        J_effective = cfg.beta * J_edges
        h_program = jnp.zeros((len(node_order),), dtype=jnp.float32)
        h_nodes = jnp.zeros((len(node_order),), dtype=jnp.float32)

        bundle = spin_program_from_graph(
            G,
            u_nodes,
            v_nodes,
            J_edges=J_effective,
            h_nodes=h_program,
        )
        spec = bundle.spec

        from thrml.block_sampling import SamplingSchedule

        schedule = SamplingSchedule(
            n_warmup=cfg.warmup,
            n_samples=1,
            steps_per_sample=cfg.steps,
        )
        init_state, key, _ = build_spin_sampling_inputs(spec, cfg.restarts, cfg.seed)
        keys = jax.random.split(key, cfg.restarts)
        samples = bundle.sample_states(schedule, init_state, keys)[0][:, -1, :]  # (restarts, nodes)
        spins_bool_original = bundle.spins_in_original_order(samples)
        spins_pm1 = boolean_spins_to_pm1(spins_bool_original)

        node_index = {n: i for i, n in enumerate(bundle.original_nodes)}
        u_idx = jnp.array([node_index[n] for n in u_nodes], dtype=jnp.int32)
        v_idx = jnp.array([node_index[n] for n in v_nodes], dtype=jnp.int32)

        polished = self.greedy_polish(spins_pm1, u_idx, v_idx, J_edges, h_nodes)
        energies = energy_from_spins(polished, u_idx, v_idx, J_edges, h_nodes)
        cuts = cut_value(polished, u_idx, v_idx, weights)

        best_idx = int(jnp.argmin(energies))
        best_spin = jax.device_get(polished[best_idx])
        best_energy = float(energies[best_idx])
        best_cut = float(cuts[best_idx])

        sol_path = context.paths.output_dir / "maxcut_solution.npy"
        np.save(sol_path, best_spin)

        metrics = {
            "nodes": cfg.nodes,
            "edge_prob": cfg.edge_prob,
            "beta": cfg.beta,
            "warmup": cfg.warmup,
            "steps": cfg.steps,
            "restarts": cfg.restarts,
            "best_energy": best_energy,
            "best_cut": best_cut,
        }
        artifacts = {
            "solution_path": str(sol_path),
            "weights": jax.device_get(weights),
        }
        return ExperimentOutput(metrics=metrics, artifacts=artifacts)

    @staticmethod
    def greedy_polish(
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
    parser = argparse.ArgumentParser(description="Solve Max-Cut/QUBO instances with THRML.")
    parser.add_argument("--nodes", type=int, default=200)
    parser.add_argument("--edge-prob", type=float, default=0.15)
    parser.add_argument("--w-min", type=float, default=0.5)
    parser.add_argument("--w-max", type=float, default=2.0)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--restarts", type=int, default=128)
    parser.add_argument("--balanced-penalty", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="outputs/maxcut")
    return parser


def main(argv=None):
    parser = build_argparser()
    args = parser.parse_args(argv)
    config = MaxCutConfig(
        nodes=args.nodes,
        edge_prob=args.edge_prob,
        weight_range=(args.w_min, args.w_max),
        beta=args.beta,
        warmup=args.warmup,
        steps=args.steps,
        restarts=args.restarts,
        balanced_penalty=args.balanced_penalty,
        seed=args.seed,
    )
    experiment = MaxCutExperiment(config)
    context = ExperimentContext(output_dir=args.output_dir, seed=args.seed)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    print(result.summary())


if __name__ == "__main__":  # pragma: no cover
    main()
