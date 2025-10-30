from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ..config import SamplingConfig
from ..framework import ExperimentContext, ExperimentRunner
from ..graphs import grid_graph
from ..observers import autocorrelation_1d
from ..programs import (
    boolean_spins_to_pm1,
    build_spin_sampling_inputs,
    spin_program_from_graph,
    spin_schedule_from_config,
)
from .base import BaseExperiment, ExperimentOutput


@dataclass
class GridIsingConfig:
    grid_shape: Tuple[int, int] = (32, 32)
    beta: float = 1.0
    coupling: float = 0.5
    schedule: SamplingConfig = SamplingConfig()
    chains: int = 64
    seed: int = 0
    periodic: bool = False


class GridIsingExperiment(BaseExperiment):
    name = "grid_ising"

    def __init__(self, config: GridIsingConfig):
        self.config = config

    def execute(self, context: ExperimentContext) -> ExperimentOutput:
        cfg = self.config
        G, u_nodes, v_nodes, node_order = grid_graph(cfg.grid_shape, periodic=cfg.periodic)
        J = cfg.coupling * jnp.ones((len(u_nodes),), dtype=jnp.float32)
        h = jnp.zeros((len(node_order),), dtype=jnp.float32)
        J_effective = cfg.beta * J
        h_effective = cfg.beta * h

        bundle = spin_program_from_graph(
            G,
            u_nodes,
            v_nodes,
            J_edges=J_effective,
            h_nodes=h_effective,
        )
        schedule = spin_schedule_from_config(cfg.schedule)
        init_state, key, _ = build_spin_sampling_inputs(bundle.spec, cfg.chains, cfg.seed)
        keys = jax.random.split(key, cfg.chains)
        samples = bundle.sample_states(schedule, init_state, keys)[0]  # (chains, samples, nodes)
        spins_pm1 = boolean_spins_to_pm1(samples)
        magnetization = jnp.mean(spins_pm1, axis=-1)  # (chains, samples)
        mag_chain0 = magnetization[0]
        acf = autocorrelation_1d(mag_chain0, max_lag=20)

        last_spins_bool = samples[0, -1, :]
        last_original = bundle.spins_in_original_order(last_spins_bool[None, :])[0]
        last_sample = jax.device_get(boolean_spins_to_pm1(last_original))
        last_path = context.paths.output_dir / "ising_last_sample.npy"
        np.save(last_path, last_sample)

        metrics = {
            "grid": cfg.grid_shape,
            "beta": cfg.beta,
            "coupling": cfg.coupling,
            "mag_mean": float(jnp.mean(magnetization)),
            "mag_std": float(jnp.std(magnetization)),
            "acf_lag1": float(acf[1]),
        }
        artifacts = {
            "last_sample_path": str(last_path),
            "acf": jax.device_get(acf),
        }
        return ExperimentOutput(metrics=metrics, artifacts=artifacts)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a grid Ising experiment with THRML.")
    parser.add_argument("--grid", type=int, nargs=2, default=(32, 32), metavar=("ROWS", "COLS"))
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--coupling", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--steps-per-sample", type=int, default=5)
    parser.add_argument("--chains", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--periodic", action="store_true")
    parser.add_argument("--output-dir", type=str, default="outputs/ising")
    return parser


def main(argv=None):
    parser = build_argparser()
    args = parser.parse_args(argv)
    schedule = SamplingConfig(
        warmup=args.warmup,
        samples=args.samples,
        steps_per_sample=args.steps_per_sample,
    )
    config = GridIsingConfig(
        grid_shape=tuple(args.grid),
        beta=args.beta,
        coupling=args.coupling,
        schedule=schedule,
        chains=args.chains,
        seed=args.seed,
        periodic=args.periodic,
    )
    experiment = GridIsingExperiment(config)
    context = ExperimentContext(output_dir=args.output_dir, seed=args.seed)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    print(result.summary())


if __name__ == "__main__":  # pragma: no cover
    main()
