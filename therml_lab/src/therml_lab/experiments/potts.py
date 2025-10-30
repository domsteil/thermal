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
from ..programs import (
    build_categorical_sampling_inputs,
    categorical_program_from_graph,
    spin_schedule_from_config,
)
from .base import BaseExperiment, ExperimentOutput


@dataclass
class PottsConfig:
    grid_shape: Tuple[int, int] = (32, 32)
    n_categories: int = 4
    beta: float = 1.0
    coupling: float = 0.8
    bias_strength: float = 0.0
    bias_span: int = 64
    schedule: SamplingConfig = SamplingConfig()
    chains: int = 32
    seed: int = 0
    periodic: bool = False


class PottsExperiment(BaseExperiment):
    name = "potts"

    def __init__(self, config: PottsConfig):
        self.config = config

    def execute(self, context: ExperimentContext) -> ExperimentOutput:
        cfg = self.config
        if cfg.n_categories < 2:
            raise ValueError("n_categories must be at least 2 for a Potts model.")

        G, u_nodes, v_nodes, node_order = grid_graph(cfg.grid_shape, periodic=cfg.periodic)
        edge_count = len(u_nodes)

        pair_weights = None
        if edge_count > 0:
            pair_template = cfg.coupling * jnp.eye(cfg.n_categories, dtype=jnp.float32)
            pair_weights = cfg.beta * jnp.broadcast_to(pair_template, (edge_count, cfg.n_categories, cfg.n_categories))

        bias_weights = None
        if cfg.bias_strength > 0:
            indices = jnp.arange(len(node_order))
            bias_labels = (indices // max(1, cfg.bias_span)) % cfg.n_categories
            bias_weights = cfg.beta * cfg.bias_strength * jax.nn.one_hot(
                bias_labels, cfg.n_categories, dtype=jnp.float32
            )

        bundle = categorical_program_from_graph(
            G,
            u_nodes,
            v_nodes,
            pair_weights=pair_weights,
            bias_weights=bias_weights,
            n_categories=cfg.n_categories,
        )
        schedule = spin_schedule_from_config(cfg.schedule)

        init_state, key, _ = build_categorical_sampling_inputs(
            bundle.spec, cfg.chains, cfg.seed, cfg.n_categories
        )
        keys = jax.random.split(key, cfg.chains)
        samples = bundle.sample_states(schedule, init_state, keys)[0]  # (chains, samples, nodes)

        chains, n_samples, n_nodes = samples.shape
        flat = samples.reshape(chains * n_samples, n_nodes)
        flat_original = bundle.labels_in_original_order(flat)
        labels_original = flat_original.reshape(chains, n_samples, n_nodes).astype(jnp.int32)

        hist = jnp.mean(
            jax.nn.one_hot(labels_original, cfg.n_categories, dtype=jnp.float32),
            axis=(0, 1),
        )
        label_entropy = -jnp.sum(hist * jnp.log(jnp.clip(hist, 1e-9, 1.0)))
        majority_fraction = float(jnp.max(hist))

        final_labels = labels_original[0, -1]
        sample_path = context.paths.output_dir / "potts_final.npy"
        np.save(sample_path, np.array(final_labels, dtype=np.uint8))

        metrics = {
            "grid": cfg.grid_shape,
            "n_categories": cfg.n_categories,
            "beta": cfg.beta,
            "coupling": cfg.coupling,
            "label_entropy": float(label_entropy),
            "majority_fraction": majority_fraction,
        }
        artifacts = {
            "label_histogram": np.array(hist, dtype=np.float32),
            "final_sample_path": str(sample_path),
        }
        return ExperimentOutput(metrics=metrics, artifacts=artifacts)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a categorical Potts sampler on a grid.")
    parser.add_argument("--grid", type=int, nargs=2, default=(32, 32), metavar=("ROWS", "COLS"))
    parser.add_argument("--classes", type=int, default=4)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--coupling", type=float, default=0.8)
    parser.add_argument("--bias-strength", type=float, default=0.0)
    parser.add_argument("--bias-span", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--steps-per-sample", type=int, default=5)
    parser.add_argument("--chains", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--periodic", action="store_true")
    parser.add_argument("--output-dir", type=str, default="outputs/potts")
    return parser


def main(argv=None):
    parser = build_argparser()
    args = parser.parse_args(argv)
    schedule = SamplingConfig(
        warmup=args.warmup,
        samples=args.samples,
        steps_per_sample=args.steps_per_sample,
    )
    config = PottsConfig(
        grid_shape=tuple(args.grid),
        n_categories=args.classes,
        beta=args.beta,
        coupling=args.coupling,
        bias_strength=args.bias_strength,
        bias_span=args.bias_span,
        schedule=schedule,
        chains=args.chains,
        seed=args.seed,
        periodic=args.periodic,
    )
    experiment = PottsExperiment(config)
    context = ExperimentContext(output_dir=args.output_dir, seed=args.seed)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    print(result.summary())


if __name__ == "__main__":  # pragma: no cover
    main()
