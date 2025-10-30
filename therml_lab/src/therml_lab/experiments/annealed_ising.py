from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ..config import AnnealSchedule, AnnealStage
from ..framework import ExperimentContext, ExperimentRunner
from ..graphs import grid_graph
from ..observers import energy_from_spins
from ..programs import (
    SpinProgramBundle,
    boolean_spins_to_pm1,
    build_spin_sampling_inputs,
    spin_program_from_graph,
)
from .base import BaseExperiment, ExperimentOutput


def _default_schedule() -> AnnealSchedule:
    return AnnealSchedule(
        stages=(
            AnnealStage(beta=0.5, steps=50),
            AnnealStage(beta=1.0, steps=100),
            AnnealStage(beta=1.5, steps=150),
        )
    )


@dataclass
class AnnealedIsingConfig:
    grid_shape: Tuple[int, int] = (32, 32)
    coupling: float = 0.5
    chains: int = 64
    seed: int = 0
    periodic: bool = False
    stage_warmup: int = 50
    anneal: AnnealSchedule = field(default_factory=_default_schedule)


class AnnealedIsingExperiment(BaseExperiment):
    name = "annealed_ising"

    def __init__(self, config: AnnealedIsingConfig):
        self.config = config

    def execute(self, context: ExperimentContext) -> ExperimentOutput:
        cfg = self.config
        if not cfg.anneal.stages:
            raise ValueError("Anneal schedule must contain at least one stage.")

        G, u_nodes, v_nodes, node_order = grid_graph(cfg.grid_shape, periodic=cfg.periodic)
        base_J = cfg.coupling * jnp.ones((len(u_nodes),), dtype=jnp.float32)
        base_h = jnp.zeros((len(node_order),), dtype=jnp.float32)

        # stage 0 program
        initial_stage = cfg.anneal.stages[0]
        bundle = spin_program_from_graph(
            G,
            u_nodes,
            v_nodes,
            J_edges=initial_stage.beta * base_J,
            h_nodes=initial_stage.beta * base_h,
        )

        init_state, key, _ = build_spin_sampling_inputs(bundle.spec, cfg.chains, cfg.seed)
        state = init_state

        from thrml.block_sampling import SamplingSchedule

        node_index = {n: i for i, n in enumerate(bundle.original_nodes)}
        u_idx = jnp.array([node_index[n] for n in u_nodes], dtype=jnp.int32)
        v_idx = jnp.array([node_index[n] for n in v_nodes], dtype=jnp.int32)

        stage_metrics: List[dict] = []
        final_spins_pm1 = None

        for stage_idx, stage in enumerate(cfg.anneal.stages):
            if stage_idx > 0:
                bundle = bundle.with_parameters(stage.beta * base_J, stage.beta * base_h)

            schedule = SamplingSchedule(
                n_warmup=cfg.stage_warmup if stage_idx == 0 else 0,
                n_samples=1,
                steps_per_sample=stage.steps,
            )

            stage_key, key = jax.random.split(key)
            chain_keys = jax.random.split(stage_key, cfg.chains)
            samples = bundle.sample_states(schedule, state, chain_keys)[0][:, -1, :]  # (chains, nodes)
            spins_bool_original = bundle.spins_in_original_order(samples)
            spins_pm1 = boolean_spins_to_pm1(spins_bool_original)
            final_spins_pm1 = spins_pm1

            magnetization = jnp.mean(spins_pm1, axis=-1)
            energies = energy_from_spins(spins_pm1, u_idx, v_idx, base_J, base_h)

            stage_metrics.append(
                {
                    "stage": stage_idx,
                    "beta": float(stage.beta),
                    "steps": int(stage.steps),
                    "energy_mean": float(jnp.mean(energies)),
                    "energy_min": float(jnp.min(energies)),
                    "mag_mean": float(jnp.mean(magnetization)),
                    "mag_std": float(jnp.std(magnetization)),
                }
            )

            # Prepare state for next stage
            state = bundle.blocks_from_spins(samples)

        assert final_spins_pm1 is not None
        final_sample = jax.device_get(final_spins_pm1[0])
        sample_path = context.paths.output_dir / "annealed_ising_final.npy"
        np.save(sample_path, final_sample)

        metrics = {
            "stages": len(cfg.anneal.stages),
            "final_beta": float(cfg.anneal.stages[-1].beta),
            "final_energy_mean": stage_metrics[-1]["energy_mean"],
            "final_energy_min": stage_metrics[-1]["energy_min"],
            "final_mag_mean": stage_metrics[-1]["mag_mean"],
        }
        artifacts = {
            "stage_metrics": stage_metrics,
            "final_sample_path": str(sample_path),
        }
        return ExperimentOutput(metrics=metrics, artifacts=artifacts)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a multi-stage annealed Ising sampler.")
    parser.add_argument("--grid", type=int, nargs=2, default=(32, 32), metavar=("ROWS", "COLS"))
    parser.add_argument("--coupling", type=float, default=0.5)
    parser.add_argument("--chains", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--periodic", action="store_true")
    parser.add_argument("--stage-warmup", type=int, default=50)
    parser.add_argument(
        "--betas",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 1.5],
        help="Sequence of beta values for annealing.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[50, 100, 150],
        help="Steps per beta stage (same length as --betas or single value).",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/annealed_ising")
    return parser


def _build_schedule(betas: List[float], steps: List[int]) -> AnnealSchedule:
    if len(steps) == 1 and len(betas) > 1:
        steps = steps * len(betas)
    if len(steps) != len(betas):
        raise ValueError("--steps must be length 1 or match --betas.")
    return AnnealSchedule(stages=tuple(AnnealStage(beta=b, steps=s) for b, s in zip(betas, steps)))


def main(argv=None):
    parser = build_argparser()
    args = parser.parse_args(argv)
    schedule = _build_schedule(args.betas, args.steps)
    config = AnnealedIsingConfig(
        grid_shape=tuple(args.grid),
        coupling=args.coupling,
        chains=args.chains,
        seed=args.seed,
        periodic=args.periodic,
        stage_warmup=args.stage_warmup,
        anneal=schedule,
    )
    experiment = AnnealedIsingExperiment(config)
    context = ExperimentContext(output_dir=args.output_dir, seed=args.seed)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    print(result.summary())


if __name__ == "__main__":  # pragma: no cover
    main()
