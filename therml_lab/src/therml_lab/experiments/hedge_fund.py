from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import networkx as nx

from ..config import SamplingConfig
from ..framework import ExperimentContext, ExperimentRunner
from ..programs import (
    boolean_spins_to_pm1,
    build_spin_sampling_inputs,
    spin_program_from_graph,
    spin_schedule_from_config,
)
from .base import BaseExperiment, ExperimentOutput


@dataclass
class HedgeFundConfig:
    num_assets: int = 60
    sectors: int = 8
    factors: int = 5
    chains: int = 64
    restarts: int = 128
    schedule: SamplingConfig = SamplingConfig(warmup=35, samples=40, steps_per_sample=5)
    alpha_scale: float = 0.12
    risk_aversion: float = 0.6
    sector_penalty: float = 0.18
    leverage_bias: float = 0.05
    seed: int = 0
    top_k: int = 20


class HedgeFundExperiment(BaseExperiment):
    name = "hedge_fund"

    def __init__(self, config: HedgeFundConfig):
        self.config = config

    def execute(self, context: ExperimentContext) -> ExperimentOutput:
        cfg = self.config
        data = _synthetic_assets(cfg)

        bundle = spin_program_from_graph(
            data.graph,
            data.edge_u_nodes,
            data.edge_v_nodes,
            J_edges=data.couplings,
            h_nodes=data.bias,
        )
        schedule = spin_schedule_from_config(cfg.schedule)
        init_state, key, _ = build_spin_sampling_inputs(bundle.spec, cfg.restarts, cfg.seed)
        keys = jax.random.split(key, cfg.restarts)
        samples = bundle.sample_states(schedule, init_state, keys)[0][:, -1, :]

        spins = boolean_spins_to_pm1(samples)
        longs = 0.5 * (spins + 1.0)
        shorts = 1.0 - longs

        alpha = jnp.dot(longs, data.alpha) - jnp.dot(shorts, data.alpha * 0.5)
        factor_exp = jnp.einsum("bi,if->bf", spins, data.factor_loadings)
        factor_risk = jnp.sum(jnp.square(factor_exp), axis=-1)
        sector_net = jnp.abs(jnp.einsum("bi,is->bs", spins, data.sector_matrix))
        sector_risk = jnp.sum(sector_net, axis=-1)

        objective = -alpha + cfg.risk_aversion * (factor_risk + 0.5 * sector_risk)

        best_idx = int(jnp.argmin(objective))
        best_spins = np.array(spins[best_idx])
        best_alpha = float(alpha[best_idx])
        best_factor_risk = float(factor_risk[best_idx])

        alpha_np = np.array(data.alpha)
        top_order = np.argsort(-best_spins * alpha_np)
        top_assets = np.array(data.asset_names)[top_order[: cfg.top_k]]

        plan_path = context.paths.output_dir / "hedge_fund_positions.npy"
        np.save(plan_path, np.stack([best_spins, alpha_np], axis=1))

        metrics = {
            "assets": cfg.num_assets,
            "sectors": cfg.sectors,
            "alpha": best_alpha,
            "factor_risk": best_factor_risk,
            "sector_risk": float(sector_risk[best_idx]),
            "net_leverage": float(np.mean(best_spins)),
        }
        artifacts = {
            "positions_path": str(plan_path),
            "top_assets": top_assets,
            "factor_exposure": np.array(factor_exp[best_idx]),
        }
        return ExperimentOutput(metrics=metrics, artifacts=artifacts)


@dataclass
class SyntheticAssetData:
    graph: nx.Graph
    edge_u_nodes: Sequence[object]
    edge_v_nodes: Sequence[object]
    bias: jnp.ndarray
    couplings: jnp.ndarray
    alpha: jnp.ndarray
    factor_loadings: jnp.ndarray
    sector_matrix: np.ndarray
    asset_names: np.ndarray


def _synthetic_assets(cfg: HedgeFundConfig) -> SyntheticAssetData:
    rng = np.random.default_rng(cfg.seed)
    asset_names = np.array([f"Asset_{i:03d}" for i in range(cfg.num_assets)])
    sectors = rng.integers(0, cfg.sectors, size=cfg.num_assets)

    factor_loadings = rng.normal(0.0, 1.0, size=(cfg.num_assets, cfg.factors)).astype(np.float32)
    factor_premia = rng.normal(0.03, 0.02, size=(cfg.factors,)).astype(np.float32)
    idio_alpha = rng.normal(0.0, cfg.alpha_scale, size=(cfg.num_assets,)).astype(np.float32)
    alpha = factor_loadings @ factor_premia + idio_alpha

    leverage_penalty = cfg.leverage_bias * np.ones((cfg.num_assets,), dtype=np.float32)
    bias = jnp.array(alpha - leverage_penalty, dtype=jnp.float32)

    G = nx.Graph()
    nodes = [object() for _ in range(cfg.num_assets)]
    for node in nodes:
        G.add_node(node)

    edge_u_nodes = []
    edge_v_nodes = []
    couplings = []
    for i in range(cfg.num_assets):
        for j in range(i + 1, cfg.num_assets):
            if sectors[i] == sectors[j]:
                G.add_edge(nodes[i], nodes[j])
                edge_u_nodes.append(nodes[i])
                edge_v_nodes.append(nodes[j])
                couplings.append(cfg.sector_penalty)
            elif rng.random() < 0.05:
                G.add_edge(nodes[i], nodes[j])
                edge_u_nodes.append(nodes[i])
                edge_v_nodes.append(nodes[j])
                couplings.append(0.05 * cfg.sector_penalty)

    if couplings:
        couplings_arr = jnp.array(couplings, dtype=jnp.float32)
    else:
        couplings_arr = jnp.zeros((0,), dtype=jnp.float32)

    sector_matrix = np.zeros((cfg.num_assets, cfg.sectors), dtype=np.float32)
    sector_matrix[np.arange(cfg.num_assets), sectors] = 1.0

    return SyntheticAssetData(
        graph=G,
        edge_u_nodes=edge_u_nodes,
        edge_v_nodes=edge_v_nodes,
        bias=bias,
        couplings=couplings_arr,
        alpha=jnp.array(alpha, dtype=jnp.float32),
        factor_loadings=jnp.array(factor_loadings, dtype=jnp.float32),
        sector_matrix=sector_matrix,
        asset_names=asset_names,
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hedge fund long/short optimisation via p-bits.")
    parser.add_argument("--assets", type=int, default=60)
    parser.add_argument("--sectors", type=int, default=8)
    parser.add_argument("--factors", type=int, default=5)
    parser.add_argument("--chains", type=int, default=64)
    parser.add_argument("--restarts", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=35)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--alpha-scale", type=float, default=0.12)
    parser.add_argument("--risk-aversion", type=float, default=0.6)
    parser.add_argument("--sector-penalty", type=float, default=0.18)
    parser.add_argument("--leverage-bias", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="outputs/hedge_fund")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_argparser()
    args = parser.parse_args(argv)
    schedule = SamplingConfig(warmup=args.warmup, samples=args.samples, steps_per_sample=args.steps)
    config = HedgeFundConfig(
        num_assets=args.assets,
        sectors=args.sectors,
        factors=args.factors,
        chains=args.chains,
        restarts=args.restarts,
        schedule=schedule,
        alpha_scale=args.alpha_scale,
        risk_aversion=args.risk_aversion,
        sector_penalty=args.sector_penalty,
        leverage_bias=args.leverage_bias,
        seed=args.seed,
    )
    experiment = HedgeFundExperiment(config)
    context = ExperimentContext(output_dir=args.output_dir, seed=args.seed)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    print(result.summary())


if __name__ == "__main__":  # pragma: no cover
    main()
*** End Patch
