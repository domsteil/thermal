from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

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
class FraudDetectionConfig:
    num_transactions: int = 120
    wallets: int = 30
    risk_temperature: float = 1.2
    coupling_strength: float = 0.35
    high_risk_ratio: float = 0.12
    chains: int = 64
    restarts: int = 128
    schedule: SamplingConfig = SamplingConfig(warmup=30, samples=40, steps_per_sample=4)
    seed: int = 0
    top_k: int = 10


class FraudDetectionExperiment(BaseExperiment):
    name = "fraud_detection"

    def __init__(self, config: FraudDetectionConfig):
        self.config = config

    def execute(self, context: ExperimentContext) -> ExperimentOutput:
        cfg = self.config
        data = _synthetic_transactions(
            num_transactions=cfg.num_transactions,
            wallets=cfg.wallets,
            high_risk_ratio=cfg.high_risk_ratio,
            seed=cfg.seed,
        )

        G = data.graph
        node_order = data.order

        h_nodes = cfg.risk_temperature * (data.feature_scores - 0.5)
        J_edges = cfg.coupling_strength * jnp.ones((len(data.edge_u),), dtype=jnp.float32)

        bundle = spin_program_from_graph(
            G=G,
            u_nodes=list(data.edge_u_nodes),
            v_nodes=list(data.edge_v_nodes),
            J_edges=J_edges,
            h_nodes=h_nodes,
        )

        schedule = spin_schedule_from_config(cfg.schedule)
        init_state, key, _ = build_spin_sampling_inputs(bundle.spec, cfg.restarts, cfg.seed)
        keys = jax.random.split(key, cfg.restarts)
        samples = bundle.sample_states(schedule, init_state, keys)[0]  # (restarts, samples, nodes)
        spins_pm1 = boolean_spins_to_pm1(samples)

        suspicion_prob = 0.5 * (1.0 + jnp.mean(spins_pm1, axis=(0, 1)))
        suspicious_order = jnp.argsort(-suspicion_prob)
        top_k = int(min(cfg.top_k, suspicion_prob.size))
        top_indices = suspicious_order[:top_k]

        result_table = np.stack(
            [
                np.array(top_indices),
                np.array(suspicion_prob[top_indices]),
                np.array(data.feature_scores[top_indices]),
            ],
            axis=1,
        )

        output_path = context.paths.output_dir / "fraud_top_scores.npy"
        np.save(output_path, result_table)

        metrics = {
            "transactions": cfg.num_transactions,
            "wallets": cfg.wallets,
            "avg_suspicion": float(jnp.mean(suspicion_prob)),
            "max_suspicion": float(jnp.max(suspicion_prob)),
            "top_index": int(top_indices[0]) if top_k else -1,
        }
        artifacts = {
            "scores_path": str(output_path),
            "top_scores": result_table,
        }
        return ExperimentOutput(metrics=metrics, artifacts=artifacts)


@dataclass
class SyntheticFraudData:
    graph: nx.Graph
    order: Sequence[object]
    edge_u: Sequence[int]
    edge_v: Sequence[int]
    edge_u_nodes: Sequence[object]
    edge_v_nodes: Sequence[object]
    feature_scores: jnp.ndarray


def _synthetic_transactions(
    num_transactions: int,
    wallets: int,
    high_risk_ratio: float,
    seed: int,
) -> SyntheticFraudData:
    rng = np.random.default_rng(seed)
    cluster_assign = rng.integers(0, wallets, size=num_transactions)

    latent_fraud = rng.uniform(0.0, 1.0, size=wallets) < high_risk_ratio * 3.0
    features = []
    for idx in range(num_transactions):
        risk_wallet = latent_fraud[cluster_assign[idx]]
        base = rng.beta(2.0, 5.0)
        if risk_wallet:
            base = rng.beta(5.0, 2.0)
        value_spike = rng.exponential(scale=1.0 + 4.0 * base)
        peer_overlap = rng.uniform(0.0, 1.0)
        features.append((base, value_spike, peer_overlap))

    features = np.array(features, dtype=np.float32)
    feature_scores = _feature_to_risk(features)

    nodes = [object() for _ in range(num_transactions)]
    G = nx.Graph()
    for node in nodes:
        G.add_node(node)

    edges = []
    for wallet_id in range(wallets):
        wallet_nodes = np.where(cluster_assign == wallet_id)[0]
        if wallet_nodes.size <= 1:
            continue
        for i in range(wallet_nodes.size):
            for j in range(i + 1, wallet_nodes.size):
                edges.append((wallet_nodes[i], wallet_nodes[j]))

    # temporal proximity edges
    sorted_idx = np.argsort(feature_scores)
    for i in range(num_transactions - 1):
        edges.append((sorted_idx[i], sorted_idx[i + 1]))

    for u, v in edges:
        G.add_edge(nodes[u], nodes[v])

    u_nodes = [nodes[u] for u, _ in edges]
    v_nodes = [nodes[v] for _, v in edges]

    return SyntheticFraudData(
        graph=G,
        order=nodes,
        edge_u=[u for u, _ in edges],
        edge_v=[v for _, v in edges],
        edge_u_nodes=u_nodes,
        edge_v_nodes=v_nodes,
        feature_scores=jnp.array(feature_scores, dtype=jnp.float32),
    )


def _feature_to_risk(features: np.ndarray) -> np.ndarray:
    base, value_spike, peer_overlap = features.T
    score = 0.55 * base + 0.35 * np.tanh(value_spike / 3.0) + 0.25 * peer_overlap
    score = np.clip(score, 0.0, 1.0)
    return score


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fraud detection via p-bit sampling.")
    parser.add_argument("--transactions", type=int, default=120)
    parser.add_argument("--wallets", type=int, default=30)
    parser.add_argument("--risk-temperature", type=float, default=1.2)
    parser.add_argument("--coupling", type=float, default=0.35)
    parser.add_argument("--high-risk-ratio", type=float, default=0.12)
    parser.add_argument("--chains", type=int, default=64)
    parser.add_argument("--restarts", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="outputs/fraud_detection")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_argparser()
    args = parser.parse_args(argv)
    schedule = SamplingConfig(
        warmup=args.warmup,
        samples=args.samples,
        steps_per_sample=args.steps,
    )
    config = FraudDetectionConfig(
        num_transactions=args.transactions,
        wallets=args.wallets,
        risk_temperature=args.risk_temperature,
        coupling_strength=args.coupling,
        high_risk_ratio=args.high_risk_ratio,
        chains=args.chains,
        restarts=args.restarts,
        schedule=schedule,
        top_k=args.top_k,
        seed=args.seed,
    )
    experiment = FraudDetectionExperiment(config)
    context = ExperimentContext(output_dir=args.output_dir, seed=args.seed)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    print(result.summary())


if __name__ == "__main__":  # pragma: no cover
    main()
