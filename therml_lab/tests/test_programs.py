import jax
import jax.numpy as jnp
import pytest

thrml = pytest.importorskip("thrml")

from therml_lab.config import AnnealSchedule, AnnealStage, SamplingConfig
from therml_lab.experiments.annealed_ising import AnnealedIsingConfig, AnnealedIsingExperiment
from therml_lab.experiments.potts import PottsConfig, PottsExperiment
from therml_lab.experiments.portfolio import PortfolioConfig, PortfolioExperiment
from therml_lab.experiments.fraud_detection import FraudDetectionConfig, FraudDetectionExperiment
from therml_lab.experiments.liquidity_routing import RoutingConfig, LiquidityRoutingExperiment
from therml_lab.experiments.hedge_fund import HedgeFundConfig, HedgeFundExperiment
from therml_lab.framework import ExperimentContext, ExperimentRunner
from therml_lab.graphs import grid_graph
from therml_lab.programs import (
    boolean_spins_to_pm1,
    build_categorical_sampling_inputs,
    build_spin_sampling_inputs,
    categorical_program_from_graph,
    spin_program_from_graph,
    spin_schedule_from_config,
)


def test_spin_program_blocks():
    G, u_nodes, v_nodes, node_order = grid_graph((4, 4))
    J = jnp.ones((len(u_nodes),), dtype=jnp.float32)
    h = jnp.zeros((len(node_order),), dtype=jnp.float32)
    bundle = spin_program_from_graph(G, u_nodes, v_nodes, J_edges=J, h_nodes=h)
    assert len(bundle.spec.free_blocks) in (2, 3)
    assert bundle.program is not None
    assert len(bundle.spin_order) == len(node_order)
    spins_bool = jnp.array([[True] * len(bundle.spin_order)])
    blocks = bundle.blocks_from_spins(spins_bool)
    reconstructed = bundle.spins_from_blocks(blocks)
    assert jnp.array_equal(spins_bool, reconstructed)


def test_spin_bundle_with_parameters():
    G, u_nodes, v_nodes, node_order = grid_graph((4, 4))
    J = jnp.ones((len(u_nodes),), dtype=jnp.float32)
    h = jnp.zeros((len(node_order),), dtype=jnp.float32)
    bundle = spin_program_from_graph(G, u_nodes, v_nodes, J_edges=J, h_nodes=h)
    new_bundle = bundle.with_parameters(2.0 * J, h)
    assert new_bundle.spec is bundle.spec
    assert new_bundle.program is not bundle.program
    assert len(new_bundle.spin_order) == len(bundle.spin_order)


def test_boolean_to_pm1():
    data = jnp.array([[True, False], [False, False]])
    converted = boolean_spins_to_pm1(data)
    assert jnp.array_equal(converted, jnp.array([[1.0, -1.0], [-1.0, -1.0]]))


def test_categorical_program_bundle():
    G, u_nodes, v_nodes, node_order = grid_graph((3, 3))
    n_cat = 3
    edge_count = len(u_nodes)
    pair_weights = jnp.ones((edge_count, n_cat, n_cat), dtype=jnp.float32)
    bias_weights = jnp.zeros((len(node_order), n_cat), dtype=jnp.float32)
    bundle = categorical_program_from_graph(
        G,
        u_nodes,
        v_nodes,
        pair_weights=pair_weights,
        bias_weights=bias_weights,
        n_categories=n_cat,
    )
    labels = jnp.zeros((1, len(node_order)), dtype=jnp.uint8)
    blocks = bundle.blocks_from_labels(labels)
    reconstructed = bundle.labels_from_blocks(blocks)
    assert jnp.array_equal(labels, reconstructed)


def test_spin_bundle_sampling_shapes():
    G, u_nodes, v_nodes, node_order = grid_graph((2, 2))
    J = 0.5 * jnp.ones((len(u_nodes),), dtype=jnp.float32)
    h = jnp.zeros((len(node_order),), dtype=jnp.float32)
    bundle = spin_program_from_graph(G, u_nodes, v_nodes, J_edges=J, h_nodes=h)
    schedule = spin_schedule_from_config(SamplingConfig(warmup=1, samples=2, steps_per_sample=1))
    init_state, key, _ = build_spin_sampling_inputs(bundle.spec, n_chains=4, seed=0)
    keys = jax.random.split(key, 4)
    samples = bundle.sample_states(schedule, init_state, keys, jit=False)[0]
    assert samples.shape == (4, 2, len(node_order))


def test_categorical_bundle_sampling_shapes():
    G, u_nodes, v_nodes, node_order = grid_graph((2, 2))
    n_cat = 3
    edge_count = len(u_nodes)
    pair_weights = jnp.ones((edge_count, n_cat, n_cat), dtype=jnp.float32)
    bias_weights = jnp.zeros((len(node_order), n_cat), dtype=jnp.float32)
    bundle = categorical_program_from_graph(
        G,
        u_nodes,
        v_nodes,
        pair_weights=pair_weights,
        bias_weights=bias_weights,
        n_categories=n_cat,
    )
    schedule = spin_schedule_from_config(SamplingConfig(warmup=1, samples=2, steps_per_sample=1))
    init_state, key, _ = build_categorical_sampling_inputs(bundle.spec, n_chains=4, seed=0, n_categories=n_cat)
    keys = jax.random.split(key, 4)
    samples = bundle.sample_states(schedule, init_state, keys, jit=False)[0]
    assert samples.shape == (4, 2, len(node_order))


def test_annealed_ising_runs(tmp_path):
    schedule = AnnealSchedule(stages=(AnnealStage(beta=0.4, steps=3), AnnealStage(beta=0.8, steps=3)))
    config = AnnealedIsingConfig(
        grid_shape=(2, 2),
        coupling=0.3,
        chains=4,
        seed=0,
        stage_warmup=2,
        anneal=schedule,
    )
    experiment = AnnealedIsingExperiment(config)
    context = ExperimentContext(output_dir=str(tmp_path), seed=0)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    assert "final_energy_mean" in result.metrics


def test_potts_experiment_runs(tmp_path):
    schedule = SamplingConfig(warmup=2, samples=3, steps_per_sample=1)
    config = PottsConfig(
        grid_shape=(2, 2),
        n_categories=3,
        beta=0.6,
        coupling=0.5,
        bias_strength=0.1,
        bias_span=2,
        schedule=schedule,
        chains=4,
        seed=0,
    )
    experiment = PottsExperiment(config)
    context = ExperimentContext(output_dir=str(tmp_path), seed=0)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    assert "label_entropy" in result.metrics


def test_portfolio_experiment_runs(tmp_path):
    config = PortfolioConfig(
        num_assets=8,
        risk_aversion=0.6,
        return_scale=0.2,
        restarts=16,
        chains=8,
        warmup=10,
        steps_per_sample=15,
        samples=1,
        seed=0,
    )
    experiment = PortfolioExperiment(config)
    context = ExperimentContext(output_dir=str(tmp_path), seed=0)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    assert "best_return" in result.metrics


def test_fraud_detection_experiment_runs(tmp_path):
    config = FraudDetectionConfig(
        num_transactions=20,
        wallets=6,
        risk_temperature=1.0,
        coupling_strength=0.3,
        chains=4,
        restarts=8,
        schedule=SamplingConfig(warmup=5, samples=3, steps_per_sample=2),
        top_k=3,
        seed=0,
    )
    experiment = FraudDetectionExperiment(config)
    context = ExperimentContext(output_dir=str(tmp_path), seed=0)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    assert "top_scores" in result.artifacts


def test_liquidity_routing_experiment_runs(tmp_path):
    config = RoutingConfig(
        num_pairs=10,
        routes_per_pair=3,
        fee_levels=3,
        chains=4,
        restarts=6,
        schedule=SamplingConfig(warmup=5, samples=3, steps_per_sample=2),
        seed=0,
    )
    experiment = LiquidityRoutingExperiment(config)
    context = ExperimentContext(output_dir=str(tmp_path), seed=0)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    assert "routing_plan_path" in result.artifacts


def test_hedge_fund_experiment_runs(tmp_path):
    config = HedgeFundConfig(
        num_assets=12,
        sectors=3,
        factors=2,
        chains=4,
        restarts=6,
        schedule=SamplingConfig(warmup=5, samples=3, steps_per_sample=2),
        seed=0,
    )
    experiment = HedgeFundExperiment(config)
    context = ExperimentContext(output_dir=str(tmp_path), seed=0)
    runner = ExperimentRunner(experiment)
    result = runner.run(context)
    assert "positions_path" in result.artifacts
