# THRML Lab Usage Guide

This guide explains how to use the THRML Lab framework to prototype probabilistic graphical models, experiment with sampling schedules, and extend the project with your own workflows. It complements the quickstart by diving deeper into the building blocks and showing how they fit together.

---

## 1. Project anatomy

THRML Lab mirrors the abstractions in THRML itself:

- **Graphs (`therml_lab.graphs`)** build local, hardware-friendly structures (grids, Erdős–Rényi) and compute colorings.
- **Program bundles (`therml_lab.programs`)** turn graphs into executable `SpinProgramBundle` or `CategoricalProgramBundle` instances. They keep track of node order, block structure, and provide helpers to resample or re-map states.
- **Experiments (`therml_lab.experiments`)** combine bundles with schedules, observers, and post-processing to form runnable demos (Ising, annealed Ising, Potts, Max-Cut).
- **Framework (`therml_lab.framework`)** supplies an `ExperimentRunner`, `ExperimentContext`, and paths/seed handling.
- **Config (`therml_lab.config`)** wraps sampling and annealing schedules with lightweight dataclasses.

With these pieces you can either call the ready-made CLI experiments or compose your own programmatic workflows.

---

## 2. Building a spin sampler programmatically

```python
import jax
import jax.numpy as jnp

from therml_lab.graphs import grid_graph
from therml_lab.programs import (
    spin_program_from_graph,
    build_spin_sampling_inputs,
    spin_schedule_from_config,
)
from therml_lab.config import SamplingConfig
from therml_lab.observers import autocorrelation_1d
from therml_lab.programs import boolean_spins_to_pm1

# 1) Graph + couplings
G, u_nodes, v_nodes, node_order = grid_graph((16, 16))
J = 0.6 * jnp.ones((len(u_nodes),), dtype=jnp.float32)
h = jnp.zeros((len(node_order),), dtype=jnp.float32)

# 2) Build a spin bundle (initialises the THRML program)
bundle = spin_program_from_graph(G, u_nodes, v_nodes, J_edges=J, h_nodes=h)

# 3) Prepare schedule and initial state
schedule = spin_schedule_from_config(SamplingConfig(warmup=50, samples=100, steps_per_sample=5))
init_state, key, _ = build_spin_sampling_inputs(bundle.spec, n_chains=32, seed=0)
keys = jax.random.split(key, 32)

# 4) Run the sampler (returns list of observed blocks)
samples_bool = bundle.sample_states(schedule, init_state, keys)[0]       # (chains, samples, nodes)
spins_pm1 = boolean_spins_to_pm1(samples_bool)

# 5) Basic diagnostics
magnetization = jnp.mean(spins_pm1, axis=-1)                             # (chains, samples)
acf = autocorrelation_1d(magnetization[0], max_lag=20)
print("lag-1 ACF:", float(acf[1]))
```

Key points:

- `SpinProgramBundle.sample_states` handles the `Block` wiring and returns samples in the order of `bundle.spin_order`.
- Use `bundle.spins_in_original_order` if you need the original graph ordering.
- `SamplingConfig` keeps step counts declarative and converts to a THRML `SamplingSchedule`.

---

## 3. Working with categorical (Potts) bundles

```python
from therml_lab.programs import (
    categorical_program_from_graph,
    build_categorical_sampling_inputs,
)
from therml_lab.graphs import grid_graph
import jax.numpy as jnp
import jax

G, u_nodes, v_nodes, node_order = grid_graph((12, 12))
n_cat = 4
edge_count = len(u_nodes)

pair_weights = 0.9 * jnp.eye(n_cat, dtype=jnp.float32)
pair_weights = jnp.broadcast_to(pair_weights, (edge_count, n_cat, n_cat))
bias_weights = jnp.zeros((len(node_order), n_cat), dtype=jnp.float32)

bundle = categorical_program_from_graph(
    G,
    u_nodes,
    v_nodes,
    pair_weights=pair_weights,
    bias_weights=bias_weights,
    n_categories=n_cat,
)

schedule = spin_schedule_from_config(SamplingConfig(warmup=40, samples=150, steps_per_sample=5))
init_state, key, _ = build_categorical_sampling_inputs(bundle.spec, 16, seed=123, n_categories=n_cat)
keys = jax.random.split(key, 16)

samples = bundle.sample_states(schedule, init_state, keys)[0]            # (chains, samples, nodes)
labels = bundle.labels_in_original_order(samples.reshape(-1, len(node_order)))
label_hist = jnp.mean(jax.nn.one_hot(labels, n_cat, dtype=jnp.float32), axis=0)
print("Label histogram:", label_hist)
```

The categorical bundle mirrors the spin case, but all arrays store integer labels. Conversion helpers (`labels_from_blocks`, `labels_in_original_order`) keep block orderings painless.

---

## 4. Using observers and diagnostics

For custom metrics or logging, THRML observers integrate directly with bundles.

```python
from thrml.observers import MomentAccumulatorObserver
from thrml.block_management import Block

# Track the magnetization of a few nodes
moment_nodes = [[[(bundle.spin_order[i],)]] for i in range(8)]
moment_observer = MomentAccumulatorObserver(moment_nodes)

# Run with observation
from thrml.block_sampling import sample_with_observation
carry, moments = sample_with_observation(
    key=key,
    program=bundle.program,
    schedule=schedule,
    init_chain_state=init_state,
    state_clamp=[],
    observation_carry_init=moment_observer.init(),
    f_observe=moment_observer,
)
```

For quick autocorrelation checks, `therml_lab.observers.autocorrelation_1d` computes lag profiles, and `energy_from_spins` / `cut_value` offer energy-related metrics.

---

## 5. Running the packaged experiments

Every experiment under `therml_lab.experiments` exposes a CLI (also invokable via `python -m`). Examples:

```bash
# Grid Ising sampler
python -m therml_lab.experiments.ising --grid 32 32 --beta 1.0 --samples 200

# Potts (categorical) sampler
python -m therml_lab.experiments.potts --grid 48 48 --classes 5 --beta 1.2 --coupling 0.9

# Multi-stage annealing
python -m therml_lab.experiments.annealed_ising --betas 0.5 1.0 1.5 --steps 50 100 150

# Max-Cut optimiser
python -m therml_lab.experiments.maxcut --nodes 200 --edge-prob 0.2 --beta 3.0
```

Each command stores artifacts inside the configured output directory (`ExperimentContext` defaults to `./outputs/<experiment_name>`). For example, the Potts sampler writes the final label map to `potts_final.npy` and prints histogram statistics.

---

## 6. Creating a custom experiment

1. **Define a config dataclass** describing hyperparameters.
2. **Build the bundle** (spin or categorical) inside `execute`.
3. **Prepare schedule, initial state, and RNG keys** with convenience helpers.
4. **Call `bundle.sample_states`** and analyse the outputs.
5. **Return metrics and artifacts** via `ExperimentOutput`.
6. **Drop the module under `src/therml_lab/experiments`** and export it in `experiments/__init__.py`.

You can inherit from `BaseExperiment` to reuse the existing runner infrastructure:

```python
class MyExperiment(BaseExperiment):
    name = "my_experiment"

    def __init__(self, config: MyConfig):
        self.config = config

    def execute(self, context: ExperimentContext) -> ExperimentOutput:
        bundle = spin_program_from_graph(...)
        schedule = spin_schedule_from_config(self.config.schedule)
        init_state, key, _ = build_spin_sampling_inputs(bundle.spec, self.config.chains, self.config.seed)
        keys = jax.random.split(key, self.config.chains)
        samples = bundle.sample_states(schedule, init_state, keys)[0]
        # ... compute metrics ...
        return ExperimentOutput(metrics=metrics, artifacts=artifacts)
```

Finally, add a CLI wrapper (see `potts.py` for a template) so the experiment can be invoked via `python -m therml_lab.experiments.<name>`.

---

## 7. Tips and best practices

- **Re-schedule without rebuilding.** Use `bundle.with_parameters(...)` to adjust couplings (temperature, biases) while reusing the same block structure and program metadata.
- **Keep colours low.** The greedy colouring helpers aim for small block counts; if you customise graphs, inspect `len(bundle.spec.free_blocks)` to understand parallelism.
- **Vectorise chains.** Always generate `keys = jax.random.split(key, n_chains)` and rely on `bundle.sample_states` (internally vmapped) for high-throughput simulation.
- **Minimise recompiles.** Keep shapes/static arguments fixed across runs. The helpers in THRML Lab avoid Python control flow inside JITted functions.
- **Observe early.** When designing new factors, use `MomentAccumulatorObserver` or custom observers to ensure chains mix and moments look sensible before scaling schedules.

---

Happy sampling! If you need a template for a new workload, copy one of the existing experiments, swap in your graph + factors, and leverage the bundle utilities to keep the boilerplate under control.

---

## 8. Financial service p-bit use cases

Below are three example workflows that map naturally onto THRML’s p-bit abstractions:

- **Risk-aware crypto portfolio selection (binary spins).** Represent each asset inclusion as a spin. Encode a quadratic objective `λ·xᵀΣx - μᵀx` where Σ is asset covariance and μ expected returns. The bundled `portfolio.py` experiment generates PSD covariances, converts the QUBO to an Ising sampler, runs multi-start Gibbs, and dumps the best allocation vector.
- **DEX routing & liquidity tiering (categorical Potts).** Treat each venue choice or fee tier as a categorical node. Couplings encourage consistent routing per asset pair while unary biases encode liquidity depths or slippage penalties. Extend `potts.py` by swapping the grid graph for a bipartite asset–venue graph and feeding real-time liquidity as bias weights.
- **On-chain anomaly scoring (hybrid spins).** Flag binary transaction features (velocity, address reuse, protocol combos) via spin nodes with learned local fields, and tether them to latent categorical regime nodes indicating market state. Mix `SpinProgramBundle` and `CategoricalProgramBundle` with `DiscreteEBMFactor` cross-links to build a hybrid sampler that surfaces suspicious clusters without exhaustive search.
- **Cross-chain liquidity routing (categorical Potts).** For each asset pair, treat venue/tier choices as categorical nodes. Couplings encourage consistent routing across correlated pairs while unary biases encode fees, depth, and latency. The `liquidity_routing.py` experiment illustrates how to generate synthetic DEX stats and sample low-cost routing plans.

These examples illustrate how p-bit hardware can accelerate crypto/fintech workloads that are naturally discrete, constraint-heavy, and batched—letting the probabilistic sampler explore allocations, routing sets, or anomaly hypotheses with far less sequential logic than classical heuristics.
