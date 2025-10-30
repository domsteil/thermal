# THRML Lab Quickstart

This guide mirrors the official THRML docs while grounding everything in the `therml_lab` project. Drop it into a notebook or run it as a Python script to validate your stack.

---

## 1. Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Verify that JAX sees your accelerator:

```python
import jax
print(jax.devices())
```

---

## 2. Spin Ising demo (32×32 grid)

```python
from therml_lab.experiments.ising import GridIsingExperiment, GridIsingConfig
from therml_lab.framework import ExperimentRunner, ExperimentContext
from therml_lab.config import SamplingConfig

config = GridIsingConfig(
    grid_shape=(32, 32),
    beta=1.0,
    coupling=0.5,
    schedule=SamplingConfig(warmup=50, samples=200, steps_per_sample=5),
    chains=64,
    seed=0,
)

runner = ExperimentRunner(GridIsingExperiment(config))
context = ExperimentContext(output_dir="outputs/quickstart")
result = runner.run(context)
print(result.summary())
```

What you get:

- Compiled THRML Gibbs sampler with two blocks (checkerboard).
- Vectorized sampling over 64 chains.
- Moment and autocorrelation diagnostics saved alongside plots.

---

## 3. Max-Cut / QUBO optimizer

```python
from therml_lab.experiments.maxcut import MaxCutExperiment, MaxCutConfig

config = MaxCutConfig(
    nodes=200,
    edge_prob=0.15,
    weight_range=(0.5, 2.0),
    beta=3.0,
    restarts=128,
    warmup=50,
    steps=300,
    seed=42,
)

runner = ExperimentRunner(MaxCutExperiment(config))
context = ExperimentContext(output_dir="outputs/quickstart")
res = runner.run(context)
print(res.summary())
print(f"cut={res.metrics['best_cut']:.3f}, energy={res.metrics['best_energy']:.3f}")
```

Behind the scenes:

- Builds an Erdős–Rényi graph, maps weights to Ising couplings.
- Colors the graph, batches Gibbs restarts, and jit-compiles the loop.
- Applies greedy bit-flip polishing and reports the best solution.

---

## 4. Annealed Ising (β sweep)

```python
from therml_lab.experiments.annealed_ising import AnnealedIsingExperiment, AnnealedIsingConfig
from therml_lab.framework import ExperimentRunner, ExperimentContext
from therml_lab.config import AnnealSchedule, AnnealStage

schedule = AnnealSchedule(
    stages=(
        AnnealStage(beta=0.5, steps=50),
        AnnealStage(beta=1.0, steps=100),
        AnnealStage(beta=1.5, steps=150),
    )
)

config = AnnealedIsingConfig(
    grid_shape=(32, 32),
    coupling=0.5,
    chains=64,
    seed=0,
    stage_warmup=50,
    anneal=schedule,
)

runner = ExperimentRunner(AnnealedIsingExperiment(config))
context = ExperimentContext(output_dir="outputs/quickstart")
anneal_result = runner.run(context)
print(anneal_result.summary())
print(anneal_result.artifacts["stage_metrics"][-1])
```

The annealing workflow reuses a single block specification while rescaling couplings per stage, so you can stage β sweeps or curricula without rebuilding graph structure.

---

## 5. Potts sampler (multi-class)

```python
from therml_lab.experiments.potts import PottsExperiment, PottsConfig
from therml_lab.framework import ExperimentRunner, ExperimentContext
from therml_lab.config import SamplingConfig

schedule = SamplingConfig(warmup=50, samples=150, steps_per_sample=5)
config = PottsConfig(
    grid_shape=(32, 32),
    n_categories=4,
    beta=1.0,
    coupling=0.8,
    bias_strength=0.2,
    bias_span=128,
    schedule=schedule,
    chains=32,
    seed=0,
)

runner = ExperimentRunner(PottsExperiment(config))
context = ExperimentContext(output_dir="outputs/quickstart")
potts_result = runner.run(context)
print(potts_result.summary())
print(potts_result.artifacts["label_histogram"])
```

The Potts example uses `CategoricalProgramBundle` under the hood, so you can hot-swap coupling tensors or unary biases to prototype segmentation-style workloads.

---

## 6. Swap-in your own factors

```python
from dataclasses import dataclass
import jax.numpy as jnp
from therml_lab.programs import spin_program_from_graph
from therml_lab.graphs import grid_graph
from therml_lab.observers import make_moment_observer

@dataclass
class DataTerm:
    strength: float
    targets: jnp.ndarray

G, u_nodes, v_nodes, order = grid_graph((16, 16))
J = 0.4 * jnp.ones(len(u_nodes))
h = jnp.zeros(len(order))

# Add a data-driven bias and a low-temperature scaling
targets = jnp.ones(len(order))
data_bias = DataTerm(strength=0.8, targets=targets)
beta = 1.2
program = spin_program_from_graph(
    G,
    u_nodes,
    v_nodes,
    J_edges=beta * J,
    h_nodes=beta * (h + data_bias.strength * (2 * targets - 1)),
)
observer = make_moment_observer(order[:32])
```

Extend this pattern with additional `SpinEBMFactor` instances, Potts factors, or Gaussian conditionals to match your workload.

---

## 7. Debugging tips

- **Slow mixing?** Reduce coupling, add colors, or raise `steps_per_sample`.
- **Recompiles?** Keep block shapes static and avoid data-dependent Python branches.
- **Memory pressure?** Stream observers instead of keeping full samples in memory.

---

Now you have a ready-made sandbox for THRML experimentation plus a roadmap for customizing it to your tasks (denoisers, hybrid EBMs, constraint solvers, and beyond).
