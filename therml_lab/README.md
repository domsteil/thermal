# THRML Lab

**THRML Lab** is a lightweight project template that packages the best practices from the THRML docs into a reusable experiment harness. It helps you stand up, benchmark, and extend THRML sampling programs (Ising/Potts/EBM/DTM) with a clean separation between graph builders, program factories, experiment logic, and observers.

---

## Highlights from the THRML docs

- **Hardware-aligned abstractions.** THRML mirrors Extropic probabilistic hardware: `Block` \(clock phase), `Factor` \(local couplings), conditional samplers \(spin/categorical/Gaussian), and `SamplingSchedule` \(mixing iterations). Favor sparse, locally wired graphs, and keep block colorings small to maximize parallelism.
- **Vectorized Gibbs pipelines.** Build programs with `FactorSamplingProgram`, jit the whole sampling loop, and batch chains with `jax.vmap` for throughput. Keep block shapes/dtypes static to avoid recompilation.
- **Design dials that matter.** Temperature \(β) vs. mixing, k-coloring vs. parallelism, steps-per-sample vs. energy, and locality vs. communication cost. Monitor lag-k autocorrelation and apply Adaptive Correlation Penalty when training.
- **Workflows on offer.** Minimal Ising “hello world”, combinatorial optimization via Max-Cut/QUBO (multi-start + greedy polish), Gaussian-Bernoulli hybrids, and multi-step diffusion-style denoisers (DTMs) built from per-step THRML programs with forward couplings.
- **Instrumentation.** Use observers like `MomentAccumulatorObserver` for first/second moments, clamp nodes for conditioning, and combine learned factors with data-attraction terms to integrate observations.

---

## Project layout

```
therml_lab/
├── pyproject.toml          # Project metadata and dependencies
├── README.md               # This guide + doc highlights
├── docs/
│   └── QUICKSTART.md       # Notebook-friendly walk-through (render-ready)
├── src/
│   └── therml_lab/
│       ├── __init__.py
│       ├── config.py       # Dataclasses describing schedules/experiments
│       ├── framework.py    # Core ExperimentRunner orchestration
│       ├── graphs.py       # Helpers for grids, random graphs, colorings
│       ├── observers.py    # Thin wrappers around THRML observers/metrics
│       └── experiments/
│           ├── base.py     # AbstractExperiment interface
│           ├── ising.py    # Grid Ising sampler demo
│           ├── annealed_ising.py  # Multi-stage annealing workflow
│           ├── potts.py    # Categorical Potts sampler (multi-class labels)
│           ├── maxcut.py   # Max-Cut / QUBO optimizer pipeline
│           ├── portfolio.py # Portfolio optimisation (crypto/fintech)
│           ├── fraud_detection.py # Transaction anomaly scoring (p-bit)
│           ├── liquidity_routing.py # Cross-chain routing / venue selection
│           └── hedge_fund.py # Long/short factor allocator for hedge funds
└── tests/
    ├── test_graphs.py      # Deterministic graph + coloring checks
    └── test_programs.py    # Smoke tests for program factories (skip if THRML missing)
```

---

## Quickstart

1. **Create an environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -e ".[dev]"
   ```
2. **Run the Ising demo**
   ```bash
   python -m therml_lab.experiments.ising --grid 32 --beta 1.0 --samples 200
   ```
   This prints magnetization statistics, saves the last chain snapshot, and emits an ACF plot (`./outputs/ising_*`).
3. **Solve a Max-Cut instance**
   ```bash
   python -m therml_lab.experiments.maxcut --nodes 200 --edge-prob 0.15 --beta 3.0
   ```
   Parallel block-Gibbs restarts feed a greedy bit-flip polish; the best cut weight and energy are logged to `outputs/maxcut_*`.
4. **Try multi-stage annealing**
   ```bash
   python -m therml_lab.experiments.annealed_ising --grid 32 32 --betas 0.5 1.0 1.5 --steps 50 100 150
   ```
   This walks a temperature schedule using shared Gibbs states, reporting per-stage energy and magnetization trends.
5. **Run a Potts (categorical) sampler**
   ```bash
   python -m therml_lab.experiments.potts --grid 32 32 --classes 4 --beta 1.0 --coupling 0.8
   ```
   Produces multi-class label samples with configurable unary biases; final label maps and histograms are saved under `outputs/potts_*`.
6. **Optimise a crypto/fintech portfolio**
   ```bash
   python -m therml_lab.experiments.portfolio --assets 40 --risk-aversion 0.7
   ```
   Samples binary inclusion vectors balancing expected returns vs. covariance risk; best allocations are saved to `outputs/portfolio_*`.
7. **Flag suspicious transactions**
   ```bash
   python -m therml_lab.experiments.fraud_detection --transactions 150 --wallets 40
   ```
   Generates synthetic cross-wallet features, samples suspicious sets, and stores top-ranked anomalies.
8. **Optimise liquidity routing**
   ```bash
   python -m therml_lab.experiments.liquidity_routing --pairs 32 --routes 4
   ```
   Samples venue routes/fee tiers jointly, balancing fees and liquidity penalties; saves the best routing plan.
9. **Construct a hedge-fund long/short book**
   ```bash
   python -m therml_lab.experiments.hedge_fund --assets 60 --sectors 8 --factors 5
   ```
   Samples long/short assignments guided by factor alpha, sector exposure limits, and leverage penalties; saves optimal positions and top signals.
10. **Execute the full demo suite**
   ```bash
   python -m therml_lab.run_all --dry-run
   ```
   Remove `--dry-run` to launch every experiment with small-footprint settings and collect summaries in `outputs/run_all/`.

For a deeper dive into the APIs, read [`docs/USAGE.md`](docs/USAGE.md).

---

## Framework concepts

- **`SamplingConfig` / `ScheduleFactory`:** Turn simple numeric configs into THRML `SamplingSchedule`s, keeping β sweeps and anneals declarative.
- **`ExperimentContext`:** Caches PRNG keys, device info, and output paths so experiments stay side-effect free and traceable.
- **Program builders (`programs.py`):** Shared logic for spin EBMs, Potts models, and hybrid factors. `SpinProgramBundle` and `CategoricalProgramBundle` expose helpers to swap couplings (`with_parameters`) and reshuffle block states ↔ full-state views.
- **Graph utilities (`graphs.py`):** Generate hardware-friendly lattices, random Erdos–Rényi graphs, or load existing edge lists, all with deterministic k-colorings.
- **Observers (`observers.py`):** Compose `MomentAccumulatorObserver`, autocorrelation estimates, and lightweight metrics (energy, magnetization, cut value).
- **Experiment runners:** Subclass `AbstractExperiment`, implement `build_program()` and `postprocess()`, then hand the class to `ExperimentRunner` for consistent CLI entry points.

---

## Extending the lab

- Add a new experiment: drop a module in `src/therml_lab/experiments` with CLI args, register it inside `therml_lab/__init__.py`, and reuse the common factories.
- Bring your data: implement a factor builder that ingests tensors or features, then compose it with existing spin or categorical programs.
- Run multi-stage samplers: combine `AnnealSchedule` with `SpinProgramBundle.with_parameters()` to stage β sweeps, diffusion-style pipelines, or curriculum schedules.

---

## Testing & linting

```bash
# fast unit/regression suite
pytest

# include CLI smoke tests (invokes python -m therml_lab.experiments.*)
pytest --runslow

# lint for style
ruff check src
```

Tests skip gracefully when THRML or JAX are unavailable, so the framework stays installable in lightweight environments while still verifying pure-Python utilities. CLI smoke tests are opt-in via `--runslow` to keep default runs quick.

---

Need an end-to-end notebook or a training scaffold? Start with `docs/QUICKSTART.md` for a classroom-friendly walk-through, or wire the experiment classes into your preferred trainer.
