# THRML Lab

THRML Lab is a lightweight experiment harness that packages best practices from the THRML documentation into a reusable scaffolding. It helps you prototype, benchmark, and extend THRML sampling programs (Ising, Potts, Max-Cut/QUBO, diffusion-style workflows) with a clean separation between graph builders, program factories, experiment orchestration, and observers.

## Features
- **Hardware-aligned abstractions:** Graph utilities and block builders mirror Extropic probabilistic hardware layouts, keeping samplers sparse and locally wired.
- **Reusable program bundles:** Spin and categorical bundles wrap THRML programs, providing helpers for schedules, initial states, block ↔ full-state conversions, and parameter hot-swapping.
- **Experiment harness:** CLI-friendly experiment modules cover common workloads (Ising, annealing, combinatorial optimization, synthetic finance) and follow a consistent runner interface.
- **Extensive docs:** Quickstart notebooks, usage notes, and domain primers connect the code to the wider THRML ecosystem.
- **Test scaffolding:** Lightweight pytest suites exercise graph generation, bundle utilities, and experiment smoke tests (skipping gracefully when THRML/JAX are unavailable).

## Project Layout

```
therml_lab/           Python package with reusable utilities and experiments
├── README.md         Package-specific overview
├── docs/             Quickstart and usage guides
├── src/therml_lab/   Framework, program bundles, and experiment implementations
└── tests/            Unit and smoke tests (opt-in slow runs)
docs/                 Top-level documentation and notes
```

## Getting Started

1. **Prerequisites**
   - Python 3.10 or later
   - [JAX](https://github.com/google/jax) and [THRML](https://github.com/extropic-energy/thrml) installed for your accelerator

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -e "./therml_lab[dev]"
   ```
   The editable install exposes the `therml_lab` package and registers console entry points for the experiments.

3. **Verify JAX detects your device**
   ```python
   import jax
   print(jax.devices())
   ```

## Running Experiments

Each experiment can be invoked through `python -m therml_lab.experiments.<name>` (or via the helper scripts in `docs/QUICKSTART.md`). Examples:

```bash
# Grid Ising sampler
python -m therml_lab.experiments.ising --grid 32 32 --beta 1.0 --samples 200

# Max-Cut / QUBO optimizer
python -m therml_lab.experiments.maxcut --nodes 200 --edge-prob 0.15 --beta 3.0

# Multi-stage annealing sweep
python -m therml_lab.experiments.annealed_ising --betas 0.5 1.0 1.5 --steps 50 100 150

# Execute the curated smoke suite (dry run)
python -m therml_lab.run_all --dry-run
```

Outputs (sample snapshots, metrics, plots) land under the `outputs/` directory configured by each experiment’s CLI flag.

## Testing & Linting

```bash
# Core unit tests
pytest

# Include CLI smoke tests (may take longer)
pytest --runslow

# Style checks
ruff check src
```

The test suite skips experiment runs when THRML or JAX are missing so the package remains importable in lightweight environments.

## Documentation

- `therml_lab/README.md` – package-level walk-through
- `therml_lab/docs/QUICKSTART.md` – notebook-friendly setup and demo guide
- `therml_lab/docs/USAGE.md` – deeper API and workflow explanations
- `therml_overview.md`, `therml_training.md`, `therml_combinatorial_optimizer.md` – broader context and domain notes

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines, coding standards, and release steps.

## License

This project is licensed under the [MIT License](LICENSE).
