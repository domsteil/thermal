# Contributing to THRML Lab

Thanks for your interest in improving THRML Lab! This guide walks through the recommended development workflow, coding standards, and release checklist so that the project stays healthy as it grows.

## Getting Started

1. **Set up Python**
   - Use Python 3.10 or later.
   - Create a virtual environment and install the project in editable mode:
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     pip install --upgrade pip
     pip install -e "./therml_lab[dev]"
     ```
   - Ensure [JAX](https://github.com/google/jax) and [THRML](https://github.com/extropic-energy/thrml) are installed for your accelerator; most experiments and tests depend on them.

2. **Install optional tooling**
   - `ruff` for linting (installed via the `dev` extra).
   - `pytest-xdist` for parallel testing (optional but helpful).

## Development Workflow

1. **Create a feature branch**
   ```bash
   git checkout -b feature/<short-description>
   ```

2. **Make your changes**
   - Keep code modular and well-documented. Add high-level comments only where they clarify non-obvious intent.
   - Prefer deterministic graph/node generation so experiments remain reproducible.
   - Update or extend tests alongside code changes.

3. **Run quality checks**
   ```bash
   # Lint
   ruff check src

   # Core tests
   pytest

   # Optional longer-running CLI smoke tests
   pytest --runslow
   ```
   Tests that depend on THRML will automatically skip if the package is not available, but try to run them locally before submitting.

4. **Update documentation**
   - Reflect new features in `therml_lab/docs/QUICKSTART.md` and `therml_lab/docs/USAGE.md` when relevant.
   - Keep the top-level `README.md` and package `README.md` accurate.

5. **Commit with clear messages**
   ```bash
   git commit -am "short: concise summary of the change"
   ```

6. **Open a pull request**
   - Reference related issues.
   - Describe what was changed, how it was tested, and any follow-up work.
   - Ensure CI (when available) passes.

## Coding Standards

- Follow the existing code style (PEP 8 with Ruff defaults).
- Use type hints where they improve readability.
- Keep dependency additions minimal and document any new requirements.
- Match existing logging/metrics conventions in experiment runners.

## Release Checklist

1. Bump the version in `therml_lab/pyproject.toml`.
2. Update the changelog (or summarize changes in the release notes).
3. Verify `pytest --runslow` completes without failures.
4. Tag the release and push both the tag and branch.
5. Publish to PyPI (e.g., via `build` + `twine`) if applicable.

## Reporting Issues

If you find a bug or have a feature request:

1. Search existing issues to avoid duplicates.
2. Open a new issue with:
   - A clear description of the problem or request.
   - Steps to reproduce (for bugs).
   - Environment details (OS, Python version, THRML/JAX versions).

## Code of Conduct

Please foster a welcoming and respectful community. Treat collaborators with kindness, be constructive in reviews, and assume positive intent.

We appreciate every contribution—thanks for helping make THRML Lab better!
