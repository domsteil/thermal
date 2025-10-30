from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from .config import ExperimentPaths, expand_user_path


def _ensure_jax():
    try:
        import jax  # noqa: F401
    except ImportError as exc:  # pragma: no cover - guard rail
        raise RuntimeError(
            "JAX is required to run THRML experiments. Install `jax` and `jaxlib` first."
        ) from exc


@dataclass
class ExperimentContext:
    """Shared runtime context (RNG, output dirs, device info)."""

    output_dir: str = "outputs"
    seed: int = 0
    note: Optional[str] = None
    paths: ExperimentPaths = field(init=False)

    def __post_init__(self):
        _ensure_jax()
        import jax

        root = expand_user_path(self.output_dir) or Path.cwd() / "outputs"
        self.paths = ExperimentPaths.create(root, "experiment")
        self._key = jax.random.key(self.seed)
        self.device_kind = jax.devices()[0].platform if jax.devices() else "unknown"

    def reseed(self, seed: int):
        import jax

        self._key = jax.random.key(seed)

    def next_key(self):
        import jax

        self._key, sub = jax.random.split(self._key)
        return sub


@dataclass
class ExperimentResult:
    metrics: Dict[str, Any]
    artifacts: Dict[str, Any]
    duration_sec: float

    def summary(self) -> str:
        items = [f"{k}={v}" for k, v in sorted(self.metrics.items())]
        return f"[{self.duration_sec:.2f}s] " + ", ".join(items)


class ExperimentRunner:
    """Run experiments with consistent logging and artifact handling."""

    def __init__(self, experiment: "AbstractExperiment"):
        self.experiment = experiment

    def run(self, context: ExperimentContext) -> ExperimentResult:
        context.paths = ExperimentPaths.create(
            expand_user_path(context.output_dir) or Path.cwd() / "outputs",
            self.experiment.name,
        )
        self.experiment.on_before_run(context)
        start = time.perf_counter()
        metrics, artifacts = self.experiment.run(context)
        duration = time.perf_counter() - start
        self.experiment.on_after_run(context, metrics, artifacts)
        return ExperimentResult(metrics=metrics, artifacts=artifacts, duration_sec=duration)


class AbstractExperiment:
    """Base class that experiment implementations inherit."""

    name: str = "experiment"

    def on_before_run(self, context: ExperimentContext) -> None:
        del context  # Optional hook

    def on_after_run(
        self, context: ExperimentContext, metrics: Dict[str, Any], artifacts: Dict[str, Any]
    ) -> None:
        del context, metrics, artifacts  # Optional hook

    def run(self, context: ExperimentContext) -> tuple[Dict[str, Any], Dict[str, Any]]:
        raise NotImplementedError
