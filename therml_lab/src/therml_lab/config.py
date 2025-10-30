from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class SamplingConfig:
    """Lightweight description of a THRML sampling schedule."""

    warmup: int = 50
    samples: int = 200
    steps_per_sample: int = 5

    def to_thrml_schedule(self):
        """Instantiate a THRML SamplingSchedule."""
        from thrml.block_sampling import SamplingSchedule

        return SamplingSchedule(
            n_warmup=self.warmup,
            n_samples=self.samples,
            steps_per_sample=self.steps_per_sample,
        )


@dataclass(frozen=True)
class AnnealStage:
    """Single beta stage in an annealing or tempering sweep."""

    beta: float
    steps: int


@dataclass(frozen=True)
class AnnealSchedule:
    """Sequence of annealing stages."""

    stages: Sequence[AnnealStage] = field(default_factory=list)

    def betas(self) -> List[float]:
        return [stage.beta for stage in self.stages]

    def as_list(self) -> List[AnnealStage]:
        return list(self.stages)

    def append(self, stage: AnnealStage) -> "AnnealSchedule":
        return replace(self, stages=list(self.stages) + [stage])


@dataclass
class ExperimentPaths:
    """Standardized locations for experiment artifacts."""

    output_dir: Path
    plots_dir: Path
    checkpoints_dir: Path

    @classmethod
    def create(cls, base_dir: Path, experiment_name: str) -> "ExperimentPaths":
        stem = experiment_name.replace(" ", "_")
        output_dir = base_dir / stem
        plots = output_dir / "plots"
        ckpts = output_dir / "checkpoints"
        for path in (output_dir, plots, ckpts):
            path.mkdir(parents=True, exist_ok=True)
        return cls(output_dir=output_dir, plots_dir=plots, checkpoints_dir=ckpts)


def expand_user_path(path: Optional[str]) -> Optional[Path]:
    if path is None:
        return None
    return Path(path).expanduser().resolve()
