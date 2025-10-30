from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

from ..framework import AbstractExperiment, ExperimentContext


@dataclass
class ExperimentOutput:
    metrics: Dict[str, Any]
    artifacts: Dict[str, Any]


class BaseExperiment(AbstractExperiment):
    """Thin wrapper to keep run() implementations tidy."""

    def run(self, context: ExperimentContext) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        output = self.execute(context)
        return output.metrics, output.artifacts

    def execute(self, context: ExperimentContext) -> ExperimentOutput:
        raise NotImplementedError
