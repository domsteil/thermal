"""Convenience exports for the THRML Lab experiment harness."""

from .config import SamplingConfig, AnnealStage, ExperimentPaths
from .framework import ExperimentContext, ExperimentRunner
from .graphs import grid_graph, erdos_renyi_graph, greedy_coloring_blocks
from .programs import (
    CategoricalProgramBundle,
    SpinProgramBundle,
    build_categorical_sampling_inputs,
    build_spin_sampling_inputs,
    categorical_program_from_graph,
    spin_program_from_graph,
    spin_schedule_from_config,
)

__all__ = [
    "AnnealStage",
    "ExperimentContext",
    "ExperimentPaths",
    "ExperimentRunner",
    "SamplingConfig",
    "build_categorical_sampling_inputs",
    "build_spin_sampling_inputs",
    "erdos_renyi_graph",
    "grid_graph",
    "greedy_coloring_blocks",
    "CategoricalProgramBundle",
    "SpinProgramBundle",
    "categorical_program_from_graph",
    "spin_program_from_graph",
    "spin_schedule_from_config",
]
