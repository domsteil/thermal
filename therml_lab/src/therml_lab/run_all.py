from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

from .config import AnnealSchedule, AnnealStage, SamplingConfig
from .experiments import (
    AnnealedIsingConfig,
    AnnealedIsingExperiment,
    GridIsingConfig,
    GridIsingExperiment,
    MaxCutConfig,
    MaxCutExperiment,
    FraudDetectionConfig,
    FraudDetectionExperiment,
    HedgeFundConfig,
    HedgeFundExperiment,
    RoutingConfig,
    LiquidityRoutingExperiment,
    PortfolioConfig,
    PortfolioExperiment,
    PottsConfig,
    PottsExperiment,
)
from .framework import ExperimentContext, ExperimentRunner


@dataclass
class SuiteEntry:
    name: str
    experiment: object


def _default_suite(seed: int) -> List[SuiteEntry]:
    """Return a small-footprint suite of experiments suitable for smoke runs."""
    ising_schedule = SamplingConfig(warmup=20, samples=40, steps_per_sample=3)
    potts_schedule = SamplingConfig(warmup=15, samples=30, steps_per_sample=3)
    maxcut_warmup = 30
    maxcut_steps = 60

    anneal_schedule = AnnealSchedule(
        stages=(
            AnnealStage(beta=0.5, steps=20),
            AnnealStage(beta=1.0, steps=40),
        )
    )

    suite: List[SuiteEntry] = [
        SuiteEntry(
            "grid_ising",
            GridIsingExperiment(
                GridIsingConfig(
                    grid_shape=(24, 24),
                    beta=1.0,
                    coupling=0.6,
                    schedule=ising_schedule,
                    chains=48,
                    seed=seed,
                    periodic=False,
                )
            ),
        ),
        SuiteEntry(
            "annealed_ising",
            AnnealedIsingExperiment(
                AnnealedIsingConfig(
                    grid_shape=(20, 20),
                    coupling=0.55,
                    chains=32,
                    seed=seed + 1,
                    stage_warmup=10,
                    anneal=anneal_schedule,
                    periodic=False,
                )
            ),
        ),
        SuiteEntry(
            "potts",
            PottsExperiment(
                PottsConfig(
                    grid_shape=(20, 20),
                    n_categories=5,
                    beta=1.1,
                    coupling=0.75,
                    bias_strength=0.2,
                    bias_span=50,
                    schedule=potts_schedule,
                    chains=32,
                    seed=seed + 2,
                    periodic=False,
                )
            ),
        ),
        SuiteEntry(
            "portfolio",
            PortfolioExperiment(
                PortfolioConfig(
                    num_assets=36,
                    risk_aversion=0.6,
                    return_scale=0.12,
                    restarts=96,
                    chains=48,
                    warmup=35,
                    steps_per_sample=70,
                    samples=2,
                    seed=seed + 3,
                )
            ),
        ),
        SuiteEntry(
            "fraud_detection",
            FraudDetectionExperiment(
                FraudDetectionConfig(
                    num_transactions=90,
                    wallets=24,
                    risk_temperature=1.1,
                    coupling_strength=0.3,
                    high_risk_ratio=0.15,
                    chains=32,
                    restarts=64,
                    schedule=SamplingConfig(warmup=25, samples=30, steps_per_sample=4),
                    top_k=8,
                    seed=seed + 4,
                )
            ),
        ),
        SuiteEntry(
            "hedge_fund",
            HedgeFundExperiment(
                HedgeFundConfig(
                    num_assets=48,
                    sectors=6,
                    factors=4,
                    chains=48,
                    restarts=96,
                    schedule=SamplingConfig(warmup=30, samples=35, steps_per_sample=4),
                    alpha_scale=0.1,
                    risk_aversion=0.5,
                    sector_penalty=0.16,
                    leverage_bias=0.04,
                    seed=seed + 5,
                )
            ),
        ),
        SuiteEntry(
            "liquidity_routing",
            LiquidityRoutingExperiment(
                RoutingConfig(
                    num_pairs=30,
                    routes_per_pair=3,
                    fee_levels=3,
                    chains=32,
                    restarts=64,
                    schedule=SamplingConfig(warmup=20, samples=25, steps_per_sample=3),
                    coupling_strength=0.7,
                    fee_penalty=0.4,
                    seed=seed + 6,
                )
            ),
        ),
        SuiteEntry(
            "maxcut",
            MaxCutExperiment(
                MaxCutConfig(
                    nodes=120,
                    edge_prob=0.12,
                    weight_range=(0.5, 1.5),
                    beta=3.0,
                    warmup=maxcut_warmup,
                    steps=maxcut_steps,
                    restarts=96,
                    balanced_penalty=0.0,
                    seed=seed + 7,
                )
            ),
        ),
    ]
    return suite


def _filter_suite(suite: Sequence[SuiteEntry], include: Iterable[str] | None, exclude: Iterable[str] | None):
    include_set = {name for name in (include or [])}
    exclude_set = {name for name in (exclude or [])}
    filtered = []
    for entry in suite:
        if include_set and entry.name not in include_set:
            continue
        if entry.name in exclude_set:
            continue
        filtered.append(entry)
    return filtered


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a suite of THRML Lab experiments.")
    parser.add_argument("--output-dir", type=str, default="outputs/run_all", help="Base directory for outputs.")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed for the suite.")
    parser.add_argument(
        "--include",
        type=str,
        nargs="+",
        default=None,
        help="Subset of experiment names to include (default: all).",
    )
    parser.add_argument(
        "--exclude",
        type=str,
        nargs="+",
        default=None,
        help="Experiment names to exclude.",
    )
    parser.add_argument("--dry-run", action="store_true", help="List the suite without executing.")
    parser.add_argument("--list", action="store_true", help="Alias for --dry-run.")
    return parser


def run_suite(
    suite: Sequence[SuiteEntry],
    output_dir: str,
    base_seed: int,
    dry_run: bool = False,
) -> List[Tuple[str, str]]:
    summaries: List[Tuple[str, str]] = []
    for offset, entry in enumerate(suite):
        config_seed = base_seed + offset
        if dry_run:
            print(f"[DRY RUN] {entry.name} (seed={config_seed})")
            continue
        context = ExperimentContext(output_dir=output_dir, seed=config_seed)
        runner = ExperimentRunner(entry.experiment)
        result = runner.run(context)
        summary = result.summary()
        print(f"[{entry.name}] {summary}")
        summaries.append((entry.name, summary))
    return summaries


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_argparser()
    args = parser.parse_args(argv)

    suite = _default_suite(args.seed)
    suite = _filter_suite(suite, args.include, args.exclude)

    if not suite:
        print("No experiments selected.")
        return

    dry = args.dry_run or args.list
    run_suite(suite, args.output_dir, args.seed, dry_run=dry)


if __name__ == "__main__":  # pragma: no cover
    main()
