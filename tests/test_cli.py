import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_CANDIDATES = [ROOT / "src", ROOT / "therml_lab" / "src", ROOT.parent / "src"]
for candidate in SRC_CANDIDATES:
    if candidate.exists():
        SRC = candidate
        break
else:
    SRC = SRC_CANDIDATES[0]


def run_module(module: str, args: list[str], tmp_path: Path, add_output: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    pythonpath = [str(SRC), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join([p for p in pythonpath if p])
    cmd = [sys.executable, "-m", module]
    if add_output:
        cmd += ["--output-dir", str(tmp_path / module.replace(".", "_"))]
    cmd.extend(args)
    return subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)


def test_run_all_dry(tmp_path):
    result = run_module("therml_lab.run_all", ["--dry-run", "--output-dir", str(tmp_path)], tmp_path, add_output=False)
    assert result.returncode == 0, result.stderr


SLOW_CLI_MODULES = [
    ("therml_lab.experiments.ising", ["--grid", "4", "4", "--samples", "2", "--chains", "2"]),
    ("therml_lab.experiments.potts", ["--grid", "4", "4", "--classes", "3", "--samples", "2", "--chains", "2"]),
    ("therml_lab.experiments.portfolio", ["--assets", "6", "--restarts", "4", "--chains", "4", "--samples", "1"]),
    ("therml_lab.experiments.fraud_detection", ["--transactions", "20", "--wallets", "5", "--chains", "4", "--restarts", "4", "--samples", "1"]),
    ("therml_lab.experiments.liquidity_routing", ["--pairs", "10", "--routes", "3", "--fee-levels", "3", "--chains", "4", "--restarts", "4", "--samples", "1"]),
    ("therml_lab.experiments.hedge_fund", ["--assets", "12", "--sectors", "3", "--chains", "4", "--restarts", "4", "--samples", "1"]),
]


@pytest.mark.parametrize("module,args", SLOW_CLI_MODULES)
def test_cli_smoke(module, args, tmp_path, request):
    if not request.config.getoption("--runslow"):
        pytest.skip("use --runslow to execute CLI smoke tests")
    result = run_module(module, args, tmp_path)
    assert result.returncode == 0, result.stderr
