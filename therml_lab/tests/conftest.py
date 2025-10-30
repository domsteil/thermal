import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ALT_SRC = ROOT.parent / "src"
if ALT_SRC.exists() and str(ALT_SRC) not in sys.path:
    sys.path.insert(0, str(ALT_SRC))


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="Run slow integration tests (experiment CLI, long chains).",
    )
