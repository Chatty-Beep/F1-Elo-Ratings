"""Console entry-points for the f1-quant-signal package.

Each function loads the matching numbered script under `scripts/` (which
start with digits and so are not importable as normal Python modules),
then invokes its `main()` while passing through any CLI arguments via
sys.argv. This keeps the scripts the single source of truth for their
own argparse contracts while letting them be invoked as installed
console_scripts after `pip install .`.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _run_script(filename: str) -> None:
    path = _SCRIPTS_DIR / filename
    if not path.exists():
        raise SystemExit(f"Script not found: {path}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "main"):
        raise SystemExit(f"{filename} has no main() function")
    module.main()


def forecast_main() -> None:
    """`f1q-forecast race|quali|grid <season> <round>` — historical-event lookup."""
    _run_script("46_forecast.py")


def predict_next_main() -> None:
    """`f1q-predict-next [--season ... --round ... --event-name ...]` — upcoming-race grid + odds."""
    _run_script("55_predict_next_race.py")


def oos_2025_main() -> None:
    """`f1q-oos-2025` — recompute 2025 out-of-sample metrics from cached predictions."""
    _run_script("53_oos_2025_eval.py")


def kelly_main() -> None:
    """`f1q-kelly` — betting simulator with bootstrap CIs + edge-tier analysis."""
    _run_script("54_kelly_simulator.py")
