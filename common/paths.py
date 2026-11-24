"""Shared paths for the PRDC 2026 release.

REPO_ROOT    : root of this repository (parent of common/).
DATA_ROOT    : dataset root; set PRDC_DATA to override (default: REPO_ROOT/data).
               Expected layout: normal/, A1/, A2/, A3-ST-MB/, A3-MV-SC/.
RESULTS_ROOT : output root; set PRDC_RESULTS to override (default: REPO_ROOT/results).

Folder names contain "-", so scripts are not imported as packages. Use
add_path("A1/rules") to put a repository folder on sys.path and import its
modules by file name.
"""
import os
import sys
import time
from pathlib import Path

# Log timestamps carry no timezone and the original experiments ran in a UTC container; pin UTC so naive times parse the same everywhere.
os.environ["TZ"] = "UTC"
time.tzset()

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("PRDC_DATA", REPO_ROOT / "data"))
RESULTS_ROOT = Path(os.environ.get("PRDC_RESULTS", REPO_ROOT / "results"))


def add_path(rel):
    """Insert REPO_ROOT/rel at the front of sys.path (once)."""
    p = str(REPO_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)
    return p


def results_dir(*parts):
    """Return RESULTS_ROOT/parts as a string, creating the folder if needed."""
    p = RESULTS_ROOT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return str(p)
