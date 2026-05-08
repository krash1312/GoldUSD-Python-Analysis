"""Run the full GoldUSD pipeline from the repository root.

Usage:
    python scripts/run_pipeline.py
"""
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "goldusd_full_project.py"

if __name__ == "__main__":
    runpy.run_path(str(SCRIPT), run_name="__main__")
