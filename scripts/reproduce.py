"""Verify the local MeshRIR archive and regenerate all experiment results.

Usage (from the project root, inside the uv environment):
    python scripts/reproduce.py            # every study
    python scripts/reproduce.py --core     # the original four studies only
"""

import argparse
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from room_eq.data import ARCHIVE, verify_archive

CORE = ("smoke", "experiments", "ablation", "peak_ablation")
EXTENDED = ("solver_study", "spatial_cv", "filter_count", "sensitivity", "weighting", "wideband", "audio_demo")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--core", action="store_true", help="run only the original four studies")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    verify_archive(project / ARCHIVE)
    for module in CORE + (() if args.core else EXTENDED):
        began = perf_counter()
        subprocess.run([sys.executable, "-m", f"room_eq.{module}"], cwd=project, check=True)
        print(f"[{module}] finished in {perf_counter() - began:.0f} s", flush=True)
    subprocess.run([sys.executable, "-m", "room_eq.digest"], cwd=project, check=True)


if __name__ == "__main__":
    main()
