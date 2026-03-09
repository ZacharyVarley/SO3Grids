#!/usr/bin/env python3
"""Generate the README benchmark figure. Run from repo root: python scripts/generate_figure.py"""

import os
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))
os.chdir(repo_root)
from benchmarks.run_benchmark import main

if __name__ == "__main__":
    main()
