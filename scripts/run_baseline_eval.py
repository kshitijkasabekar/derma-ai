"""One-command Phase 1 baseline evaluation.

Usage (from repo root):
    python scripts/run_baseline_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from skinai.evaluate import main


if __name__ == "__main__":
    raise SystemExit(main(["--optimizer-scan"]))
