"""Generate Phase-3 Grad-CAM galleries.

Usage (repo root):
    python scripts/run_gradcam_gallery.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from skinai.explain import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            [
                "--gallery",
                "--model",
                "both",
                "--method",
                "gradcam",
                "--split",
                "val",
            ]
        )
    )
