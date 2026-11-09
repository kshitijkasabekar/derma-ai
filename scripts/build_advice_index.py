#!/usr/bin/env python
"""Build the local FAISS + TF-IDF advice index from knowledge_base/documents."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from skinai.advice.index import DEFAULT_INDEX_DIR, build_index  # noqa: E402
from skinai.advice.kb import KB_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SkinAI advice retrieval index")
    parser.add_argument("--kb-dir", type=Path, default=KB_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_INDEX_DIR)
    args = parser.parse_args()

    index = build_index(kb_dir=args.kb_dir, out_dir=args.out_dir)
    print(f"Indexed {len(index.chunks)} chunks → {args.out_dir}")
    print(f"Backend: {'faiss+tfidf' if index.faiss_index is not None else 'tfidf'}")


if __name__ == "__main__":
    main()
