#!/usr/bin/env python
"""Run RAG advice faithfulness evaluation → reports/advice_eval/."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

from skinai.advice.eval import (  # noqa: E402
    RUBRIC_VERSION,
    evaluate_advice_faithfulness,
    write_advice_eval_report,
)
from skinai.advice.index import DEFAULT_INDEX_DIR  # noqa: E402
from skinai.config import load_config, resolve_path  # noqa: E402
from skinai.data import REPO_ROOT as ROOT  # noqa: E402


def _write_todo(out_dir: Path, reason: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "TODO",
        "reason": reason,
        "rubric_version": RUBRIC_VERSION,
        "mean_supported_fraction": None,
        "limitations": [
            "Faithfulness numbers were not produced because the eval could not run.",
            "Re-run: python scripts/run_advice_eval.py after setting GOOGLE_API_KEY or OPENAI_API_KEY.",
            "LLM-as-judge is not a clinical validator.",
        ],
    }
    (out_dir / "faithfulness.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "faithfulness.md").write_text(
        "# Advice faithfulness evaluation\n\n"
        f"**TODO:** {reason}\n\n"
        "Re-run after configuring an API key:\n\n"
        "```bash\npython scripts/run_advice_eval.py\n```\n",
        encoding="utf-8",
    )


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Evaluate RAG advice faithfulness")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "advice.yaml")
    parser.add_argument("--provider", type=str, default=None)
    parser.add_argument("--judge", type=str, default=None)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "reports" / "advice_eval",
    )
    args = parser.parse_args()

    cfg: dict = {}
    if args.config.is_file():
        cfg = load_config(args.config)

    provider = args.provider or cfg.get("provider", "gemini")
    judge_cfg = cfg.get("judge") or {}
    judge = args.judge or judge_cfg.get("provider") or provider
    index_dir = resolve_path(
        args.index_dir or cfg.get("index_dir"),
        DEFAULT_INDEX_DIR,
    )
    out_dir = Path(args.out_dir)
    rubric = judge_cfg.get("rubric_version", RUBRIC_VERSION)

    if not (index_dir / "chunks.json").is_file():
        _write_todo(out_dir, f"Advice index missing at {index_dir}. Run scripts/build_advice_index.py first.")
        print(f"TODO written → {out_dir}")
        return

    has_gemini = bool(os.getenv("GOOGLE_API_KEY"))
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    needs_key = provider != "static" or judge != "static"
    if needs_key and not (has_gemini or has_openai):
        _write_todo(
            out_dir,
            "No GOOGLE_API_KEY or OPENAI_API_KEY in environment; faithfulness LLM-as-judge not run.",
        )
        print(f"TODO written → {out_dir} (missing API key)")
        return

    # Prefer matching available key to provider
    if provider in {"gemini", "google"} and not has_gemini and has_openai:
        print("GOOGLE_API_KEY missing; falling back provider/judge to openai")
        provider = "openai"
        judge = "openai"
    if provider in {"openai", "gpt"} and not has_openai and has_gemini:
        print("OPENAI_API_KEY missing; falling back provider/judge to gemini")
        provider = "gemini"
        judge = "gemini"

    provider_kwargs = {}
    judge_kwargs = {}
    if provider in {"gemini", "google"} and cfg.get("gemini_model"):
        provider_kwargs["model"] = cfg["gemini_model"]
    if provider in {"openai", "gpt"} and cfg.get("openai_model"):
        provider_kwargs["model"] = cfg["openai_model"]
    if judge in {"gemini", "google"}:
        judge_kwargs["model"] = judge_cfg.get("model") or cfg.get("gemini_model") or "gemini-flash-lite-latest"
    if judge in {"openai", "gpt"}:
        judge_kwargs["model"] = judge_cfg.get("model") or cfg.get("openai_model") or "gpt-4o-mini"

    summary = evaluate_advice_faithfulness(
        provider_name=provider,
        judge_name=judge,
        index_dir=index_dir,
        top_k=int(cfg.get("top_k", 4)),
        rubric_version=rubric,
        provider_kwargs=provider_kwargs,
        judge_kwargs=judge_kwargs,
    )
    path = write_advice_eval_report(summary, out_dir=out_dir)
    print(f"Wrote {path}")
    print(f"Mean supported fraction: {summary['mean_supported_fraction']}")


if __name__ == "__main__":
    main()
