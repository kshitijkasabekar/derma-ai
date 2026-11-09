"""Selective prediction / abstain policy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def selective_prediction_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Accuracy vs coverage as the confidence threshold varies."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    if thresholds is None:
        thresholds = np.unique(np.concatenate([[0.0], np.quantile(conf, np.linspace(0, 1, 51)), [1.0]]))

    rows = []
    n = len(y_true)
    for thr in thresholds:
        accept = conf >= float(thr)
        coverage = float(accept.mean())
        if accept.sum() == 0:
            acc = float("nan")
        else:
            acc = float((pred[accept] == y_true[accept]).mean())
        rows.append(
            {
                "threshold": float(thr),
                "coverage": coverage,
                "n_accepted": int(accept.sum()),
                "n_total": int(n),
                "accuracy_accepted": acc,
            }
        )
    return rows


def choose_abstain_threshold(
    curve: list[dict[str, Any]],
    *,
    min_coverage: float = 0.70,
    target_accuracy: float | None = 0.85,
) -> dict[str, Any]:
    """Pick a threshold from the validation selective-prediction curve.

    Strategy:
    1. Prefer the highest threshold whose coverage >= min_coverage and
       accuracy_accepted >= target_accuracy (if target provided).
    2. Else, among points with coverage >= min_coverage, maximize accuracy.
    3. Else, maximize accuracy overall.
    """
    valid = [r for r in curve if r["n_accepted"] > 0 and not np.isnan(r["accuracy_accepted"])]
    if not valid:
        return {"threshold": 0.0, "reason": "empty_curve", "coverage": 0.0, "accuracy_accepted": 0.0}

    if target_accuracy is not None:
        cand = [
            r
            for r in valid
            if r["coverage"] >= min_coverage and r["accuracy_accepted"] >= target_accuracy
        ]
        if cand:
            # highest threshold still meeting constraints (most abstention while meeting acc)
            best = max(cand, key=lambda r: (r["threshold"], r["accuracy_accepted"]))
            return {
                "threshold": best["threshold"],
                "coverage": best["coverage"],
                "accuracy_accepted": best["accuracy_accepted"],
                "reason": f"max_threshold with coverage>={min_coverage} and acc>={target_accuracy}",
            }

    cand = [r for r in valid if r["coverage"] >= min_coverage]
    pool = cand if cand else valid
    best = max(pool, key=lambda r: (r["accuracy_accepted"], -r["threshold"]))
    return {
        "threshold": best["threshold"],
        "coverage": best["coverage"],
        "accuracy_accepted": best["accuracy_accepted"],
        "reason": f"max_accuracy with coverage>={min_coverage}" if cand else "max_accuracy_unconstrained",
    }


def plot_selective_curve(curve: list[dict[str, Any]], chosen: dict[str, Any], out_path: Path) -> None:
    cov = [r["coverage"] for r in curve if r["n_accepted"] > 0]
    acc = [r["accuracy_accepted"] for r in curve if r["n_accepted"] > 0]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(cov, acc, marker="o", markersize=3, linewidth=1.5)
    if chosen:
        ax.scatter(
            [chosen.get("coverage", 0)],
            [chosen.get("accuracy_accepted", 0)],
            c="red",
            s=60,
            zorder=3,
            label=f"chosen thr={chosen.get('threshold', 0):.3f}",
        )
        ax.legend(fontsize=8)
    ax.set_xlabel("coverage (fraction answered)")
    ax.set_ylabel("accuracy on accepted")
    ax.set_title("Selective prediction curve (validation)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
