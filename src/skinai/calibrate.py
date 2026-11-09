"""Temperature scaling, ECE, and reliability diagrams."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from skinai.data import REPO_ROOT


def softmax_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-6)
    z = logits / t
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def expected_calibration_error(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """ECE using equal-width confidence bins on top-class confidence."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {
                    "bin": i,
                    "lo": float(lo),
                    "hi": float(hi),
                    "count": 0,
                    "avg_confidence": 0.0,
                    "accuracy": 0.0,
                }
            )
            continue
        avg_conf = float(conf[mask].mean())
        acc = float(correct[mask].mean())
        ece += (count / len(conf)) * abs(acc - avg_conf)
        bins.append(
            {
                "bin": i,
                "lo": float(lo),
                "hi": float(hi),
                "count": count,
                "avg_confidence": avg_conf,
                "accuracy": acc,
            }
        )
    return {"ece": float(ece), "n_bins": n_bins, "bins": bins}


def nll_from_logits(
    logits: np.ndarray, y_true: np.ndarray, temperature: float
) -> float:
    probs = softmax_logits(logits, temperature)
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.log(p).mean())


def fit_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature on validation logits by minimizing NLL."""

    def objective(t: float) -> float:
        return nll_from_logits(logits_val, y_val, float(t))

    result = minimize_scalar(objective, bounds=(0.05, 10.0), method="bounded")
    return float(result.x)


def plot_reliability_diagram(
    before: dict[str, Any],
    after: dict[str, Any],
    out_path: Path,
    title: str = "Reliability diagram",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, payload, label in [
        (axes[0], before, f"before (ECE={before['ece']:.4f})"),
        (axes[1], after, f"after T-scaling (ECE={after['ece']:.4f})"),
    ]:
        xs, ys, widths = [], [], []
        for b in payload["bins"]:
            if b["count"] == 0:
                continue
            xs.append(b["avg_confidence"])
            ys.append(b["accuracy"])
            widths.append(max(b["hi"] - b["lo"], 0.02))
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect")
        if xs:
            ax.bar(
                [b["lo"] for b in payload["bins"] if b["count"]],
                [b["accuracy"] for b in payload["bins"] if b["count"]],
                width=[b["hi"] - b["lo"] for b in payload["bins"] if b["count"]],
                align="edge",
                alpha=0.4,
                edgecolor="black",
                label="bin accuracy",
            )
            ax.scatter(xs, ys, c="C1", zorder=3, label="avg conf vs acc")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("confidence")
        ax.set_title(label)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_temperature(temperature: float, path: Path, meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"temperature": float(temperature), **(meta or {})}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_temperature(path: Path) -> float:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return float(data["temperature"])
