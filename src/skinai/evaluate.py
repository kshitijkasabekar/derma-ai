"""Evaluate a Keras classifier on a SkinAI split manifest.

Examples:
    python -m skinai.evaluate --weights vgg16_adam.h5 --split test
    python -m skinai.evaluate --optimizer-scan
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from tensorflow.keras.models import load_model

from skinai.constants import CLASS_NAMES, MALIGNANT_CLASS, SHORT_CLASS_NAMES
from skinai.data import REPO_ROOT, load_split, load_xy

DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "baseline"

OPTIMIZER_WEIGHT_CANDIDATES: dict[str, list[str]] = {
    "adam": ["vgg16_adam.h5", "weights/vgg16_adam.h5", "models/vgg16_adam.h5"],
    "sgd": ["vgg16_sgd.h5", "weights/vgg16_sgd.h5", "models/vgg16_sgd.h5"],
    "adagrad": [
        "vgg16_adagrad.h5",
        "weights/vgg16_adagrad.h5",
        "models/vgg16_adagrad.h5",
    ],
    "adadelta": [
        "vgg16_adadelta.h5",
        "weights/vgg16_adadelta.h5",
        "models/vgg16_adadelta.h5",
    ],
    "nadam": ["vgg16_nadam.h5", "weights/vgg16_nadam.h5", "models/vgg16_nadam.h5"],
}


def find_weight(candidates: list[str], repo_root: Path = REPO_ROOT) -> Path | None:
    for rel in candidates:
        path = repo_root / rel
        if path.is_file():
            return path
    return None


def discover_optimizer_weights(repo_root: Path = REPO_ROOT) -> dict[str, Path | None]:
    return {
        name: find_weight(cands, repo_root)
        for name, cands in OPTIMIZER_WEIGHT_CANDIDATES.items()
    }


def predict_proba(
    model: tf.keras.Model, x: np.ndarray, batch_size: int = 32
) -> np.ndarray:
    preds = model.predict(x, batch_size=batch_size, verbose=1)
    return np.asarray(preds)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None = None
) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        average=None,
        zero_division=0,
    )
    per_class = []
    for i, name in enumerate(CLASS_NAMES):
        per_class.append(
            {
                "class": name,
                "short_name": SHORT_CLASS_NAMES[name],
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
        )

    malignant_idx = CLASS_NAMES.index(MALIGNANT_CLASS)
    overall = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "malignant_class": MALIGNANT_CLASS,
        "malignant_recall": float(recall[malignant_idx]),
        "malignant_precision": float(precision[malignant_idx]),
        "malignant_f1": float(f1[malignant_idx]),
        "n_samples": int(len(y_true)),
    }
    if y_proba is not None:
        overall["mean_top1_confidence"] = float(
            np.max(y_proba, axis=1).mean()
        )

    cm_raw = confusion_matrix(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES)))
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = cm_raw.astype("float") / cm_raw.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    return {
        "overall": overall,
        "per_class": per_class,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
        "classification_report": report_text,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    out_path: Path,
    *,
    normalized: bool,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    tick_labels = [SHORT_CLASS_NAMES[c] for c in CLASS_NAMES]
    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    fmt = ".2f" if normalized else "d"
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            ax.text(
                j,
                i,
                format(value, fmt),
                ha="center",
                va="center",
                color="white" if value > thresh else "black",
                fontsize=9,
            )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def original_split_overlap(df: pd.DataFrame) -> dict[str, int]:
    """Count how many evaluation paths come from original train vs test folders."""
    counts = {"original_train": 0, "original_test": 0, "other": 0}
    for path in df["path"].astype(str):
        norm = path.replace("\\", "/")
        if "/train/" in norm:
            counts["original_train"] += 1
        elif "/test/" in norm:
            counts["original_test"] += 1
        else:
            counts["other"] += 1
    return counts


def evaluate_model(
    weights_path: Path,
    split: str = "test",
    *,
    report_dir: Path | None = None,
    batch_size: int = 32,
    tag: str | None = None,
) -> dict[str, Any]:
    report_dir = Path(report_dir) if report_dir else DEFAULT_REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    tag = tag or weights_path.stem

    df = load_split(split)
    overlap = original_split_overlap(df)
    print(f"Loading split={split} n={len(df)}")
    print(f"Original-folder overlap: {overlap}")
    x, y_true, _paths = load_xy(df)

    print(f"Loading model: {weights_path}")
    model = load_model(str(weights_path))
    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            f"Model has {model.output_shape[-1]} outputs; expected {len(CLASS_NAMES)}"
        )

    y_proba = predict_proba(model, x, batch_size=batch_size)
    y_pred = np.argmax(y_proba, axis=1)
    metrics = compute_metrics(y_true, y_pred, y_proba)

    # Supplementary: metrics on images that lived in original test/ only
    # (never used for weight updates of this legacy checkpoint).
    path_series = df["path"].astype(str).str.replace("\\", "/", regex=False)
    unseen_mask = path_series.str.contains("/test/").to_numpy()
    if unseen_mask.any():
        unseen_metrics = compute_metrics(
            y_true[unseen_mask],
            y_pred[unseen_mask],
            y_proba[unseen_mask],
        )
        metrics["unseen_original_test_subset"] = {
            "n_samples": int(unseen_mask.sum()),
            "overall": unseen_metrics["overall"],
            "per_class": unseen_metrics["per_class"],
        }
    else:
        metrics["unseen_original_test_subset"] = None

    metrics["meta"] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "weights_path": str(weights_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "split": split,
        "tag": tag,
        "class_names": CLASS_NAMES,
        "original_folder_overlap": overlap,
        "note": (
            "This checkpoint was trained on the original unbiased_dataset/train "
            "folder. The Phase-0 held-out test set reassigns images across splits, "
            "so some evaluation images may have been seen during original training. "
            "Prefer `unseen_original_test_subset` for a less optimistic read of "
            "this legacy checkpoint; full-split metrics remain the Phase-1 "
            "official numbers for the new split manifests."
        ),
    }

    # Write artifacts
    overall_path = report_dir / f"{tag}_overall.json"
    per_class_csv = report_dir / f"{tag}_per_class.csv"
    per_class_json = report_dir / f"{tag}_per_class.json"
    metrics_json = report_dir / f"{tag}_metrics.json"
    malignant_path = report_dir / f"{tag}_malignant_recall.json"
    cm_raw_png = report_dir / f"{tag}_confusion_matrix_raw.png"
    cm_norm_png = report_dir / f"{tag}_confusion_matrix_normalized.png"
    report_txt = report_dir / f"{tag}_classification_report.txt"

    per_class_df = pd.DataFrame(metrics["per_class"])
    per_class_df.to_csv(per_class_csv, index=False)
    per_class_json.write_text(
        json.dumps(metrics["per_class"], indent=2), encoding="utf-8"
    )
    overall_path.write_text(
        json.dumps(metrics["overall"], indent=2), encoding="utf-8"
    )
    malignant_payload = {
        "class": MALIGNANT_CLASS,
        "recall": metrics["overall"]["malignant_recall"],
        "precision": metrics["overall"]["malignant_precision"],
        "f1": metrics["overall"]["malignant_f1"],
        "support": next(
            c["support"] for c in metrics["per_class"] if c["class"] == MALIGNANT_CLASS
        ),
        "split": split,
        "tag": tag,
    }
    if metrics.get("unseen_original_test_subset"):
        uo = metrics["unseen_original_test_subset"]["overall"]
        malignant_payload["unseen_original_test_subset"] = {
            "n_samples": metrics["unseen_original_test_subset"]["n_samples"],
            "recall": uo["malignant_recall"],
            "precision": uo["malignant_precision"],
            "f1": uo["malignant_f1"],
        }
    malignant_path.write_text(
        json.dumps(malignant_payload, indent=2), encoding="utf-8"
    )
    metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report_txt.write_text(metrics["classification_report"], encoding="utf-8")

    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix_raw"]),
        cm_raw_png,
        normalized=False,
        title=f"{tag}: confusion matrix (raw)",
    )
    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix_normalized"]),
        cm_norm_png,
        normalized=True,
        title=f"{tag}: confusion matrix (row-normalized)",
    )

    # Convenience aliases for the primary baseline (adam)
    if tag == "vgg16_adam" or tag.endswith("_adam"):
        for src, dst_name in [
            (overall_path, "overall.json"),
            (per_class_csv, "per_class.csv"),
            (per_class_json, "per_class.json"),
            (metrics_json, "metrics.json"),
            (malignant_path, "malignant_recall.json"),
            (cm_raw_png, "confusion_matrix_raw.png"),
            (cm_norm_png, "confusion_matrix_normalized.png"),
            (report_txt, "classification_report.txt"),
        ]:
            dst = report_dir / dst_name
            dst.write_bytes(src.read_bytes())

    print(
        f"accuracy={metrics['overall']['accuracy']:.4f} "
        f"macro_f1={metrics['overall']['macro_f1']:.4f} "
        f"malignant_recall={metrics['overall']['malignant_recall']:.4f}"
    )
    unseen = metrics.get("unseen_original_test_subset")
    if unseen:
        uo = unseen["overall"]
        print(
            f"unseen_subset(n={unseen['n_samples']}): "
            f"accuracy={uo['accuracy']:.4f} "
            f"macro_f1={uo['macro_f1']:.4f} "
            f"malignant_recall={uo['malignant_recall']:.4f}"
        )
    print(f"Wrote reports under {report_dir}")
    return metrics


def write_optimizer_comparison(
    rows: list[dict[str, Any]], report_dir: Path
) -> Path:
    df = pd.DataFrame(rows)
    out = report_dir / "optimizer_comparison.csv"
    df.to_csv(out, index=False)
    return out


def write_baseline_readme(report_dir: Path, comparison_rows: list[dict[str, Any]]) -> None:
    """Machine-facing notes for the baseline folder (not the project README)."""
    lines = [
        "# Baseline evaluation notes",
        "",
        f"- Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`",
        "- Split: Phase-0 held-out `data/splits/test.csv`",
        "- Primary baseline weights: `vgg16_adam.h5`",
        "",
        "## Malignant-class recall",
        "",
        "The malignant class is "
        f"`{MALIGNANT_CLASS}`. Its recall is highlighted in "
        "`overall.json` as `malignant_recall` and in "
        "`optimizer_comparison.csv`.",
        "",
        "## Legacy-checkpoint caveat",
        "",
        "`vgg16_adam.h5` was trained on the original `unbiased_dataset/train` "
        "folder. The Phase-0 test split reassigns images, so full-split metrics "
        "can be optimistic. See `unseen_original_test_subset` inside "
        "`vgg16_adam_metrics.json` / `metrics.json` for metrics restricted to "
        "images that originally lived under `unbiased_dataset/test/`.",
        "",
        "## Optimizer variants",
        "",
    ]
    for row in comparison_rows:
        status = row.get("status", "")
        if status == "evaluated":
            lines.append(
                f"- **{row['optimizer']}**: accuracy={row['accuracy']:.4f}, "
                f"macro_f1={row['macro_f1']:.4f}, "
                f"malignant_recall={row['malignant_recall']:.4f} "
                f"(weights: `{row['weights_path']}`)"
            )
        else:
            lines.append(
                f"- **{row['optimizer']}**: **not evaluated** — {row.get('reason', status)}"
            )
    lines.append("")
    lines.append(
        "Missing optimizer weights should be retrained in Phase 2 from "
        "`configs/` and re-run through `python -m skinai.evaluate --optimizer-scan`."
    )
    lines.append("")
    (report_dir / "NOTES.md").write_text("\n".join(lines), encoding="utf-8")


def run_optimizer_scan(
    split: str = "test",
    report_dir: Path | None = None,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    report_dir = Path(report_dir) if report_dir else DEFAULT_REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    discovered = discover_optimizer_weights()
    rows: list[dict[str, Any]] = []

    for optimizer, path in discovered.items():
        if path is None:
            rows.append(
                {
                    "optimizer": optimizer,
                    "status": "missing_weights",
                    "reason": (
                        "Weights not found; retrain in Phase 2 or place "
                        f"{OPTIMIZER_WEIGHT_CANDIDATES[optimizer][0]} in repo root."
                    ),
                    "weights_path": "",
                    "accuracy": np.nan,
                    "macro_f1": np.nan,
                    "malignant_recall": np.nan,
                    "n_samples": np.nan,
                }
            )
            print(f"[skip] {optimizer}: weights missing")
            continue

        tag = f"vgg16_{optimizer}"
        metrics = evaluate_model(
            path,
            split=split,
            report_dir=report_dir,
            batch_size=batch_size,
            tag=tag,
        )
        overall = metrics["overall"]
        rows.append(
            {
                "optimizer": optimizer,
                "status": "evaluated",
                "reason": "",
                "weights_path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "accuracy": overall["accuracy"],
                "macro_f1": overall["macro_f1"],
                "malignant_recall": overall["malignant_recall"],
                "malignant_precision": overall["malignant_precision"],
                "malignant_f1": overall["malignant_f1"],
                "n_samples": overall["n_samples"],
            }
        )

    write_optimizer_comparison(rows, report_dir)
    write_baseline_readme(report_dir, rows)
    print(f"Wrote {report_dir / 'optimizer_comparison.csv'}")
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate SkinAI classifiers")
    p.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to a .h5/.keras model (default: vgg16_adam.h5)",
    )
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument(
        "--report-dir",
        type=str,
        default=str(DEFAULT_REPORT_DIR),
        help="Directory for metrics / plots",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Filename prefix for artifacts (default: weights stem)",
    )
    p.add_argument(
        "--optimizer-scan",
        action="store_true",
        help="Evaluate all known optimizer weight files and write comparison CSV",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report_dir = Path(args.report_dir)

    # Prefer local CPU-friendly TF settings when no GPU is present
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__}; GPUs={gpus}")

    # Default one-command path: scan all known optimizer weights + write comparison.
    if args.optimizer_scan or args.weights is None:
        run_optimizer_scan(
            split=args.split, report_dir=report_dir, batch_size=args.batch_size
        )
        return 0

    weights = Path(args.weights)
    if not weights.is_file():
        print(f"Weights not found: {weights}", file=sys.stderr)
        return 1

    evaluate_model(
        weights,
        split=args.split,
        report_dir=report_dir,
        batch_size=args.batch_size,
        tag=args.tag,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
