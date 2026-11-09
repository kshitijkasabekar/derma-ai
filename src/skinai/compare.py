"""Compare baseline vs new model on the held-out test set (run ONCE after training).

Produces: reports/model_comparison.csv

Usage:
    python -m skinai.compare \\
      --baseline-weights vgg16_adam.h5 \\
      --candidate-checkpoint artifacts/efficientnet_b0/best.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from skinai.constants import CLASS_NAMES, IMAGE_SIZE, MALIGNANT_CLASS
from skinai.data import REPO_ROOT, load_split, load_xy
from skinai.evaluate import compute_metrics


def _latency_keras(model, x_sample: np.ndarray, warmup: int = 5, runs: int = 50) -> float:
    for _ in range(warmup):
        model.predict(x_sample, verbose=0)
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(x_sample, verbose=0)
    return (time.perf_counter() - t0) / runs * 1000.0


def _latency_torch(model, x_sample, device, warmup: int = 5, runs: int = 50) -> float:
    import torch

    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x_sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(x_sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000.0


def eval_keras_weights(weights: Path, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    from tensorflow.keras.models import load_model

    from skinai.models.keras_vgg16 import keras_param_count

    model = load_model(str(weights))
    proba = model.predict(x, batch_size=32, verbose=1)
    pred = np.argmax(proba, axis=1)
    metrics = compute_metrics(y, pred, proba)
    latency = _latency_keras(model, x[:1])
    return {
        "model": weights.stem,
        "framework": "keras",
        "weights_path": str(weights.relative_to(REPO_ROOT)).replace("\\", "/")
        if weights.is_relative_to(REPO_ROOT)
        else str(weights),
        "accuracy": metrics["overall"]["accuracy"],
        "macro_f1": metrics["overall"]["macro_f1"],
        "malignant_recall": metrics["overall"]["malignant_recall"],
        "param_count": keras_param_count(model),
        "inference_latency_ms_cpu_bs1": latency,
        "n_test": int(len(y)),
    }


def eval_torch_checkpoint(ckpt: Path, paths: list[str], y: np.ndarray) -> dict[str, Any]:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    from skinai.models.timm_backbone import build_timm_classifier, count_all_params

    payload = torch.load(str(ckpt), map_location="cpu")
    backbone = payload.get("backbone", "efficientnet_b0")
    image_size = int(payload.get("image_size", IMAGE_SIZE[0]))
    model = build_timm_classifier(backbone, pretrained=False)
    model.load_state_dict(payload["model_state"])
    # Force CPU latency measurement as required by the prompt
    device = torch.device("cpu")
    model.to(device)
    model.eval()

    tfm = transforms.Compose(
        [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
    )

    class _DS(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, idx):
            img = Image.open(paths[idx]).convert("RGB")
            return tfm(img), int(y[idx])

    loader = DataLoader(_DS(), batch_size=32, shuffle=False)
    preds, probas = [], []
    with torch.no_grad():
        for xb, _ in loader:
            logits = model(xb.to(device))
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            probas.append(prob)
            preds.append(prob.argmax(axis=1))
    y_pred = np.concatenate(preds)
    y_proba = np.concatenate(probas)
    metrics = compute_metrics(y, y_pred, y_proba)

    # latency on CPU, batch size 1
    sample = tfm(Image.open(paths[0]).convert("RGB")).unsqueeze(0)
    latency = _latency_torch(model, sample, device)

    return {
        "model": ckpt.stem if ckpt.stem != "best" else ckpt.parent.name,
        "framework": "torch",
        "weights_path": str(ckpt.relative_to(REPO_ROOT)).replace("\\", "/")
        if ckpt.is_relative_to(REPO_ROOT)
        else str(ckpt),
        "accuracy": metrics["overall"]["accuracy"],
        "macro_f1": metrics["overall"]["macro_f1"],
        "malignant_recall": metrics["overall"]["malignant_recall"],
        "param_count": count_all_params(model),
        "inference_latency_ms_cpu_bs1": latency,
        "n_test": int(len(y)),
        "backbone": backbone,
    }


def write_comparison(rows: list[dict[str, Any]], out_csv: Path) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    cols = [
        "model",
        "framework",
        "backbone",
        "accuracy",
        "macro_f1",
        "malignant_recall",
        "param_count",
        "inference_latency_ms_cpu_bs1",
        "n_test",
        "weights_path",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    df = df[cols]
    df.to_csv(out_csv, index=False)
    return out_csv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Write reports/model_comparison.csv")
    p.add_argument(
        "--baseline-weights",
        default="vgg16_adam.h5",
        help="Keras baseline weights (default: vgg16_adam.h5)",
    )
    p.add_argument(
        "--candidate-checkpoint",
        default="artifacts/efficientnet_b0/best.pt",
        help="Torch candidate checkpoint from Phase 2 training",
    )
    p.add_argument(
        "--split",
        default="test",
        help="Split to evaluate once (default: test)",
    )
    p.add_argument(
        "--out",
        default="reports/model_comparison.csv",
        help="Output CSV path",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    baseline = Path(args.baseline_weights)
    if not baseline.is_file():
        baseline = REPO_ROOT / args.baseline_weights
    candidate = Path(args.candidate_checkpoint)
    if not candidate.is_file():
        candidate = REPO_ROOT / args.candidate_checkpoint

    missing = []
    if not baseline.is_file():
        missing.append(str(baseline))
    if not candidate.is_file():
        missing.append(str(candidate))
    if missing:
        todo = REPO_ROOT / "reports" / "model_comparison.TODO.md"
        todo.write_text(
            "\n".join(
                [
                    "# model_comparison.csv not generated",
                    "",
                    "Missing artifacts:",
                    *[f"- `{m}`" for m in missing],
                    "",
                    "After Colab training, download the EfficientNet checkpoint into",
                    "`artifacts/efficientnet_b0/best.pt`, ensure `vgg16_adam.h5` is present,",
                    "then run:",
                    "",
                    "```bash",
                    "python -m skinai.compare",
                    "```",
                    "",
                    "Do not invent numbers — this file is intentionally empty until then.",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        print(f"Missing weights: {missing}")
        print(f"Wrote {todo}")
        return 2

    print(f"Loading held-out split={args.split}")
    df = load_split(args.split)
    x, y, paths = load_xy(df)

    rows: list[dict[str, Any]] = []
    print(f"Evaluating baseline: {baseline}")
    b = eval_keras_weights(baseline, x, y)
    b["backbone"] = "vgg16"
    rows.append(b)

    print(f"Evaluating candidate: {candidate}")
    c = eval_torch_checkpoint(candidate, paths, y)
    rows.append(c)

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    write_comparison(rows, out)
    meta = {"rows": rows, "malignant_class": MALIGNANT_CLASS, "split": args.split}
    (out.parent / "model_comparison.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out}")
    print(pd.DataFrame(rows)[["model", "accuracy", "macro_f1", "malignant_recall"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
