"""Fit calibration / abstain / OOD policies and write reports/uncertainty/.

Usage:
    python -m skinai.uncertainty --fit --model efficientnet_b0
    python -m skinai.uncertainty --fit --model both
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from skinai.abstain import (
    choose_abstain_threshold,
    plot_selective_curve,
    save_json,
    selective_prediction_curve,
)
from skinai.calibrate import (
    expected_calibration_error,
    fit_temperature,
    plot_reliability_diagram,
    save_temperature,
    softmax_logits,
)
from skinai.constants import CLASS_NAMES
from skinai.data import REPO_ROOT, load_split, load_xy
from skinai.inference import ModelName, load_classifier, predict_logits
from skinai.ood import (
    energy_score,
    fit_energy_threshold,
    generate_non_skin_set,
    load_ood_images,
    save_ood_config,
)

REPORT_DIR = REPO_ROOT / "reports" / "uncertainty"
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "uncertainty"


def _run_for_model(model_name: ModelName) -> dict[str, Any]:
    print(f"=== Uncertainty pipeline: {model_name} ===")
    model = load_classifier(model_name)
    policy_dir = ARTIFACT_DIR / model_name
    out_dir = REPORT_DIR / model_name
    policy_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_df = load_split("val")
    test_df = load_split("test")
    x_val, y_val, _ = load_xy(val_df)
    x_test, y_test, _ = load_xy(test_df)

    print("Computing validation logits...")
    logits_val = predict_logits(model, x_val, model_name)
    print("Computing test logits...")
    logits_test = predict_logits(model, x_test, model_name)

    # --- Temperature scaling (fit on val only) ---
    temperature = fit_temperature(logits_val, y_val)
    print(f"Fitted temperature T={temperature:.4f} on validation")
    save_temperature(
        temperature,
        policy_dir / "temperature.json",
        meta={"model_name": model_name, "fit_split": "val", "n_val": int(len(y_val))},
    )

    probs_test_before = softmax_logits(logits_test, temperature=1.0)
    probs_test_after = softmax_logits(logits_test, temperature=temperature)
    ece_before = expected_calibration_error(probs_test_before, y_test)
    ece_after = expected_calibration_error(probs_test_after, y_test)
    plot_reliability_diagram(
        ece_before,
        ece_after,
        out_dir / "reliability_diagram.png",
        title=f"{model_name}: reliability (test)",
    )
    ece_payload = {
        "model_name": model_name,
        "temperature": temperature,
        "ece_before": ece_before["ece"],
        "ece_after": ece_after["ece"],
        "ece_before_detail": ece_before,
        "ece_after_detail": ece_after,
        "split_eval": "test",
        "fit_split": "val",
    }
    (out_dir / "ece.json").write_text(json.dumps(ece_payload, indent=2), encoding="utf-8")
    print(f"ECE before={ece_before['ece']:.4f} after={ece_after['ece']:.4f}")

    # --- Abstain threshold from validation calibrated probs ---
    probs_val_cal = softmax_logits(logits_val, temperature=temperature)
    curve = selective_prediction_curve(y_val, probs_val_cal)
    chosen = choose_abstain_threshold(curve, min_coverage=0.70, target_accuracy=0.85)
    plot_selective_curve(curve, chosen, out_dir / "selective_prediction_curve.png")
    save_json(curve, out_dir / "selective_prediction_curve.json")
    save_json(
        {**chosen, "model_name": model_name, "fit_split": "val", "temperature": temperature},
        out_dir / "abstain_threshold.json",
    )
    save_json(
        {**chosen, "model_name": model_name, "fit_split": "val", "temperature": temperature},
        policy_dir / "abstain_threshold.json",
    )
    # CSV for easy plotting
    with (out_dir / "selective_prediction_curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["threshold", "coverage", "n_accepted", "n_total", "accuracy_accepted"]
        )
        writer.writeheader()
        for row in curve:
            writer.writerow(row)
    print(
        f"Abstain threshold={chosen['threshold']:.4f} "
        f"(val coverage={chosen['coverage']:.3f}, acc={chosen['accuracy_accepted']:.3f})"
    )

    # Apply abstain on test (report only)
    conf_test = probs_test_after.max(axis=1)
    pred_test = probs_test_after.argmax(axis=1)
    accept = conf_test >= chosen["threshold"]
    test_selective = {
        "threshold": chosen["threshold"],
        "coverage": float(accept.mean()),
        "accuracy_accepted": float((pred_test[accept] == y_test[accept]).mean())
        if accept.any()
        else None,
        "accuracy_full": float((pred_test == y_test).mean()),
        "n_accepted": int(accept.sum()),
        "n_total": int(len(y_test)),
    }
    save_json(test_selective, out_dir / "test_selective_metrics.json")

    # --- OOD: synthetic non-skin set ---
    ood_dir = generate_non_skin_set(REPO_ROOT / "data" / "ood_non_skin")
    x_ood = load_ood_images(ood_dir)
    logits_ood = predict_logits(model, x_ood, model_name)
    # Use unscaled logits for energy (standard); temperature still available for classification
    e_id = energy_score(logits_val, temperature=1.0)
    e_ood = energy_score(logits_ood, temperature=1.0)
    ood_fit = fit_energy_threshold(e_id, e_ood, target_id_keep_rate=0.95)
    ood_fit["model_name"] = model_name
    ood_fit["ood_set"] = str(ood_dir.relative_to(REPO_ROOT)).replace("\\", "/")
    save_ood_config(ood_fit, policy_dir / "ood_threshold.json")
    save_ood_config(ood_fit, out_dir / "ood_threshold.json")

    # Eval OOD detect on held-out ID test + OOD set
    e_test = energy_score(logits_test, temperature=1.0)
    thr = ood_fit["threshold"]
    ood_eval = {
        "threshold": thr,
        "test_id_reject_rate": float((e_test > thr).mean()),
        "ood_detect_rate": float((e_ood > thr).mean()),
        "energy_id_val_mean": float(e_id.mean()),
        "energy_ood_mean": float(e_ood.mean()),
        "energy_id_test_mean": float(e_test.mean()),
        "n_ood": int(len(e_ood)),
        "n_test": int(len(e_test)),
    }
    save_json(ood_eval, out_dir / "ood_eval.json")
    print(
        f"OOD energy thr={thr:.4f} | test ID reject={ood_eval['test_id_reject_rate']:.3f} "
        f"| OOD detect={ood_eval['ood_detect_rate']:.3f}"
    )

    summary = {
        "model_name": model_name,
        "temperature": temperature,
        "ece_before": ece_before["ece"],
        "ece_after": ece_after["ece"],
        "abstain": chosen,
        "test_selective": test_selective,
        "ood": ood_eval,
        "policy_dir": str(policy_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "report_dir": str(out_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
    }
    save_json(summary, out_dir / "summary.json")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit SkinAI uncertainty policies")
    p.add_argument("--fit", action="store_true", help="Fit T, abstain, OOD and write reports")
    p.add_argument(
        "--model",
        choices=["efficientnet_b0", "vgg16", "both"],
        default="efficientnet_b0",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.fit:
        print("Pass --fit")
        return 1
    models: list[ModelName]
    if args.model == "both":
        models = ["efficientnet_b0", "vgg16"]
    else:
        models = [args.model]  # type: ignore[list-item]

    summaries = []
    for name in models:
        summaries.append(_run_for_model(name))

    # Combined comparison table
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in summaries:
        rows.append(
            {
                "model": s["model_name"],
                "temperature": s["temperature"],
                "ece_before": s["ece_before"],
                "ece_after": s["ece_after"],
                "abstain_threshold": s["abstain"]["threshold"],
                "val_coverage": s["abstain"]["coverage"],
                "val_accuracy_accepted": s["abstain"]["accuracy_accepted"],
                "test_coverage": s["test_selective"]["coverage"],
                "test_accuracy_accepted": s["test_selective"]["accuracy_accepted"],
                "ood_detect_rate": s["ood"]["ood_detect_rate"],
                "test_id_reject_rate": s["ood"]["test_id_reject_rate"],
            }
        )
    pd.DataFrame(rows).to_csv(REPORT_DIR / "uncertainty_comparison.csv", index=False)
    save_json(summaries, REPORT_DIR / "summary_all.json")
    print(f"Wrote {REPORT_DIR / 'uncertainty_comparison.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
