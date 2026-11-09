"""Experiment tracking helpers (MLflow local + optional W&B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class Tracker:
    def __init__(self, cfg: dict[str, Any], run_name: str) -> None:
        tracking = cfg.get("tracking", {}) or {}
        self.use_mlflow = bool(tracking.get("mlflow", True))
        self.use_wandb = bool(tracking.get("wandb", False))
        self.run_name = run_name
        self._mlflow = None
        self._wandb = None
        self.active = False

        if self.use_mlflow:
            import mlflow

            uri = tracking.get("mlflow_uri", "mlruns")
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(cfg.get("experiment_name", "skinai"))
            mlflow.start_run(run_name=run_name)
            flat = _flatten(cfg)
            # drop non-serializable / private
            flat = {k: v for k, v in flat.items() if not k.startswith("_")}
            mlflow.log_params({k: str(v)[:250] for k, v in flat.items()})
            self._mlflow = mlflow
            self.active = True

        if self.use_wandb:
            import wandb

            self._wandb = wandb.init(
                project=tracking.get("wandb_project", "skinai"),
                name=run_name,
                config=cfg,
                reinit=True,
            )
            self.active = True

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if self._mlflow is not None:
            self._mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)
        if self._wandb is not None:
            payload = dict(metrics)
            if step is not None:
                payload["step"] = step
            self._wandb.log(payload)

    def log_artifact(self, path: str | Path) -> None:
        path = Path(path)
        if not path.exists():
            return
        if self._mlflow is not None:
            self._mlflow.log_artifact(str(path))
        if self._wandb is not None:
            self._wandb.save(str(path))

    def log_dict(self, data: dict[str, Any], filename: str, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        out = directory / filename
        out.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.log_artifact(out)
        return out

    def close(self) -> None:
        if self._mlflow is not None:
            self._mlflow.end_run()
        if self._wandb is not None:
            self._wandb.finish()


def _flatten(d: dict[str, Any], parent: str = "") -> dict[str, Any]:
    items: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{parent}.{k}" if parent else str(k)
        if isinstance(v, dict):
            items.update(_flatten(v, key))
        else:
            items[key] = v
    return items
