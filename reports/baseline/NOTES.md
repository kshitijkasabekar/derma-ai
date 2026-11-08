# Baseline evaluation notes

- Generated (UTC): `2026-11-08T06:38:50.587348+00:00`
- Split: Phase-0 held-out `data/splits/test.csv`
- Primary baseline weights: `vgg16_adam.h5`

## Malignant-class recall

The malignant class is `Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions`. Its recall is highlighted in `overall.json` as `malignant_recall` and in `optimizer_comparison.csv`.

## Legacy-checkpoint caveat

`vgg16_adam.h5` was trained on the original `unbiased_dataset/train` folder. The Phase-0 test split reassigns images, so full-split metrics can be optimistic. See `unseen_original_test_subset` inside `vgg16_adam_metrics.json` / `metrics.json` for metrics restricted to images that originally lived under `unbiased_dataset/test/`.

## Optimizer variants

- **adam**: accuracy=0.7701, macro_f1=0.7676, malignant_recall=0.6087 (weights: `vgg16_adam.h5`)
- **sgd**: **not evaluated** — Weights not found; retrain in Phase 2 or place vgg16_sgd.h5 in repo root.
- **adagrad**: **not evaluated** — Weights not found; retrain in Phase 2 or place vgg16_adagrad.h5 in repo root.
- **adadelta**: **not evaluated** — Weights not found; retrain in Phase 2 or place vgg16_adadelta.h5 in repo root.
- **nadam**: **not evaluated** — Weights not found; retrain in Phase 2 or place vgg16_nadam.h5 in repo root.

Missing optimizer weights should be retrained in Phase 2 from `configs/` and re-run through `python -m skinai.evaluate --optimizer-scan`.
