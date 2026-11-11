# SkinAI

Educational skin-lesion image classifier with calibrated uncertainty, Grad-CAM explanations, and **RAG-grounded** care suggestions.

Upload a lesion photo → the model predicts one of four condition groups (with calibrated confidence, abstain / OOD checks, and a Grad-CAM overlay) → optional advice is generated **only from retrieved reference excerpts**, with citations. The LLM never overrides the classifier label.

> **Disclaimer:** Educational / research use only. **Not** a medical device. Do not use for diagnosis or treatment decisions. See a qualified clinician for personal advice. Uploaded images are not stored by the app.

For intended use, limitations, and bias notes, see [`MODEL_CARD.md`](MODEL_CARD.md).

## Features

- 4-class skin lesion classification (DermNet-derived data)
- **Baseline:** frozen-backbone VGG16 (Keras)
- **Default runtime model:** EfficientNet-B0 (`timm` / PyTorch), staged fine-tuning
- Leakage-checked train / val / **held-out test** splits (`data/splits/`)
- Temperature scaling, abstain policy, energy-based OOD flag
- Grad-CAM overlays
- RAG advice (FAISS + TF-IDF over a small AAD/NHS excerpt KB) via Gemini or OpenAI
- Single **Flask** app: browser UI + `GET /health` + `POST /predict`
- Tests, Docker / Compose, GitHub Actions CI

## Classes

| Folder / label |
| --- |
| Acne and Rosacea Photos |
| Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions |
| Eczema Photos |
| Nail Fungus and other Nail Disease |

## Verified metrics (do not invent beyond these)

| Metric | Value | Source |
| --- | --- | --- |
| VGG16 Adam held-out test accuracy | 0.770 | `reports/baseline/overall.json` |
| VGG16 Adam macro-F1 | 0.768 | same |
| VGG16 Adam malignant-class recall | 0.609 | `reports/baseline/malignant_recall.json` |
| EfficientNet-B0 ECE before / after temperature scaling | 0.024 / 0.021 | `reports/uncertainty/efficientnet_b0/summary.json` |
| EfficientNet selective test accuracy (when not abstaining) | 0.917 at ~74% coverage | same |
| EfficientNet synthetic OOD detect rate | 0.0 (known weak) | same |
| Advice faithfulness (LLM-as-judge, 4 cases) | mean supported fraction 1.0 | `reports/advice_eval/faithfulness.json` |

Full side-by-side `reports/model_comparison.csv` (params, latency, etc.) is still TODO — see `reports/model_comparison.TODO.md`.

## Project structure

```text
SkinAI/
├── app/                      # Flask UI + /health + /predict
├── src/skinai/               # data, train, evaluate, explain, calibrate, ood, advice, predict
├── configs/                  # YAML training + advice configs
├── scripts/                  # eval, index build, weight download, Colab notes
├── knowledge_base/           # short citable excerpts + URLs for RAG
├── data/splits/              # official train/val/test manifests
├── data/ood_non_skin/        # synthetic non-skin images for OOD checks
├── reports/                  # audit, baseline, Grad-CAM, uncertainty, advice_eval
├── artifacts/                # weights, uncertainty policies, advice index (gitignored)
├── tests/                    # pytest (no API keys / GPU required)
├── legacy/                   # old Streamlit/Flask entrypoints (not used)
├── notebooks/                # original VGG optimizer experiments + Colab train notebook
├── Dockerfile
├── docker-compose.yml
├── MODEL_CARD.md
├── requirements.txt
└── .env.example
```

## Requirements

- Python 3.11 recommended (matches Docker)
- Weights (not committed):
  - Default: `artifacts/efficientnet_b0/best.pt`
  - Uncertainty policies: `artifacts/uncertainty/efficientnet_b0/`
  - Advice index: `artifacts/advice_index/` (or rebuild — see below)
  - Optional baseline: `vgg16_adam.h5`
- API key for advice (optional if you only want classification):
  - `GOOGLE_API_KEY` (Gemini, default) or `OPENAI_API_KEY`

```bash
cp .env.example .env   # then fill keys
pip install -r requirements.txt
pip install -e .
```

Host weights somewhere public, then:

```bash
python scripts/download_weights.py --url <URL> --sha256 <HEX>
```

Rebuild the advice index:

```bash
python scripts/build_advice_index.py
```

## How to run

### Flask (recommended)

```bash
python -m app.main
```

Open http://127.0.0.1:7860

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Browser UI |
| `GET /health` | Liveness + model / weights status |
| `POST /predict` | Multipart field `file` or `image` → JSON prediction + advice |

Env knobs: `SKINAI_MODEL` (`efficientnet_b0` \| `vgg16`), `ADVICE_PROVIDER` (`gemini` \| `openai` \| `static`), `PORT` (default `7860`).

### Docker

```bash
docker compose up --build
```

Mounts `./artifacts` into the container for weights and policies.

### Tests / lint

```bash
pytest
ruff check src app tests scripts
mypy src/skinai
```

## Inference flow

1. User uploads a JPG/PNG (kept in memory only; not written to disk).
2. Image → 224×224 RGB, scaled to `[0, 1]`.
3. `predict()` runs OOD check → classify → temperature-scaled probabilities → abstain if low confidence → optional Grad-CAM.
4. If not OOD/abstain, `generate_advice()` retrieves KB chunks for the predicted class and calls the configured LLM with citation rules; otherwise a safe static fallback is returned.
5. UI / JSON shows class, calibrated probs, flags, overlay, advice, and source links.

## Training (optional)

Config-driven training:

```bash
python -m skinai.train --config configs/efficientnet_b0.yaml
```

GPU Colab notes: `scripts/COLAB_TRAIN.md`, `notebooks/train_new_model.ipynb`.

Legacy VGG optimizer notebooks remain under `notebooks/vgg16-*.ipynb` for history.

## License

MIT — see [LICENSE](LICENSE). Dataset images follow their original source terms and are not redistributed in this repo.
