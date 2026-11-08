# SkinAI Phase 0 Audit

- Generated (UTC): `2026-11-08T06:25:35.910448+00:00`
- Seed: `42`
- Perceptual-hash threshold (Hamming): `5`
- Data root: `unbiased_dataset`

## Inconsistencies found

1. **Validation vs test naming:** The on-disk folder is `unbiased_dataset/test`, but every notebook assigns it to `validation_dir` / `validation_generator`. After training, the same generator is evaluated and printed as **Test Accuracy**. The README reports this number as **validation** accuracy (~73.5%). There is no true held-out test set in the original workflow.
2. **"Fine-tuned" vs frozen backbone:** README/apps describe a fine-tuned VGG16, but notebooks set `layer.trainable = False` for the entire ImageNet backbone. Only the custom dense head is trained.
3. **How the original split was created:** Unknown from this repo. Images live under pre-made `train/` and `test/` folders (Kaggle path `/kaggle/input/unbiased/unbiased_dataset/...`). No split script, seed, or stratification documentation is present.
4. **Nadam notebook is not Nadam:** `notebooks/vgg16_nadam.ipynb` compiles with `optimizer='adam'`, plots titled "Adam", saves `vgg16_adam.h5`, and its saved outputs are identical to `vgg16-adam.ipynb` (Test Accuracy 0.7350).
5. **Class-name mismatch:** On-disk nail class is `Nail Fungus and other Nail Disease`; UI code uses `Nail Fungus and other nail disorders`.
6. **Gemini model mismatch:** `skin.py` uses `gemini-1.5-pro`; `app.py` uses `gemini-pro-vision`.
7. **OpenAI path is broken:** `OPEN.PY` calls `openai.Completion.create` with `model="gpt-3.5-turbo"` (a chat model) and never sends the uploaded image to OpenAI.
8. **LLM can dilute classifier authority:** Advice prompts say `You have been diagnosed with {prediction}` and send the raw image to Gemini, inviting the LLM to re-interpret the image rather than only explaining the classifier output.
9. **Hardcoded absolute Kaggle paths** in notebooks; local apps use relative `vgg16_adam.h5` only.
10. **Reported metrics are not independent test metrics.** Adam "Test Accuracy: 0.7350" was measured on the same folder used as `validation_data` during the 80-epoch fit.

## Original dataset class distribution

| Split | Class | Count |
| --- | --- | ---: |
| train | Acne and Rosacea Photos | 840 |
| train | Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions | 1149 |
| train | Eczema Photos | 1235 |
| train | Nail Fungus and other Nail Disease | 1040 |
| train | **TOTAL** | **4264** |
| test | Acne and Rosacea Photos | 311 |
| test | Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions | 288 |
| test | Eczema Photos | 309 |
| test | Nail Fungus and other Nail Disease | 261 |
| test | **TOTAL** | **1169** |
| all | **GRAND TOTAL** | **5433** |

## Notebook-reported accuracies (from saved outputs)

These are **not** held-out test accuracies; they evaluate the `unbiased_dataset/test` folder that was also used as validation during training.

| Notebook | Optimizer in code | Printed "Test Accuracy" |
| --- | --- | ---: |
| `vgg16-adam.ipynb` | adam | 0.7350 |
| `vgg16-sgd.ipynb` | sgd | 0.6974 |
| `vgg16-adagrad.ipynb` | adagrad | 0.7145 |
| `vgg16-adadelta.ipynb` | adadelta | 0.6487 |
| `vgg16_nadam.ipynb` | adam (bug) | 0.7350 (same as Adam) |

## Data leakage

- Exact MD5 duplicates across original `train` and `test`: **356** pairs (350 unique train files, 334 unique test files involved).
- Near-duplicate pairs (phash Hamming ≤ 5, excluding exact MD5 pairs): **22** pairs (22 unique train files, 19 unique test files involved).
- Combined unique files participating in any cross-split leak: **719**.
- Within-corpus duplicate/near-dup clusters collapsed for the official split: **4897** unique images kept from **5433** files (536 discarded as duplicates of a canonical file).

Pair-level detail is saved at `reports/audit_leakage_pairs.csv`.

## Official leakage-free split

Built by (1) clustering exact MD5 and same-label near-duplicates (phash ≤ 5), (2) keeping one canonical file per cluster, (3) stratified split with `test=15%`, `val=15%` of the unique pool, `seed=42`.

| Split | Class | Count |
| --- | --- | ---: |
| train | Acne and Rosacea Photos | 595 |
| train | Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions | 967 |
| train | Eczema Photos | 997 |
| train | Nail Fungus and other Nail Disease | 868 |
| train | **TOTAL** | **3427** |
| val | Acne and Rosacea Photos | 128 |
| val | Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions | 207 |
| val | Eczema Photos | 214 |
| val | Nail Fungus and other Nail Disease | 186 |
| val | **TOTAL** | **735** |
| test | Acne and Rosacea Photos | 128 |
| test | Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions | 207 |
| test | Eczema Photos | 214 |
| test | Nail Fungus and other Nail Disease | 186 |
| test | **TOTAL** | **735** |
| all | **TOTAL** | **4897** |

Manifests:

- `data/splits/train.csv`
- `data/splits/val.csv`
- `data/splits/test.csv`
- `data/splits/all.csv`

## Notes / TODOs

- Original split provenance (patient-level? random file split?) cannot be recovered from this repository.
- Only `vgg16_adam.h5` is present locally; other optimizer weights were not found at repo root.
- No GPU detected in the current environment at audit time; later training phases may need a smoke-test CPU config.
