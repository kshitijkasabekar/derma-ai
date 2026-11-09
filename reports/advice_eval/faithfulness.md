# Advice faithfulness evaluation

- Rubric: `faithfulness_v1`
- Advice provider: `gemini`
- Judge provider: `gemini`
- Timestamp (UTC): 2026-11-09T11:44:01.429611+00:00
- Cases scored: 4 / 4
- Mean supported fraction: 1.0

## Limitations

- LLM-as-judge can hallucinate support judgments and is not a clinical validator.
- Judge uses the same provider family as configured; results are engineering checks only.
- KB contains short excerpts, not full source pages.

## Per-case summary

### acne_rosacea
- Class: Acne and Rosacea Photos
- Fallback: False (None)
- Supported fraction: 1.0
- Error: None

### malignant
- Class: Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions
- Fallback: False (None)
- Supported fraction: 1.0
- Error: None

### eczema
- Class: Eczema Photos
- Fallback: False (None)
- Supported fraction: 1.0
- Error: None

### nail
- Class: Nail Fungus and other Nail Disease
- Fallback: False (None)
- Supported fraction: 1.0
- Error: None

