# SkinAI knowledge base

Patient-facing reference snippets for RAG advice (Phase 5).

## License / redistribution

Full third-party web pages are **not** copied here. Each document stores:

- source organization, title, canonical URL
- retrieval date
- **short excerpts** for educational retrieval only

Readers should open the linked pages for the full, authoritative text. If you need fuller redistributable text, confirm licenses before expanding these files.

## Classes covered

| Class key | Condition group |
| --- | --- |
| `acne_rosacea` | Acne and Rosacea Photos |
| `malignant` | Actinic Keratosis / BCC / other malignant lesions |
| `eczema` | Eczema Photos |
| `nail` | Nail Fungus and other Nail Disease |

## Rebuild index

```bash
python scripts/build_advice_index.py
```

Index artifacts go to `artifacts/advice_index/` (gitignored with other artifacts).
