# Legacy UIs (pre–Phase 6)

Kept (not deleted) for reference. **Do not use these as the primary entrypoint.**

| File | Notes |
| --- | --- |
| `skin.py` | Streamlit + Gemini advice |
| `OPEN.PY` | Streamlit + OpenAI advice |
| `app.py` | Previous Flask UI (VGG16 + advice) |
| `test.py` | Streamlit classifier-only |
| `templates/` | Previous Flask templates |

**Current app (Flask only):** from repo root:

```bash
python -m app.main
# or: flask --app app.main run --port 7860
```

Endpoints: `GET /health`, `POST /predict`, browser UI at `/`.
