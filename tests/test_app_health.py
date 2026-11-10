from __future__ import annotations

from app.main import create_app


def test_health_endpoint():
    app = create_app(load_model_eager=False)
    client = app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert "model_name" in data
    assert "disclaimer" in data


def test_predict_rejects_missing_file():
    app = create_app(load_model_eager=False)
    client = app.test_client()
    resp = client.post("/predict")
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "missing_file"
