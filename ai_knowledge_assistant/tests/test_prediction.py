"""Tests for ML text classification prediction endpoints."""

from __future__ import annotations


def test_prediction_endpoint_returns_valid_class(client):
    """POST /predict should return a valid binary label and save record in SQLite."""
    response = client.post(
        "/predict",
        json={"text": "Thank you for writing such a clear and helpful guide!"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["input_text"] == "Thank you for writing such a clear and helpful guide!"
    assert data["prediction"] in {"Normal", "Abuse / Offensive"}
    if data["confidence"] is not None:
        assert 0.0 <= data["confidence"] <= 1.0

    # Verify prediction was saved in SQLite
    history_resp = client.get("/predictions")
    assert history_resp.status_code == 200
    items = history_resp.json()
    assert len(items) == 1
    assert items[0]["predicted_label"] == data["prediction"]


def test_empty_prediction_input_is_rejected(client):
    """Empty or whitespace-only prediction text must be rejected with HTTP 422."""
    resp_empty = client.post("/predict", json={"text": ""})
    assert resp_empty.status_code == 422

    resp_spaces = client.post("/predict", json={"text": "    \n\t  "})
    assert resp_spaces.status_code == 422
