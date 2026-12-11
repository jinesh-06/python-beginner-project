"""Tests for GET /health and system readiness."""

from __future__ import annotations


def test_health_endpoint_returns_200(client):
    """Health check endpoint should return HTTP 200 with expected structure."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["database"] == "connected"
    assert isinstance(data["model_loaded"], bool)
    assert isinstance(data["gemini_configured"], bool)
    assert isinstance(data["indexed_documents"], int)


def test_swagger_docs_accessible(client):
    """Swagger OpenAPI UI should be reachable at /docs."""
    response = client.get("/docs")
    assert response.status_code == 200
