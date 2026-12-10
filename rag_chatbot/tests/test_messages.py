"""Tests for chat message endpoints."""

from datetime import datetime

from fastapi.testclient import TestClient

MESSAGE_DATA = {"sender": "Ada", "message": "Hello, everyone!"}


def test_create_message(client: TestClient) -> None:
    response = client.post("/messages", json=MESSAGE_DATA)

    assert response.status_code == 201
    body = response.json()
    assert body["id"] == 1
    assert body["sender"] == MESSAGE_DATA["sender"]
    assert body["message"] == MESSAGE_DATA["message"]
    assert datetime.fromisoformat(body["created_at"])


def test_get_all_messages(client: TestClient) -> None:
    client.post("/messages", json=MESSAGE_DATA)

    response = client.get("/messages")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["message"] == MESSAGE_DATA["message"]


def test_get_missing_message_returns_404(client: TestClient) -> None:
    response = client.get("/messages/999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Message not found."


def test_delete_message(client: TestClient) -> None:
    created = client.post("/messages", json=MESSAGE_DATA).json()

    response = client.delete(f"/messages/{created['id']}")

    assert response.status_code == 204
    assert client.get(f"/messages/{created['id']}").status_code == 404


def test_invalid_message_returns_422(client: TestClient) -> None:
    response = client.post("/messages", json={"sender": " ", "message": ""})

    assert response.status_code == 422
