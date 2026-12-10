"""Tests for student CRUD endpoints."""

from fastapi.testclient import TestClient

STUDENT_DATA = {
    "name": "Ada Lovelace",
    "email": "ada@example.com",
    "department": "Computer Science",
}


def test_health_check(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_create_student(client: TestClient) -> None:
    response = client.post("/students", json=STUDENT_DATA)

    assert response.status_code == 201
    assert response.json() == {"id": 1, **STUDENT_DATA}


def test_get_all_students(client: TestClient) -> None:
    client.post("/students", json=STUDENT_DATA)

    response = client.get("/students")

    assert response.status_code == 200
    assert response.json() == [{"id": 1, **STUDENT_DATA}]


def test_get_student_by_id(client: TestClient) -> None:
    created = client.post("/students", json=STUDENT_DATA).json()

    response = client.get(f"/students/{created['id']}")

    assert response.status_code == 200
    assert response.json() == created


def test_get_missing_student_returns_404(client: TestClient) -> None:
    response = client.get("/students/999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Student not found."


def test_invalid_student_data_returns_422(client: TestClient) -> None:
    response = client.post(
        "/students",
        json={"name": "", "email": "not-an-email", "department": ""},
    )

    assert response.status_code == 422


def test_duplicate_student_email_returns_400(client: TestClient) -> None:
    client.post("/students", json=STUDENT_DATA)

    response = client.post("/students", json=STUDENT_DATA)

    assert response.status_code == 400
    assert response.json()["detail"] == "A student with this email already exists."


def test_update_student(client: TestClient) -> None:
    created = client.post("/students", json=STUDENT_DATA).json()
    updated_data = {
        "name": "Ada Byron",
        "email": "ada.byron@example.com",
        "department": "Mathematics",
    }

    response = client.put(f"/students/{created['id']}", json=updated_data)

    assert response.status_code == 200
    assert response.json() == {"id": created["id"], **updated_data}


def test_delete_student(client: TestClient) -> None:
    created = client.post("/students", json=STUDENT_DATA).json()

    response = client.delete(f"/students/{created['id']}")

    assert response.status_code == 204
    assert client.get(f"/students/{created['id']}").status_code == 404


def test_updating_to_another_students_email_returns_400(
    client: TestClient,
) -> None:
    client.post("/students", json=STUDENT_DATA)
    second_student = {
        "name": "Grace Hopper",
        "email": "grace@example.com",
        "department": "Mathematics",
    }
    created = client.post("/students", json=second_student).json()

    response = client.put(f"/students/{created['id']}", json=STUDENT_DATA)

    assert response.status_code == 400
