
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.db.database import SessionLocal
from app.db.user import User


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def registered_user(client):
    email = f"pytest-{uuid4().hex}@example.com"
    password = "TestPass123!"

    response = client.post(
        "/users/register",
        json={
            "full_name": "Pytest Customer",
            "email": email,
            "password": password
        }
    )

    assert response.status_code == 201, response.text

    yield {
        "email": email,
        "password": password
    }

    # Remove temporary test user from PostgreSQL
    db = SessionLocal()
    try:
        db.query(User).filter(
            User.email == email
        ).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()


def get_token(client, email, password):
    response = client.post(
        "/users/login",
        data={
            "username": email,
            "password": password
        }
    )

    assert response.status_code == 200, response.text

    return response.json()["access_token"]


def test_duplicate_registration(client, registered_user):
    response = client.post(
        "/users/register",
        json={
            "full_name": "Duplicate Customer",
            "email": registered_user["email"],
            "password": "AnotherPass123!"
        }
    )

    assert response.status_code == 409


def test_login_success_and_failure(client, registered_user):

    token = get_token(
        client,
        registered_user["email"],
        registered_user["password"]
    )

    assert token
    assert token.count(".") == 2

    wrong_response = client.post(
        "/users/login",
        data={
            "username": registered_user["email"],
            "password": "WrongPassword123!"
        }
    )

    assert wrong_response.status_code == 401


def test_profile_put_and_patch(client, registered_user):

    token = get_token(
        client,
        registered_user["email"],
        registered_user["password"]
    )

    headers = {
        "Authorization": f"Bearer {token}"
    }

    # GET profile
    get_response = client.get(
        "/users/me",
        headers=headers
    )

    assert get_response.status_code == 200

    # PUT complete profile
    put_response = client.put(
        "/users/me",
        headers=headers,
        json={
            "full_name": "Updated Customer",
            "email": registered_user["email"]
        }
    )

    assert put_response.status_code == 200
    assert put_response.json()["full_name"] == "Updated Customer"

    # PATCH only the name
    patch_response = client.patch(
        "/users/me",
        headers=headers,
        json={
            "full_name": "Final Customer"
        }
    )

    assert patch_response.status_code == 200
    assert patch_response.json()["full_name"] == "Final Customer"
    assert patch_response.json()["email"] == registered_user["email"]


def test_profile_requires_authentication(client):

    response = client.get("/users/me")

    assert response.status_code == 401


def test_account_deactivation(client, registered_user):

    token = get_token(
        client,
        registered_user["email"],
        registered_user["password"]
    )

    headers = {
        "Authorization": f"Bearer {token}"
    }

    # Incorrect password must be rejected
    wrong_response = client.post(
        "/users/me/deactivate",
        headers=headers,
        json={"current_password": "WrongPassword123!"}
    )

    assert wrong_response.status_code == 400

    # Correct password deactivates account
    deactivate_response = client.post(
        "/users/me/deactivate",
        headers=headers,
        json={"current_password": registered_user["password"]}
    )

    assert deactivate_response.status_code == 200

    # Old token must no longer access protected endpoints
    profile_response = client.get(
        "/users/me",
        headers=headers
    )

    assert profile_response.status_code == 401

    # Deactivated account cannot log in
    login_response = client.post(
        "/users/login",
        data={
            "username": registered_user["email"],
            "password": registered_user["password"]
        }
    )

    assert login_response.status_code == 403


def test_registration_validation(client):

    response = client.post(
        "/users/register",
        json={
            "full_name": "Test Customer",
            "email": "not-a-valid-email",
            "password": "short"
        }
    )

    assert response.status_code == 422
