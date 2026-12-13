
from uuid import uuid4

from fastapi.testclient import TestClient

from app.main import app
from app.db.database import SessionLocal
from app.db.event import Event
from app.db.product import Product
from app.db.user import User


def test_event_tracking_flow():

    with TestClient(app) as client:

        email = f"event-{uuid4().hex}@example.com"
        password = "EventPass123!"

        user_id = None
        product_id = None

        try:
            # 1. Register a temporary test user
            register_response = client.post(
                "/users/register",
                json={
                    "full_name": "Event Test User",
                    "email": email,
                    "password": password
                }
            )

            assert register_response.status_code == 201

            user_id = register_response.json()["id"]

            # 2. Login and obtain JWT
            login_response = client.post(
                "/users/login",
                data={
                    "username": email,
                    "password": password
                }
            )

            assert login_response.status_code == 200

            token = login_response.json()["access_token"]

            headers = {
                "Authorization": f"Bearer {token}"
            }

            # 3. Create a temporary product
            product_response = client.post(
                "/products/",
                json={
                    "name": f"Event Test {uuid4().hex[:8]}",
                    "description": "Testing event tracking",
                    "price": 1500,
                    "category": "Testing"
                }
            )

            assert product_response.status_code == 201

            product_id = product_response.json()["id"]

            # 4. Verify authentication is required
            unauthorized_response = client.post(
                "/events/",
                json={
                    "product_id": product_id,
                    "event_type": "view"
                }
            )

            assert unauthorized_response.status_code == 401

            # 5. Record customer activities
            activities = [
                "view",
                "view",
                "addtocart",
                "transaction"
            ]

            for activity in activities:

                response = client.post(
                    "/events/",
                    headers=headers,
                    json={
                        "product_id": product_id,
                        "event_type": activity
                    }
                )

                assert response.status_code == 201, response.text

            # 6. Invalid event type must be rejected
            invalid_response = client.post(
                "/events/",
                headers=headers,
                json={
                    "product_id": product_id,
                    "event_type": "download"
                }
            )

            assert invalid_response.status_code == 422

            # 7. Non-existing product must return 404
            missing_product_response = client.post(
                "/events/",
                headers=headers,
                json={
                    "product_id": 999999999,
                    "event_type": "view"
                }
            )

            assert missing_product_response.status_code == 404

            # 8. Retrieve all events
            history_response = client.get(
                "/events/me",
                headers=headers
            )

            assert history_response.status_code == 200
            assert len(history_response.json()) == 4

            # 9. Filter view events
            view_response = client.get(
                "/events/me",
                headers=headers,
                params={"event_type": "view"}
            )

            assert view_response.status_code == 200
            assert len(view_response.json()) == 2

            # 10. Test pagination
            pagination_response = client.get(
                "/events/me",
                headers=headers,
                params={"skip": 0, "limit": 2}
            )

            assert pagination_response.status_code == 200
            assert len(pagination_response.json()) == 2

            # 11. Calculate interaction score
            score_response = client.get(
                "/events/interactions/me",
                headers=headers
            )

            assert score_response.status_code == 200

            scores = score_response.json()

            product_score = next(
                item for item in scores
                if item["product_id"] == product_id
            )

            assert product_score["view_count"] == 2
            assert product_score["cart_count"] == 1
            assert product_score["purchase_count"] == 1
            assert product_score["interaction_score"] == 10

        finally:
            # Clean up temporary test data
            db = SessionLocal()

            try:
                if user_id is not None:
                    db.query(Event).filter(
                        Event.user_id == user_id
                    ).delete(synchronize_session=False)

                if product_id is not None:
                    db.query(Product).filter(
                        Product.id == product_id
                    ).delete(synchronize_session=False)

                if user_id is not None:
                    db.query(User).filter(
                        User.id == user_id
                    ).delete(synchronize_session=False)

                db.commit()

            finally:
                db.close()
