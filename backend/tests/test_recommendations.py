
from fastapi.testclient import TestClient

from app.main import app


def test_popular_recommendations():
    with TestClient(app) as client:

        response = client.get(
            "/recommendations/popular",
            params={"limit": 5}
        )

        assert response.status_code == 200

        products = response.json()

        assert isinstance(products, list)
        assert len(products) <= 5

        # Verify descending popularity order
        scores = [
            product["popularity_score"]
            for product in products
        ]

        assert scores == sorted(scores, reverse=True)

        # Verify response fields
        if products:
            assert "product_id" in products[0]
            assert "unique_users" in products[0]
            assert "purchase_count" in products[0]
def test_retailrocket_popular_recommendations():
    with TestClient(app) as client:

        response = client.get(
            "/recommendations/retailrocket/popular",
            params={"limit": 5}
        )

        assert response.status_code == 200

        products = response.json()

        assert isinstance(products, list)
        assert len(products) == 5

        # Verify descending popularity order
        scores = [
            product["popularity_score"]
            for product in products
        ]

        assert scores == sorted(scores, reverse=True)

        # Verify response fields
        required_fields = {
            "item_id",
            "category_id",
            "parent_category_id",
            "view_count",
            "cart_count",
            "purchase_count",
            "unique_users",
            "popularity_score"
        }

        assert required_fields.issubset(products[0].keys())

        # Verify popularity calculation
        for product in products:
            expected_score = (
                product["view_count"]
                + 3 * product["cart_count"]
                + 5 * product["purchase_count"]
            )

            assert product["popularity_score"] == expected_score


def test_retailrocket_popular_invalid_limit():

    with TestClient(app) as client:

        response_zero = client.get(
            "/recommendations/retailrocket/popular",
            params={"limit": 0}
        )

        response_excessive = client.get(
            "/recommendations/retailrocket/popular",
            params={"limit": 100}
        )

        assert response_zero.status_code == 422
        assert response_excessive.status_code == 422