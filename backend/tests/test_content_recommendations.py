
from fastapi.testclient import TestClient

from app.main import app


def test_similar_products():

    with TestClient(app) as client:

        response = client.get(
            "/recommendations/similar/179629",
            params={"limit": 5}
        )

        assert response.status_code == 200

        results = response.json()

        assert isinstance(results, list)
        assert len(results) <= 5

        if results:
            assert all(
                item["item_id"] != 179629
                for item in results
            )

            scores = [
                item["similarity_score"]
                for item in results
            ]

            assert scores == sorted(
                scores,
                reverse=True
            )


def test_unknown_product_similarity():

    with TestClient(app) as client:

        response = client.get(
            "/recommendations/similar/999999999"
        )

        assert response.status_code == 404
