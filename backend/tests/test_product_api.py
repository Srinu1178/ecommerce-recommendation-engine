
from uuid import uuid4

from fastapi.testclient import TestClient
from app.main import app


def test_product_crud_flow():

    with TestClient(app) as client:

        # Generate a unique product name
        product_name = f"Pytest Product {uuid4().hex[:8]}"

        # 1. CREATE PRODUCT
        create_response = client.post(
            "/products/",
            json={
                "name": product_name,
                "description": "Testing product",
                "price": 1000,
                "category": "Testing"
            }
        )

        assert create_response.status_code == 201, create_response.text

        product = create_response.json()
        product_id = product["id"]

        try:
            # 2. READ SINGLE PRODUCT
            get_response = client.get(
                f"/products/{product_id}"
            )

            assert get_response.status_code == 200
            assert get_response.json()["name"] == product_name

            # 3. SEARCH PRODUCTS
            search_response = client.get(
                "/products/",
                params={"search": product_name}
            )

            assert search_response.status_code == 200
            assert any(
                p["id"] == product_id
                for p in search_response.json()
            )

            # 4. PUT - FULL UPDATE
            put_response = client.put(
                f"/products/{product_id}",
                json={
                    "name": product_name,
                    "description": "Updated description",
                    "price": 2000,
                    "category": "Testing"
                }
            )

            assert put_response.status_code == 200
            assert put_response.json()["price"] == 2000

            # 5. PATCH - PARTIAL UPDATE
            patch_response = client.patch(
                f"/products/{product_id}",
                json={"price": 3000}
            )

            assert patch_response.status_code == 200
            assert patch_response.json()["price"] == 3000
            assert patch_response.json()["name"] == product_name

            # 6. DELETE PRODUCT
            delete_response = client.delete(
                f"/products/{product_id}"
            )

            assert delete_response.status_code == 200

            # 7. VERIFY DELETION
            missing_response = client.get(
                f"/products/{product_id}"
            )

            assert missing_response.status_code == 404

        finally:
            # Clean up if a previous assertion fails
            client.delete(f"/products/{product_id}")
