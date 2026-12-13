
import json
from pathlib import Path

from scipy.sparse import csr_matrix, save_npz

from app.db.database import SessionLocal
from app.services.interaction_service import get_interaction_scores


def build_user_item_matrix():

    # Open database session
    db = SessionLocal()

    try:
        # Retrieve aggregated scores for all users
        interactions = get_interaction_scores(
            db=db,
            user_id=None
        )
    finally:
        db.close()

    if not interactions:
        raise SystemExit(
            "No interaction data found. Record customer events first."
        )

    # Get unique user and product IDs
    user_ids = sorted({
        row["user_id"] for row in interactions
    })

    product_ids = sorted({
        row["product_id"] for row in interactions
    })

    # Convert actual IDs into matrix positions
    user_to_index = {
        user_id: index
        for index, user_id in enumerate(user_ids)
    }

    product_to_index = {
        product_id: index
        for index, product_id in enumerate(product_ids)
    }

    # Prepare sparse matrix coordinates and values
    row_indices = [
        user_to_index[row["user_id"]]
        for row in interactions
    ]

    column_indices = [
        product_to_index[row["product_id"]]
        for row in interactions
    ]

    scores = [
        row["interaction_score"]
        for row in interactions
    ]

    # Create User-Item sparse matrix
    matrix = csr_matrix(
        (scores, (row_indices, column_indices)),
        shape=(len(user_ids), len(product_ids)),
        dtype="float32"
    )

    # Save model input artifacts
    output_dir = Path("/app/models/artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)

    save_npz(
        output_dir / "user_item_matrix.npz",
        matrix
    )

    metadata = {
        "user_id_to_index": {
            str(key): value
            for key, value in user_to_index.items()
        },
        "product_id_to_index": {
            str(key): value
            for key, value in product_to_index.items()
        },
        "matrix_shape": list(matrix.shape),
        "number_of_interactions": len(interactions)
    }

    with open(
        output_dir / "matrix_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("User-Item matrix created successfully!")
    print("Matrix shape:", matrix.shape)
    print("Users:", len(user_ids))
    print("Products:", len(product_ids))
    print("Non-zero interactions:", matrix.nnz)
    print("Output:", output_dir)


if __name__ == "__main__":
    build_user_item_matrix()
