
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz

ARTIFACT_DIR = Path("/app/models/artifacts")

CONTENT_MATRIX_FILE = (
    ARTIFACT_DIR / "historical_tfidf_content_product_matrix.npz"
)
CONTENT_IDS_FILE = ARTIFACT_DIR / "historical_content_product_ids.npy"

TRAIN_MATRIX_FILE = ARTIFACT_DIR / "als_train_matrix.npz"
TEST_MATRIX_FILE = ARTIFACT_DIR / "als_test_matrix.npz"
TRAIN_ITEM_IDS_FILE = ARTIFACT_DIR / "als_train_item_ids.npy"


def main():
    print("TF-IDF CONTENT DIAGNOSTICS")
    print("=" * 45)

    print("\n1. Loading data...")

    content = load_npz(CONTENT_MATRIX_FILE).tocsr()
    train = load_npz(TRAIN_MATRIX_FILE).tocsr()
    test = load_npz(TEST_MATRIX_FILE).tocsr()

    content_ids = np.load(CONTENT_IDS_FILE)
    train_item_ids = np.load(TRAIN_ITEM_IDS_FILE)

    print("Content matrix:", content.shape)
    print("Training matrix:", train.shape)
    print("Testing matrix:", test.shape)

    print("\n2. Aligning product IDs...")

    common_ids, train_cols, content_rows = np.intersect1d(
        train_item_ids,
        content_ids,
        return_indices=True
    )

    train_to_content = np.full(
        train.shape[1], -1, dtype=np.int32
    )
    train_to_content[train_cols] = content_rows

    content_has_features = (
        np.diff(content.indptr) > 0
    )

    print("Products shared:", len(common_ids))
    print("Products with TF-IDF features:", int(content_has_features.sum()))

    print("\n3. Checking test products...")

    evaluation_users = np.flatnonzero(
        np.diff(test.indptr) > 0
    )

    total_test_products = 0
    test_products_with_content = 0
    users_with_relevant_content = 0
    users_without_relevant_content = 0

    profile_users = 0
    total_historical_products = 0
    total_historical_products_with_content = 0

    for user_id in evaluation_users:

        # Test-period products
        test_indices = test.indices[
            test.indptr[user_id]:test.indptr[user_id + 1]
        ]

        mapped_test = train_to_content[test_indices]
        valid_test = mapped_test >= 0
        mapped_test = mapped_test[valid_test]

        has_content = content_has_features[mapped_test]

        total_test_products += len(test_indices)
        test_products_with_content += int(has_content.sum())

        if has_content.any():
            users_with_relevant_content += 1
        else:
            users_without_relevant_content += 1

        # Historical products used to build visitor profiles
        train_indices = train.indices[
            train.indptr[user_id]:train.indptr[user_id + 1]
        ]

        mapped_train = train_to_content[train_indices]
        valid_train = mapped_train >= 0
        mapped_train = mapped_train[valid_train]

        historical_with_content = int(
            content_has_features[mapped_train].sum()
        )

        total_historical_products += len(train_indices)
        total_historical_products_with_content += historical_with_content

        if historical_with_content > 0:
            profile_users += 1

    print("\n4. DIAGNOSTIC RESULTS")
    print("=" * 45)

    print("Evaluation visitors:", len(evaluation_users))

    print("Total test interactions:", total_test_products)

    print(
        "Test interactions with content:",
        test_products_with_content
    )

    print(
        "Test interactions without content:",
        total_test_products - test_products_with_content
    )

    coverage = (
        test_products_with_content / total_test_products
        if total_test_products else 0
    )

    print("Test content availability:", coverage)

    print(
        "Visitors with relevant products having content:",
        users_with_relevant_content
    )

    print(
        "Visitors without relevant products having content:",
        users_without_relevant_content
    )

    print(
        "Visitors with historical content profiles:",
        profile_users
    )

    print(
        "Historical interactions:",
        total_historical_products
    )

    print(
        "Historical interactions with content:",
        total_historical_products_with_content
    )

    print("\nDIAGNOSTICS COMPLETED")


if __name__ == "__main__":
    main()
