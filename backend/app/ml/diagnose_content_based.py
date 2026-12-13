
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz


ARTIFACT_DIR = Path("/app/models/artifacts")

CONTENT_FILE = ARTIFACT_DIR / "historical_content_product_matrix.npz"
CONTENT_IDS_FILE = ARTIFACT_DIR / "historical_content_product_ids.npy"

TRAIN_FILE = ARTIFACT_DIR / "als_train_matrix.npz"
TEST_FILE = ARTIFACT_DIR / "als_test_matrix.npz"
TRAIN_IDS_FILE = ARTIFACT_DIR / "als_train_item_ids.npy"

K = 10


def main():

    print("LOADING DATA")

    content = load_npz(CONTENT_FILE).tocsr()
    train = load_npz(TRAIN_FILE).tocsr()
    test = load_npz(TEST_FILE).tocsr()

    content_ids = np.load(CONTENT_IDS_FILE, allow_pickle=False)
    train_ids = np.load(TRAIN_IDS_FILE, allow_pickle=False)

    # Match product IDs between both datasets.
    common_ids, train_cols, content_rows = np.intersect1d(
        train_ids,
        content_ids,
        return_indices=True
    )

    aligned_content = content[content_rows].tocsr()

    train_to_content = np.full(
        train.shape[1], -1, dtype=np.int32
    )

    train_to_content[train_cols] = np.arange(
        len(train_cols), dtype=np.int32
    )

    print("\nPRODUCT ALIGNMENT")
    print("Training products:", len(train_ids))
    print("Content products:", len(content_ids))
    print("Common products:", len(common_ids))

    # Check how many test interactions have content features.
    total_test_items = 0
    covered_test_items = 0

    for user_id in range(test.shape[0]):

        start = test.indptr[user_id]
        end = test.indptr[user_id + 1]

        test_indices = test.indices[start:end]

        mapped = train_to_content[test_indices]

        total_test_items += len(test_indices)
        covered_test_items += int(np.sum(mapped >= 0))

    print("\nTEST PRODUCT FEATURE COVERAGE")
    print("Total test interactions:", total_test_items)
    print("Test interactions with content:", covered_test_items)

    print(
        "Coverage percentage:",
        round(covered_test_items / total_test_items * 100, 2),
        "%"
    )

    # Select users whose future products have content features.
    evaluation_users = np.flatnonzero(
        np.diff(test.indptr) > 0
    )

    inspected = 0

    print("\nSAMPLE USER RECOMMENDATIONS")

    for user_id in evaluation_users:

        test_start = test.indptr[user_id]
        test_end = test.indptr[user_id + 1]

        relevant_train_indices = test.indices[
            test_start:test_end
        ]

        relevant_content_indices = train_to_content[
            relevant_train_indices
        ]

        relevant_content_indices = relevant_content_indices[
            relevant_content_indices >= 0
        ]

        if len(relevant_content_indices) == 0:
            continue

        # Build one user's historical product profile.
        user_history = train[user_id:user_id + 1, train_cols]

        profile = user_history @ aligned_content

        if profile.nnz == 0:
            continue

        # Calculate product similarities.
        scores = (content @ profile.T).toarray().ravel()

        # Exclude previously seen products.
        seen_train = train.indices[
            train.indptr[user_id]:train.indptr[user_id + 1]
        ]

        seen_content = train_to_content[seen_train]
        seen_content = seen_content[seen_content >= 0]

        scores[seen_content] = -1

        candidates = np.flatnonzero(scores > 0)

        if len(candidates) == 0:
            continue

        n = min(K, len(candidates))

        selected = np.argpartition(
            scores[candidates], -n
        )[-n:]

        top_indices = candidates[selected]

        top_indices = top_indices[
            np.argsort(scores[top_indices])[::-1]
        ]

        recommended_ids = content_ids[top_indices]
        relevant_ids = content_ids[relevant_content_indices]

        hits = len(
            set(recommended_ids.tolist())
            & set(relevant_ids.tolist())
        )

        print("\nVisitor matrix row:", int(user_id))
        print("Historical interactions:", int(user_history.nnz))
        print("Future relevant products:", len(relevant_ids))
        print("Top recommendations:", recommended_ids.tolist())
        print("Recommendation scores:", scores[top_indices].round(4).tolist())
        print("Relevant products with content:", relevant_ids.tolist())
        print("Hits:", hits)

        inspected += 1

        if inspected >= 5:
            break

    print("\nDIAGNOSTIC COMPLETED")
    print("Users inspected:", inspected)


if __name__ == "__main__":
    main()
