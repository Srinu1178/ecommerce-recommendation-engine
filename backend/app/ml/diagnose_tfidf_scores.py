
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits

ARTIFACT_DIR = Path("/app/models/artifacts")

CONTENT_MATRIX_FILE = ARTIFACT_DIR / "historical_tfidf_content_product_matrix.npz"
CONTENT_IDS_FILE = ARTIFACT_DIR / "historical_content_product_ids.npy"
TRAIN_MATRIX_FILE = ARTIFACT_DIR / "als_train_matrix.npz"
TEST_MATRIX_FILE = ARTIFACT_DIR / "als_test_matrix.npz"
TRAIN_ITEM_IDS_FILE = ARTIFACT_DIR / "als_train_item_ids.npy"

BATCH_SIZE = 4


def main():
    print("TF-IDF SCORE AND RANK DIAGNOSTICS")
    print("=" * 50)

    content = load_npz(CONTENT_MATRIX_FILE).tocsr()
    train = load_npz(TRAIN_MATRIX_FILE).tocsr()
    test = load_npz(TEST_MATRIX_FILE).tocsr()

    content_ids = np.load(CONTENT_IDS_FILE)
    train_item_ids = np.load(TRAIN_ITEM_IDS_FILE)

    print("Content matrix:", content.shape)
    print("Training matrix:", train.shape)
    print("Testing matrix:", test.shape)

    # Align training products with content products.
    common_ids, train_cols, content_rows = np.intersect1d(
        train_item_ids,
        content_ids,
        return_indices=True
    )

    aligned_content = content[content_rows].tocsr()

    train_to_content = np.full(
        train.shape[1], -1, dtype=np.int32
    )
    train_to_content[train_cols] = content_rows

    evaluation_users = np.flatnonzero(
        np.diff(test.indptr) > 0
    )

    # Diagnostic counters.
    total_relevant = 0
    relevant_with_positive_score = 0
    relevant_without_positive_score = 0

    relevant_top10 = 0
    relevant_top50 = 0
    relevant_top100 = 0
    relevant_beyond100 = 0

    total_users_with_profile = 0
    total_positive_candidates = 0
    users_with_positive_candidates = 0

    all_relevant_ranks = []

    print("\nEvaluating visitors...")

    with threadpool_limits(limits=1, user_api="blas"):

        for start in range(0, len(evaluation_users), BATCH_SIZE):

            batch_users = evaluation_users[
                start:start + BATCH_SIZE
            ]

            # Build historical visitor profiles.
            user_profiles = (
                train[batch_users][:, train_cols]
                @ aligned_content
            ).tocsr()

            score_matrix = (
                content @ user_profiles.T
            ).toarray()

            for batch_index, user_id in enumerate(batch_users):

                scores = score_matrix[:, batch_index]

                # Exclude products already seen in training.
                seen = train.indices[
                    train.indptr[user_id]:
                    train.indptr[user_id + 1]
                ]

                seen_content = train_to_content[seen]
                seen_content = seen_content[seen_content >= 0]

                scores[seen_content] = -1.0

                positive_count = int(np.count_nonzero(scores > 0))
                total_positive_candidates += positive_count

                if positive_count > 0:
                    users_with_positive_candidates += 1

                # Get relevant test products.
                test_indices = test.indices[
                    test.indptr[user_id]:
                    test.indptr[user_id + 1]
                ]

                relevant = train_to_content[test_indices]
                relevant = relevant[relevant >= 0]

                if len(relevant) > 0:
                    total_users_with_profile += 1

                for item_index in relevant:

                    total_relevant += 1
                    target_score = scores[item_index]

                    if target_score <= 0:
                        relevant_without_positive_score += 1
                        continue

                    relevant_with_positive_score += 1

                    # Rank among positive-scoring candidates.
                    rank = 1 + int(
                        np.count_nonzero(scores > target_score)
                    )

                    all_relevant_ranks.append(rank)

                    if rank <= 10:
                        relevant_top10 += 1
                    elif rank <= 50:
                        relevant_top50 += 1
                    elif rank <= 100:
                        relevant_top100 += 1
                    else:
                        relevant_beyond100 += 1

            del score_matrix
            del user_profiles

            completed = min(
                start + BATCH_SIZE,
                len(evaluation_users)
            )

            print(
                f"Processed {completed:,} / "
                f"{len(evaluation_users):,} visitors"
            )

    print("\nFINAL DIAGNOSTIC RESULTS")
    print("=" * 50)

    print("Evaluation visitors:", len(evaluation_users))
    print("Relevant products with content:", total_relevant)

    print(
        "Relevant products with positive scores:",
        relevant_with_positive_score
    )

    print(
        "Relevant products with zero scores:",
        relevant_without_positive_score
    )

    print("Relevant products ranked in top 10:", relevant_top10)
    print("Relevant products ranked 11-50:", relevant_top50)
    print("Relevant products ranked 51-100:", relevant_top100)
    print("Relevant products ranked below 100:", relevant_beyond100)

    print(
        "Average positive candidates per visitor:",
        total_positive_candidates / len(evaluation_users)
    )

    print(
        "Visitors with positive candidates:",
        users_with_positive_candidates
    )

    if all_relevant_ranks:
        print(
            "Average rank of relevant products with positive scores:",
            round(float(np.mean(all_relevant_ranks)), 2)
        )

        print(
            "Median rank of relevant products with positive scores:",
            float(np.median(all_relevant_ranks))
        )

    print("\nDIAGNOSTICS COMPLETED")


if __name__ == "__main__":
    main()
