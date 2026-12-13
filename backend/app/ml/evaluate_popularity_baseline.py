
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

ARTIFACT_DIR = Path("/app/models/artifacts")

TRAIN_FILE = ARTIFACT_DIR / "als_train_matrix.npz"
TEST_FILE = ARTIFACT_DIR / "als_test_matrix.npz"
ITEM_FILE = ARTIFACT_DIR / "als_train_item_ids.npy"

REPORT_FILE = ARTIFACT_DIR / "popularity_baseline_results.json"

K = 10


def main():
    print("LOADING TRAINING AND TEST DATA")

    train = load_npz(TRAIN_FILE).tocsr()
    test = load_npz(TEST_FILE).tocsr()
    item_ids = np.load(ITEM_FILE, allow_pickle=False)

    if train.shape != test.shape:
        raise ValueError("Training and testing matrix shapes do not match.")

    if train.shape[1] != len(item_ids):
        raise ValueError("Item ID count does not match matrix columns.")

    # Calculate product popularity using training confidence.
    popularity = np.asarray(train.sum(axis=0)).ravel()

    # Most popular products first.
    popularity_order = np.argsort(-popularity, kind="stable")

    evaluation_users = np.flatnonzero(
        np.diff(test.indptr) > 0
    )

    precision_total = 0.0
    recall_total = 0.0
    map_total = 0.0
    ndcg_total = 0.0

    recommended_items = set()

    print(f"Visitors: {len(evaluation_users)}")
    print(f"Products: {len(item_ids)}")
    print(f"Generating top {K} recommendations...")

    for count, user_id in enumerate(evaluation_users, start=1):

        # Products already interacted with during training.
        seen = set(
            train.indices[
                train.indptr[user_id]:train.indptr[user_id + 1]
            ]
        )

        # Find the most popular products not already seen.
        recommendations = []

        for item_id in popularity_order:
            if item_id not in seen:
                recommendations.append(int(item_id))

            if len(recommendations) == K:
                break

        relevant = set(
            test.indices[
                test.indptr[user_id]:test.indptr[user_id + 1]
            ]
        )

        hits = 0
        precision_sum = 0.0
        dcg = 0.0

        for rank, item_id in enumerate(recommendations, start=1):
            if item_id in relevant:
                hits += 1
                precision_sum += hits / rank
                dcg += 1.0 / np.log2(rank + 1)

        relevant_count = len(relevant)

        precision_total += hits / K
        recall_total += hits / relevant_count

        map_total += precision_sum / min(K, relevant_count)

        ideal_hits = min(K, relevant_count)
        ideal_dcg = sum(
            1.0 / np.log2(rank + 1)
            for rank in range(1, ideal_hits + 1)
        )

        ndcg_total += dcg / ideal_dcg if ideal_dcg else 0.0

        recommended_items.update(recommendations)

        if count % 2000 == 0:
            print(f"Evaluated {count} / {len(evaluation_users)}")

    total_users = len(evaluation_users)

    results = {
        "algorithm": "Global Popularity Baseline",
        "evaluation": "Chronological holdout",
        "k": K,
        "evaluation_visitors": total_users,
        "precision_at_10": precision_total / total_users,
        "recall_at_10": recall_total / total_users,
        "map_at_10": map_total / total_users,
        "ndcg_at_10": ndcg_total / total_users,
        "unique_recommended_products": len(recommended_items),
        "catalog_coverage": len(recommended_items) / len(item_ids),
    }

    REPORT_FILE.write_text(json.dumps(results, indent=4))

    print("\nPOPULARITY BASELINE RESULTS")
    print("=" * 45)

    for key, value in results.items():
        print(f"{key}: {value}")

    print(f"\nREPORT SAVED: {REPORT_FILE}")


if __name__ == "__main__":
    main()
