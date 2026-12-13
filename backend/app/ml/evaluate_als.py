
import json
import math
from pathlib import Path

import numpy as np

from scipy.sparse import load_npz
from implicit.cpu.als import AlternatingLeastSquares


ARTIFACT_DIR = Path("/app/models/artifacts")

MODEL_FILE = ARTIFACT_DIR / "als_chrono_model.npz"

TRAIN_FILE = ARTIFACT_DIR / "als_train_matrix.npz"
TEST_FILE = ARTIFACT_DIR / "als_test_matrix.npz"

VISITOR_FILE = ARTIFACT_DIR / "als_train_visitor_ids.npy"
ITEM_FILE = ARTIFACT_DIR / "als_train_item_ids.npy"

REPORT_FILE = ARTIFACT_DIR / "als_evaluation_results.json"

K = 10
BATCH_SIZE = 32


def main():

    required_files = [
        MODEL_FILE,
        TRAIN_FILE,
        TEST_FILE,
        VISITOR_FILE,
        ITEM_FILE
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file missing: {path}"
            )

    print("LOADING ALS MODEL AND EVALUATION DATA")

    model = AlternatingLeastSquares.load(str(MODEL_FILE))

    train = load_npz(TRAIN_FILE).tocsr()
    test = load_npz(TEST_FILE).tocsr()

    visitor_ids = np.load(
        VISITOR_FILE,
        allow_pickle=False
    )

    item_ids = np.load(
        ITEM_FILE,
        allow_pickle=False
    )

    # Validate mappings
    if train.shape != test.shape:
        raise ValueError("Train/test matrix dimensions differ")

    if train.shape != (len(visitor_ids), len(item_ids)):
        raise ValueError("ID mapping dimensions do not match")

    if model.user_factors.shape[0] != len(visitor_ids):
        raise ValueError("ALS user factor mapping mismatch")

    if model.item_factors.shape[0] != len(item_ids):
        raise ValueError("ALS item factor mapping mismatch")

    if test.nnz == 0:
        raise ValueError("Test matrix has no eligible interactions")

    # Find visitors with at least one eligible test interaction
    evaluation_users = np.flatnonzero(
        np.diff(test.indptr) > 0
    ).astype(np.int32)

    if len(evaluation_users) == 0:
        raise ValueError("No eligible evaluation visitors")

    print("\nEVALUATION DATA")
    print("Visitors:", f"{len(evaluation_users):,}")
    print("Products:", f"{len(item_ids):,}")
    print("Training interactions:", f"{train.nnz:,}")
    print("Testing interactions:", f"{test.nnz:,}")
    print("K:", K)

    # Metric accumulators
    precision_total = 0.0
    recall_total = 0.0
    map_total = 0.0
    ndcg_total = 0.0

    recommended_items = set()
    evaluated_count = 0

    # Evaluate in small batches to limit RAM consumption
    total_users = len(evaluation_users)

    print("\nGENERATING RECOMMENDATIONS")

    for start in range(0, total_users, BATCH_SIZE):

        user_batch = evaluation_users[
            start:start + BATCH_SIZE
        ]

        recommendations, scores = model.recommend(
            user_batch,
            train[user_batch],
            N=K,
            filter_already_liked_items=True
        )

        for position, user_index in enumerate(user_batch):

            start_idx = test.indptr[user_index]
            end_idx = test.indptr[user_index + 1]

            relevant_items = set(
                test.indices[start_idx:end_idx].tolist()
            )

            if not relevant_items:
                continue

            predicted_items = [
                int(item)
                for item in recommendations[position]
                if item >= 0
            ]

            recommended_items.update(predicted_items)

            # Binary relevance: 1 if held-out item was recommended
            hits = [
                item in relevant_items
                for item in predicted_items
            ]

            hit_count = sum(hits)

            # Precision@K
            precision_total += hit_count / K

            # Recall@K
            recall_total += (
                hit_count / len(relevant_items)
            )

            # Average Precision@K
            relevant_hits = 0
            average_precision_sum = 0.0

            # DCG@K
            dcg = 0.0

            for rank, is_relevant in enumerate(
                hits,
                start=1
            ):

                if is_relevant:
                    relevant_hits += 1

                    average_precision_sum += (
                        relevant_hits / rank
                    )

                    dcg += 1 / math.log2(rank + 1)

            ap_denominator = min(
                K,
                len(relevant_items)
            )

            map_total += (
                average_precision_sum / ap_denominator
            )

            # Ideal DCG@K
            ideal_hits = min(
                K,
                len(relevant_items)
            )

            idcg = sum(
                1 / math.log2(rank + 1)
                for rank in range(1, ideal_hits + 1)
            )

            ndcg_total += dcg / idcg

            evaluated_count += 1

        processed = min(
            start + len(user_batch),
            total_users
        )

        if processed % (BATCH_SIZE * 25) == 0 or processed == total_users:
            print(
                f"Evaluated {processed:,} / {total_users:,} visitors"
            )

    # Calculate macro-average metrics
    results = {
        "algorithm": "ALS Collaborative Filtering",
        "evaluation": "Chronological holdout",
        "k": K,
        "evaluation_visitors": evaluated_count,
        "training_interactions": int(train.nnz),
        "testing_interactions": int(test.nnz),
        "precision_at_10": precision_total / evaluated_count,
        "recall_at_10": recall_total / evaluated_count,
        "map_at_10": map_total / evaluated_count,
        "ndcg_at_10": ndcg_total / evaluated_count,
        "unique_recommended_products": len(recommended_items),
        "catalog_coverage": (
            len(recommended_items) / len(item_ids)
        )
    }

    # Save evaluation report
    temp_report = REPORT_FILE.with_suffix(".tmp.json")

    with open(temp_report, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    temp_report.replace(REPORT_FILE)

    print("\nALS EVALUATION RESULTS")
    print("=" * 45)

    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nREPORT SAVED:", REPORT_FILE)


if __name__ == "__main__":
    main()
