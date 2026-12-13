
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from implicit.cpu.als import AlternatingLeastSquares


ARTIFACT_DIR = Path("/app/models/artifacts")

MODEL_FILE = ARTIFACT_DIR / "als_validation_model.npz"

TRAIN_FILE = ARTIFACT_DIR / "als_validation_train_matrix.npz"
VALIDATION_FILE = ARTIFACT_DIR / "als_validation_matrix.npz"

VISITOR_FILE = ARTIFACT_DIR / "als_validation_visitor_ids.npy"
ITEM_FILE = ARTIFACT_DIR / "als_validation_item_ids.npy"

REPORT_FILE = ARTIFACT_DIR / "als_validation_evaluation_results.json"

K = 10
BATCH_SIZE = 32


def main():

    required_files = [
        MODEL_FILE,
        TRAIN_FILE,
        VALIDATION_FILE,
        VISITOR_FILE,
        ITEM_FILE
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(path)

    print("LOADING VALIDATION ALS MODEL AND DATA")

    model = AlternatingLeastSquares.load(str(MODEL_FILE))

    train = load_npz(TRAIN_FILE).tocsr()
    validation = load_npz(VALIDATION_FILE).tocsr()

    visitor_ids = np.load(VISITOR_FILE, allow_pickle=False)
    item_ids = np.load(ITEM_FILE, allow_pickle=False)

    if train.shape != validation.shape:
        raise ValueError("Train/validation dimensions differ")

    if train.shape != (len(visitor_ids), len(item_ids)):
        raise ValueError("ID mapping dimensions mismatch")

    if model.user_factors.shape[0] != len(visitor_ids):
        raise ValueError("ALS user factor mapping mismatch")

    if model.item_factors.shape[0] != len(item_ids):
        raise ValueError("ALS item factor mapping mismatch")

    if validation.nnz == 0:
        raise ValueError("Validation matrix is empty")

    evaluation_users = np.flatnonzero(
        np.diff(validation.indptr) > 0
    ).astype(np.int32)

    if len(evaluation_users) == 0:
        raise ValueError("No eligible validation visitors")

    print("\nVALIDATION DATA")
    print("Visitors:", f"{len(evaluation_users):,}")
    print("Products:", f"{len(item_ids):,}")
    print("Training interactions:", f"{train.nnz:,}")
    print("Validation interactions:", f"{validation.nnz:,}")
    print("K:", K)

    precision_total = 0.0
    recall_total = 0.0
    map_total = 0.0
    ndcg_total = 0.0

    recommended_items = set()
    evaluated_count = 0

    total_users = len(evaluation_users)

    print("\nGENERATING VALIDATION RECOMMENDATIONS")

    for start in range(0, total_users, BATCH_SIZE):

        user_batch = evaluation_users[start:start + BATCH_SIZE]

        recommendations, scores = model.recommend(
            user_batch,
            train[user_batch],
            N=K,
            filter_already_liked_items=True
        )

        for position, user_index in enumerate(user_batch):

            row_start = validation.indptr[user_index]
            row_end = validation.indptr[user_index + 1]

            relevant_items = set(
                validation.indices[row_start:row_end].tolist()
            )

            if not relevant_items:
                continue

            predicted_items = [
                int(item)
                for item in recommendations[position]
                if item >= 0
            ]

            recommended_items.update(predicted_items)

            hits = [
                item in relevant_items
                for item in predicted_items
            ]

            hit_count = sum(hits)

            precision_total += hit_count / K
            recall_total += hit_count / len(relevant_items)

            relevant_hits = 0
            average_precision_sum = 0.0
            dcg = 0.0

            for rank, is_relevant in enumerate(hits, start=1):

                if is_relevant:
                    relevant_hits += 1
                    average_precision_sum += relevant_hits / rank
                    dcg += 1 / math.log2(rank + 1)

            ap_denominator = min(K, len(relevant_items))
            map_total += average_precision_sum / ap_denominator

            ideal_hits = min(K, len(relevant_items))

            idcg = sum(
                1 / math.log2(rank + 1)
                for rank in range(1, ideal_hits + 1)
            )

            ndcg_total += dcg / idcg
            evaluated_count += 1

        processed = min(start + len(user_batch), total_users)

        if processed % (BATCH_SIZE * 25) == 0 or processed == total_users:
            print(f"Evaluated {processed:,} / {total_users:,} visitors")

    results = {
        "algorithm": "ALS Collaborative Filtering",
        "evaluation": "Chronological validation",
        "k": K,
        "evaluation_visitors": evaluated_count,
        "training_interactions": int(train.nnz),
        "validation_interactions": int(validation.nnz),
        "precision_at_10": precision_total / evaluated_count,
        "recall_at_10": recall_total / evaluated_count,
        "map_at_10": map_total / evaluated_count,
        "ndcg_at_10": ndcg_total / evaluated_count,
        "unique_recommended_products": len(recommended_items),
        "catalog_coverage": len(recommended_items) / len(item_ids)
    }

    temp_report = REPORT_FILE.with_suffix(".tmp.json")

    with open(temp_report, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    temp_report.replace(REPORT_FILE)

    print("\nALS VALIDATION RESULTS")
    print("=" * 45)

    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nREPORT SAVED:", REPORT_FILE)


if __name__ == "__main__":
    main()
