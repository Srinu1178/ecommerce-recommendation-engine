
import numpy as np
from scipy.sparse import load_npz

ARTIFACTS = "/app/models/artifacts"

print("LOADING MATRICES")

content = load_npz(
    f"{ARTIFACTS}/historical_content_product_matrix.npz"
).tocsr()

train = load_npz(
    f"{ARTIFACTS}/als_train_matrix.npz"
).tocsr()

test = load_npz(
    f"{ARTIFACTS}/als_test_matrix.npz"
).tocsr()

content_ids = np.load(
    f"{ARTIFACTS}/historical_content_product_ids.npy"
)

train_ids = np.load(
    f"{ARTIFACTS}/als_train_item_ids.npy"
)

# Align training product IDs with content product IDs.
common_ids, train_idx, content_idx = np.intersect1d(
    train_ids,
    content_ids,
    return_indices=True
)

train_to_content = np.full(
    len(train_ids), -1, dtype=np.int64
)

train_to_content[train_idx] = content_idx

print("Content products:", len(content_ids))
print("Training products:", len(train_ids))
print("Common products:", len(common_ids))

users_checked = 0

for user in range(test.shape[0]):

    relevant_train_cols = test.getrow(user).indices

    relevant_content_rows = train_to_content[
        relevant_train_cols
    ]

    relevant_content_rows = relevant_content_rows[
        relevant_content_rows >= 0
    ]

    if len(relevant_content_rows) == 0:
        continue

    history = train.getrow(user)

    if history.nnz == 0:
        continue

    # Construct historical user profile.
    user_history = history[:, train_idx]

    user_profile = (
        user_history @ content[content_idx]
    ).tocsr()

    profile_norm = np.sqrt(
        user_profile.multiply(user_profile).sum()
    )

    if profile_norm == 0:
        continue

    user_profile = user_profile / profile_norm

    # Calculate similarity with all products.
    scores = (
        content @ user_profile.T
    ).toarray().ravel()

    # Exclude previously seen products.
    seen_cols = history.indices

    seen_rows = train_to_content[seen_cols]

    seen_rows = seen_rows[seen_rows >= 0]

    scores[seen_rows] = -1

    top_indices = np.argsort(scores)[-10:][::-1]

    print("\n" + "=" * 55)
    print("USER ROW:", user)
    print("Historical interactions:", history.nnz)
    print("Future relevant products:", len(relevant_content_rows))
    print("Profile non-zero features:", user_profile.nnz)

    print("\nTOP 10 RECOMMENDATIONS")

    for idx in top_indices:

        print(
            "Product:", int(content_ids[idx]),
            "Score:", round(float(scores[idx]), 6),
            "Features:", content[idx].nnz
        )

    print("\nFUTURE RELEVANT PRODUCTS")

    hits = 0

    for idx in relevant_content_rows:

        score = float(scores[idx])

        rank = 1 + int(np.sum(scores > score))

        shared_features = (
            content[idx].multiply(user_profile)
        ).count_nonzero()

        print(
            "Product:", int(content_ids[idx]),
            "Score:", round(score, 6),
            "Rank:", rank,
            "Features:", content[idx].nnz,
            "Shared profile features:", shared_features
        )

        if rank <= 10:
            hits += 1

    print("Relevant products in top 10:", hits)

    users_checked += 1

    if users_checked == 5:
        break

print("\nDIAGNOSTIC COMPLETED")
print("Users checked:", users_checked)
