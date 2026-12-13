from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.retailrocket import (
    RetailRocketProduct,
    RetailRocketCategory,
    RetailRocketInteraction
)


def get_retailrocket_popular_products(
    db: Session,
    limit: int = 10
):
    views = func.sum(
        RetailRocketInteraction.view_count
    )

    carts = func.sum(
        RetailRocketInteraction.cart_count
    )

    purchases = func.sum(
        RetailRocketInteraction.purchase_count
    )

    unique_users = func.count(
        func.distinct(RetailRocketInteraction.visitor_id)
    )

    popularity_score = (
        views + (3 * carts) + (5 * purchases)
    )

    rows = (
        db.query(
            RetailRocketProduct.item_id,
            RetailRocketProduct.category_id,
            RetailRocketCategory.parent_id,
            views.label("view_count"),
            carts.label("cart_count"),
            purchases.label("purchase_count"),
            unique_users.label("unique_users"),
            popularity_score.label("popularity_score")
        )
        .join(
            RetailRocketInteraction,
            RetailRocketInteraction.item_id
            == RetailRocketProduct.item_id
        )
        .outerjoin(
            RetailRocketCategory,
            RetailRocketProduct.category_id
            == RetailRocketCategory.category_id
        )
        .group_by(
            RetailRocketProduct.item_id,
            RetailRocketProduct.category_id,
            RetailRocketCategory.parent_id
        )
        .order_by(
            popularity_score.desc(),
            purchases.desc(),
            unique_users.desc(),
            RetailRocketProduct.item_id.asc()
        )
        .limit(limit)
        .all()
    )

    return [
        {
            "item_id": row.item_id,
            "category_id": row.category_id,
            "parent_category_id": row.parent_id,
            "view_count": int(row.view_count or 0),
            "cart_count": int(row.cart_count or 0),
            "purchase_count": int(row.purchase_count or 0),
            "unique_users": int(row.unique_users or 0),
            "popularity_score": int(row.popularity_score or 0)
        }
        for row in rows
    ]
