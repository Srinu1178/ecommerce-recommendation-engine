from sqlalchemy.orm import Session
from sqlalchemy import select

from app.db.retailrocket import (
    RetailRocketProduct,
    RetailRocketCategory
)


def get_retailrocket_product(
    db: Session,
    item_id: int
):
    result = (
        db.query(
            RetailRocketProduct.item_id,
            RetailRocketProduct.category_id,
            RetailRocketCategory.parent_id,
            RetailRocketProduct.has_events,
            RetailRocketProduct.has_als,
            RetailRocketProduct.has_content
        )
        .outerjoin(
            RetailRocketCategory,
            RetailRocketProduct.category_id
            == RetailRocketCategory.category_id
        )
        .filter(
            RetailRocketProduct.item_id == item_id
        )
        .first()
    )

    if result is None:
        return None

    return {
        "item_id": result.item_id,
        "category_id": result.category_id,
        "parent_category_id": result.parent_id,
        "has_events": result.has_events,
        "has_als": result.has_als,
        "has_content": result.has_content
    }


def get_retailrocket_products(
    db: Session,
    item_ids: list[int]
):
    if not item_ids:
        return []

    results = (
        db.query(
            RetailRocketProduct.item_id,
            RetailRocketProduct.category_id,
            RetailRocketCategory.parent_id,
            RetailRocketProduct.has_events,
            RetailRocketProduct.has_als,
            RetailRocketProduct.has_content
        )
        .outerjoin(
            RetailRocketCategory,
            RetailRocketProduct.category_id
            == RetailRocketCategory.category_id
        )
        .filter(
            RetailRocketProduct.item_id.in_(item_ids)
        )
        .all()
    )

    return [
        {
            "item_id": row.item_id,
            "category_id": row.category_id,
            "parent_category_id": row.parent_id,
            "has_events": row.has_events,
            "has_als": row.has_als,
            "has_content": row.has_content
        }
        for row in results
    ]
