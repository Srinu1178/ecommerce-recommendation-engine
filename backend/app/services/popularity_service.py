
from sqlalchemy import case, func
from sqlalchemy.orm import Session

from app.db.event import Event
from app.db.product import Product


def get_popular_products(
    db: Session,
    limit: int = 10
):
    # Count product views
    views = func.sum(
        case(
            (Event.event_type == "view", 1),
            else_=0
        )
    ).label("view_count")

    # Count cart additions
    cart = func.sum(
        case(
            (Event.event_type == "addtocart", 1),
            else_=0
        )
    ).label("cart_count")

    # Count purchases
    purchases = func.sum(
        case(
            (Event.event_type == "transaction", 1),
            else_=0
        )
    ).label("purchase_count")

    # Count distinct customers
    unique_users = func.count(
        func.distinct(Event.user_id)
    ).label("unique_users")

    # Calculate weighted popularity
    score = func.sum(
        case(
            (Event.event_type == "view", 1),
            (Event.event_type == "addtocart", 3),
            (Event.event_type == "transaction", 5),
            else_=0
        )
    ).label("popularity_score")

    # Join products with customer events
    query = db.query(
        Product.id.label("product_id"),
        Product.name,
        Product.description,
        Product.price,
        Product.category,
        views,
        cart,
        purchases,
        unique_users,
        score
    ).join(
        Event,
        Event.product_id == Product.id
    ).group_by(
        Product.id,
        Product.name,
        Product.description,
        Product.price,
        Product.category
    ).order_by(
        score.desc(),
        purchases.desc(),
        unique_users.desc(),
        Product.id.asc()
    )

    rows = query.limit(limit).all()

    return [
        {
            "product_id": row.product_id,
            "name": row.name,
            "description": row.description,
            "price": row.price,
            "category": row.category,
            "view_count": int(row.view_count or 0),
            "cart_count": int(row.cart_count or 0),
            "purchase_count": int(row.purchase_count or 0),
            "unique_users": int(row.unique_users or 0),
            "popularity_score": int(row.popularity_score or 0)
        }
        for row in rows
    ]
