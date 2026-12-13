
from sqlalchemy import case, func
from sqlalchemy.orm import Session

from app.db.event import Event


def get_interaction_scores(
    db: Session,
    user_id: int | None = None
):
    # Assign a weight to each event
    event_weight = case(
        (Event.event_type == "view", 1),
        (Event.event_type == "addtocart", 3),
        (Event.event_type == "transaction", 5),
        else_=0
    )

    # Count each type of activity
    view_count = func.sum(
        case((Event.event_type == "view", 1), else_=0)
    ).label("view_count")

    cart_count = func.sum(
        case((Event.event_type == "addtocart", 1), else_=0)
    ).label("cart_count")

    purchase_count = func.sum(
        case((Event.event_type == "transaction", 1), else_=0)
    ).label("purchase_count")

    # Calculate the total interaction score
    interaction_score = func.sum(
        event_weight
    ).label("interaction_score")

    query = db.query(
        Event.user_id.label("user_id"),
        Event.product_id.label("product_id"),
        view_count,
        cart_count,
        purchase_count,
        interaction_score
    )

    # Optional filter for a particular user
    if user_id is not None:
        query = query.filter(Event.user_id == user_id)

    rows = query.group_by(
        Event.user_id,
        Event.product_id
    ).all()

    return [
        {
            "user_id": row.user_id,
            "product_id": row.product_id,
            "view_count": int(row.view_count or 0),
            "cart_count": int(row.cart_count or 0),
            "purchase_count": int(row.purchase_count or 0),
            "interaction_score": int(row.interaction_score or 0)
        }
        for row in rows
    ]
