
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status
)
from sqlalchemy.orm import Session
from fastapi import Query
from app.db.dependencies import get_db
from app.db.event import Event
from app.db.product import Product
from app.db.user import User
from app.schemas.event import InteractionResponse
from app.services.interaction_service import get_interaction_scores

from app.core.auth import get_current_user

from app.schemas.event import (
    EventCreate,
    EventResponse
)

router = APIRouter(
    prefix="/events",
    tags=["Events"]
)


@router.post(
    "/",
    response_model=EventResponse,
    status_code=status.HTTP_201_CREATED
)
def create_event(
    event_data: EventCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    # Check whether product exists
    product = db.query(Product).filter(
        Product.id == event_data.product_id
    ).first()

    if product is None:
        raise HTTPException(
            status_code=404,
            detail="Product not found"
        )

    # Create customer activity
    new_event = Event(
        user_id=current_user.id,
        product_id=event_data.product_id,
        event_type=event_data.event_type
    )

    try:
        db.add(new_event)
        db.commit()
        db.refresh(new_event)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to record event"
        )

    return new_event



@router.get("/me", response_model=list[EventResponse])
def get_my_events(
    event_type: str | None = Query(
        default=None,
        pattern="^(view|addtocart|transaction)$"
    ),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    # Retrieve only the logged-in user's events
    query = db.query(Event).filter(
        Event.user_id == current_user.id
    )

    # Optional event type filter
    if event_type:
        query = query.filter(
            Event.event_type == event_type
        )

    # Sort newest events first and apply pagination
    events = (
        query
        .order_by(Event.created_at.desc(), Event.id.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )

    return events


@router.get(
    "/interactions/me",
    response_model=list[InteractionResponse]
)
def get_my_interaction_scores(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    return get_interaction_scores(
        db=db,
        user_id=current_user.id
    )
