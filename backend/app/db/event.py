
from sqlalchemy import (
    Column,
    Integer,
    String,
    DateTime,
    ForeignKey,
    CheckConstraint,
    Index,
    func
)

from app.db.database import Base


class Event(Base):

    __tablename__ = "events"

    __table_args__ = (
        CheckConstraint(
            "event_type IN ('view', 'addtocart', 'transaction')",
            name="check_valid_event_type"
        ),
        Index("ix_events_user_created", "user_id", "created_at"),
        Index("ix_events_product_created", "product_id", "created_at"),
    )

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
        index=True
    )

    product_id = Column(
        Integer,
        ForeignKey("products.id"),
        nullable=False,
        index=True
    )

    event_type = Column(
        String(20),
        nullable=False,
        index=True
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )
