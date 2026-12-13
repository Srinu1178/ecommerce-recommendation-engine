from sqlalchemy import (
    Column,
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    func
)

from app.db.database import Base


class RetailRocketCategory(Base):

    __tablename__ = "retailrocket_categories"

    category_id = Column(
        BigInteger,
        primary_key=True
    )

    parent_id = Column(
        BigInteger,
        ForeignKey("retailrocket_categories.category_id"),
        nullable=True
    )


class RetailRocketProduct(Base):

    __tablename__ = "retailrocket_products"

    item_id = Column(
        BigInteger,
        primary_key=True
    )

    has_events = Column(
        Boolean,
        nullable=False,
        server_default="true"
    )

    has_als = Column(
        Boolean,
        nullable=False,
        server_default="false"
    )

    has_content = Column(
        Boolean,
        nullable=False,
        server_default="false"
    )

    category_id = Column(
        BigInteger,
        ForeignKey("retailrocket_categories.category_id"),
        nullable=True
    )

    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )



class RetailRocketInteraction(Base):

    __tablename__ = "retailrocket_interactions"

    visitor_id = Column(BigInteger, primary_key=True)
    item_id = Column(BigInteger, primary_key=True)

    view_count = Column(BigInteger, nullable=False, server_default="0")
    cart_count = Column(BigInteger, nullable=False, server_default="0")
    purchase_count = Column(BigInteger, nullable=False, server_default="0")
    confidence = Column(BigInteger, nullable=False)
