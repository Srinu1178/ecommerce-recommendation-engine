
from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class EventCreate(BaseModel):
    product_id: int
    event_type: Literal[
        "view",
        "addtocart",
        "transaction"
    ]


class EventResponse(BaseModel):
    id: int
    user_id: int
    product_id: int
    event_type: str
    created_at: datetime

    model_config = {"from_attributes": True}



class InteractionResponse(BaseModel):
    user_id: int
    product_id: int
    view_count: int
    cart_count: int
    purchase_count: int
    interaction_score: int
