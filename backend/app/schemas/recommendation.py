from pydantic import BaseModel


class PopularProductResponse(BaseModel):
    product_id: int
    name: str
    description: str | None
    price: float
    category: str

    view_count: int
    cart_count: int
    purchase_count: int
    unique_users: int

    popularity_score: int


class RetailRocketMetadata(BaseModel):
    category_id: int | None = None
    parent_category_id: int | None = None
    has_events: bool | None = None
    has_als: bool | None = None
    has_content: bool | None = None


class SimilarProductResponse(RetailRocketMetadata):
    item_id: int
    similarity_score: float


class ALSRecommendationResponse(RetailRocketMetadata):
    visitor_id: int
    item_id: int
    recommendation_score: float


class HybridRecommendationResponse(RetailRocketMetadata):
    visitor_id: int
    item_id: int
    recommendation_score: float

class RetailRocketPopularResponse(BaseModel):
    item_id: int
    category_id: int | None = None
    parent_category_id: int | None = None
    view_count: int
    cart_count: int
    purchase_count: int
    unique_users: int
    popularity_score: int