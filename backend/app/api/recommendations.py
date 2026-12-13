from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.orm import Session

from app.db.dependencies import get_db

from app.services.content_service import get_similar_products
from app.services.popularity_service import get_popular_products
from app.services.als_service import get_als_recommendations
from app.services.hybrid_service import get_hybrid_recommendations
from app.services.retailrocket_service import get_retailrocket_products

from app.schemas.recommendation import (
    SimilarProductResponse,
    PopularProductResponse,
    ALSRecommendationResponse,
    HybridRecommendationResponse,
    RetailRocketPopularResponse

)
from app.services.retailrocket_popularity_service import (
    get_retailrocket_popular_products
)

router = APIRouter(
    prefix="/recommendations",
    tags=["Recommendations"]
)


def enrich_with_catalog(
    recommendations: list[dict],
    db: Session
):
    """
    Add RetailRocket category metadata without changing
    recommendation ranking or scores.
    """

    if not recommendations:
        return []

    item_ids = [
        recommendation["item_id"]
        for recommendation in recommendations
    ]

    catalog_products = get_retailrocket_products(
        db=db,
        item_ids=item_ids
    )

    catalog_map = {
        product["item_id"]: product
        for product in catalog_products
    }

    enriched = []

    for recommendation in recommendations:

        product = catalog_map.get(
            recommendation["item_id"]
        )

        metadata = {
            "category_id": None,
            "parent_category_id": None,
            "has_events": None,
            "has_als": None,
            "has_content": None
        }

        if product is not None:
            metadata = {
                "category_id": product["category_id"],
                "parent_category_id": product["parent_category_id"],
                "has_events": product["has_events"],
                "has_als": product["has_als"],
                "has_content": product["has_content"]
            }

        enriched.append({
            **recommendation,
            **metadata
        })

    return enriched


@router.get(
    "/popular",
    response_model=list[PopularProductResponse]
)
def popular_recommendations(
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db)
):
    return get_popular_products(
        db=db,
        limit=limit
    )


@router.get(
    "/similar/{item_id}",
    response_model=list[SimilarProductResponse]
)
def content_recommendations(
    item_id: int,
    limit: int = Query(default=10, ge=1, le=20),
    db: Session = Depends(get_db)
):

    recommendations = get_similar_products(
        item_id=item_id,
        limit=limit
    )

    if recommendations is None:
        raise HTTPException(
            status_code=404,
            detail="RetailRocket product not found in feature matrix"
        )

    return enrich_with_catalog(
        recommendations,
        db
    )


@router.get(
    "/als/visitor/{visitor_id}",
    response_model=list[ALSRecommendationResponse]
)
def als_recommendations(
    visitor_id: int,
    limit: int = Query(default=10, ge=1, le=20),
    db: Session = Depends(get_db)
):

    recommendations = get_als_recommendations(
        visitor_id=visitor_id,
        limit=limit
    )

    if recommendations is None:
        raise HTTPException(
            status_code=404,
            detail="Visitor not found in ALS training data"
        )

    return enrich_with_catalog(
        recommendations,
        db
    )


@router.get(
    "/hybrid/visitor/{visitor_id}",
    response_model=list[HybridRecommendationResponse]
)
def hybrid_recommendations(
    visitor_id: int,
    limit: int = Query(default=10, ge=1, le=20),
    db: Session = Depends(get_db)
):

    recommendations = get_hybrid_recommendations(
        visitor_id=visitor_id,
        limit=limit
    )

    if recommendations is None:
        raise HTTPException(
            status_code=404,
            detail="Visitor not found in hybrid model training data"
        )

    return enrich_with_catalog(
        recommendations,
        db
    )

@router.get(
    "/retailrocket/popular",
    response_model=list[RetailRocketPopularResponse]
)
def retailrocket_popular_recommendations(
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db)
):
    return get_retailrocket_popular_products(
        db=db,
        limit=limit
    )
