
CREATE TABLE IF NOT EXISTS retailrocket_interactions (
    visitor_id BIGINT NOT NULL,
    item_id BIGINT NOT NULL,

    view_count BIGINT NOT NULL DEFAULT 0,
    cart_count BIGINT NOT NULL DEFAULT 0,
    purchase_count BIGINT NOT NULL DEFAULT 0,

    confidence BIGINT NOT NULL,

    PRIMARY KEY (visitor_id, item_id),

    CHECK (confidence > 0)
);

-- Rebuild the aggregated table safely
TRUNCATE TABLE retailrocket_interactions;

INSERT INTO retailrocket_interactions (
    visitor_id,
    item_id,
    view_count,
    cart_count,
    purchase_count,
    confidence
)
SELECT
    visitor_id,
    item_id,

    COUNT(*) FILTER (
        WHERE event_type = 'view'
    ),

    COUNT(*) FILTER (
        WHERE event_type = 'addtocart'
    ),

    COUNT(*) FILTER (
        WHERE event_type = 'transaction'
    ),

    SUM(
        CASE
            WHEN event_type = 'view' THEN 1
            WHEN event_type = 'addtocart' THEN 3
            WHEN event_type = 'transaction' THEN 5
            ELSE 0
        END
    )

FROM retailrocket_events

GROUP BY visitor_id, item_id;

CREATE INDEX IF NOT EXISTS
    idx_retailrocket_interactions_item
ON retailrocket_interactions(item_id);

ANALYZE retailrocket_interactions;
