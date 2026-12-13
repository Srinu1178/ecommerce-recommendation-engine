
from sqlalchemy import text

from app.db.database import engine


TRAIN_TABLE = "retailrocket_als_train"
VALIDATION_TABLE = "retailrocket_als_validation"
TEST_TABLE = "retailrocket_als_test"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.80


def main():

    print("Preparing three-way chronological evaluation data...")

    with engine.begin() as connection:

        stats = connection.execute(text("""
            SELECT
                MIN(timestamp_ms),
                MAX(timestamp_ms),
                COUNT(*)
            FROM retailrocket_events
        """)).one()

        min_timestamp, max_timestamp, total_events = stats

        if not total_events:
            raise ValueError("RetailRocket events table is empty")

        time_range = max_timestamp - min_timestamp

        train_cutoff = min_timestamp + int(
            time_range * TRAIN_RATIO
        )

        validation_cutoff = min_timestamp + int(
            time_range * VALIDATION_RATIO
        )

        print("Total events:", f"{total_events:,}")
        print("Minimum timestamp:", min_timestamp)
        print("Maximum timestamp:", max_timestamp)
        print("Training cutoff:", train_cutoff)
        print("Validation cutoff:", validation_cutoff)

        # Rebuild only the new three-way evaluation tables.
        # Preserve the existing test table until final artifacts
        # have been built and checked.

        for table in (
            TRAIN_TABLE,
            VALIDATION_TABLE,
        ):
            connection.execute(text(
                f"DROP TABLE IF EXISTS {table}"
            ))

        # Training: first 70%
        connection.execute(text(f"""
            CREATE TABLE {TRAIN_TABLE} AS
            SELECT
                visitor_id,
                item_id,
                SUM(
                    CASE
                        WHEN event_type = 'view' THEN 1
                        WHEN event_type = 'addtocart' THEN 3
                        WHEN event_type = 'transaction' THEN 5
                        ELSE 0
                    END
                )::BIGINT AS confidence
            FROM retailrocket_events
            WHERE timestamp_ms <= :train_cutoff
            GROUP BY visitor_id, item_id
        """), {"train_cutoff": train_cutoff})

        # Validation: next 10%
        connection.execute(text(f"""
            CREATE TABLE {VALIDATION_TABLE} AS
            SELECT
                visitor_id,
                item_id,
                SUM(
                    CASE
                        WHEN event_type = 'view' THEN 1
                        WHEN event_type = 'addtocart' THEN 3
                        WHEN event_type = 'transaction' THEN 5
                        ELSE 0
                    END
                )::BIGINT AS confidence
            FROM retailrocket_events
            WHERE timestamp_ms > :train_cutoff
              AND timestamp_ms <= :validation_cutoff
            GROUP BY visitor_id, item_id
        """), {
            "train_cutoff": train_cutoff,
            "validation_cutoff": validation_cutoff
        })

        # Indexes
        connection.execute(text(f"""
            CREATE UNIQUE INDEX idx_als_train_pair
            ON {TRAIN_TABLE}(visitor_id, item_id)
        """))

        connection.execute(text(f"""
            CREATE UNIQUE INDEX idx_als_validation_pair
            ON {VALIDATION_TABLE}(visitor_id, item_id)
        """))

        for table in (TRAIN_TABLE, VALIDATION_TABLE):
            connection.execute(text(f"ANALYZE {table}"))

        # Statistics
        for table in (TRAIN_TABLE, VALIDATION_TABLE, TEST_TABLE):

            result = connection.execute(text(f"""
                SELECT
                    COUNT(*),
                    COUNT(DISTINCT visitor_id),
                    COUNT(DISTINCT item_id),
                    COALESCE(SUM(confidence), 0)
                FROM {table}
            """)).one()

            print(f"\n{table.upper()}")
            print("Visitor-product pairs:", f"{result[0]:,}")
            print("Visitors:", f"{result[1]:,}")
            print("Products:", f"{result[2]:,}")
            print("Total confidence:", f"{result[3]:,}")

        print("\nTHREE-WAY CHRONOLOGICAL SPLIT COMPLETED")
        print("Train: first 70%")
        print("Validation: next 10%")
        print("Test: final 20% (existing table preserved)")


if __name__ == "__main__":
    main()
