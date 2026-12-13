
from app.db.database import Base, engine, SessionLocal
from app.db.product import Product
from app.db.user import User
from app.db.event import Event
from app.core.security import get_password_hash

# Ensure all database tables exist
Base.metadata.create_all(bind=engine)

PRODUCTS = [
    ("Dell Laptop", "Office laptop", 55000, "Electronics"),
    ("HP Laptop", "Gaming laptop", 75000, "Electronics"),
    ("Wireless Mouse", "Bluetooth mouse", 800, "Accessories"),
    ("Mechanical Keyboard", "RGB keyboard", 2500, "Accessories"),
    ("Samsung Monitor", "24 inch monitor", 12000, "Electronics"),
    ("Headphones", "Wireless headphones", 3000, "Accessories"),
]

USERS = [
    ("Demo User 1", "demo1@example.com"),
    ("Demo User 2", "demo2@example.com"),
    ("Demo User 3", "demo3@example.com"),
    ("Demo User 4", "demo4@example.com"),
    ("Demo User 5", "demo5@example.com"),
]

# email, product name, event type
ACTIVITIES = [
    ("demo1@example.com", "Dell Laptop", "view"),
    ("demo1@example.com", "Dell Laptop", "addtocart"),
    ("demo1@example.com", "Wireless Mouse", "view"),
    ("demo1@example.com", "Mechanical Keyboard", "view"),

    ("demo2@example.com", "Dell Laptop", "view"),
    ("demo2@example.com", "Samsung Monitor", "view"),
    ("demo2@example.com", "Samsung Monitor", "addtocart"),
    ("demo2@example.com", "Wireless Mouse", "addtocart"),

    ("demo3@example.com", "HP Laptop", "view"),
    ("demo3@example.com", "HP Laptop", "addtocart"),
    ("demo3@example.com", "HP Laptop", "transaction"),
    ("demo3@example.com", "Headphones", "view"),

    ("demo4@example.com", "Samsung Monitor", "view"),
    ("demo4@example.com", "Samsung Monitor", "addtocart"),
    ("demo4@example.com", "Samsung Monitor", "transaction"),
    ("demo4@example.com", "HP Laptop", "view"),

    ("demo5@example.com", "Mechanical Keyboard", "view"),
    ("demo5@example.com", "Mechanical Keyboard", "addtocart"),
    ("demo5@example.com", "Headphones", "view"),
    ("demo5@example.com", "Headphones", "transaction"),
]


def seed_database():
    db = SessionLocal()

    try:
        # 1. Insert products without duplicating existing names
        for name, description, price, category in PRODUCTS:
            product = db.query(Product).filter(
                Product.name == name
            ).first()

            if product is None:
                db.add(Product(
                    name=name,
                    description=description,
                    price=price,
                    category=category
                ))

        db.commit()

        # 2. Create demo users if they don't exist
        demo_password_hash = get_password_hash("DemoPass123!")

        for full_name, email in USERS:
            user = db.query(User).filter(
                User.email == email
            ).first()

            if user is None:
                db.add(User(
                    full_name=full_name,
                    email=email,
                    hashed_password=demo_password_hash
                ))

        db.commit()

        # 3. Retrieve users and products
        users = {
            user.email: user.id
            for user in db.query(User).filter(
                User.email.in_([email for _, email in USERS])
            ).all()
        }

        products = {
            product.name: product.id
            for product in db.query(Product).filter(
                Product.name.in_([p[0] for p in PRODUCTS])
            ).all()
        }

        # 4. Insert activity records without repeating seeded events
        inserted_events = 0

        for email, product_name, event_type in ACTIVITIES:
            user_id = users[email]
            product_id = products[product_name]

            existing = db.query(Event).filter(
                Event.user_id == user_id,
                Event.product_id == product_id,
                Event.event_type == event_type
            ).first()

            if existing is None:
                db.add(Event(
                    user_id=user_id,
                    product_id=product_id,
                    event_type=event_type
                ))
                inserted_events += 1

        db.commit()

        print("Development data inserted successfully!")
        print("Products:", len(products))
        print("Demo users:", len(users))
        print("New events inserted:", inserted_events)
        print("Total events:", db.query(Event).count())

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()

if __name__ == "__main__":
    seed_database()
