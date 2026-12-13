
from fastapi import FastAPI
from sqlalchemy import text
from contextlib import asynccontextmanager
from app.db.database import engine, Base
from app.db import product  # Register Product model
from app.api.products import router as products_router
from app.db import user
from app.api.users import router as users_router
from app.db import event
from app.db import retailrocket
from app.api.events import router as events_router
from app.api.recommendations import (
    router as recommendations_router
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="E-Commerce Recommendation Engine",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(products_router)
app.include_router(users_router)
app.include_router(events_router)
app.include_router(recommendations_router)

@app.get("/")
def home():
    return {
        "message": "E-Commerce Recommendation Engine API is running"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/db-health")
def database_health():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "PostgreSQL connected"
        }
    except Exception:
        return {
            "status": "unhealthy",
            "database": "Connection failed"
        }
