
from pydantic import BaseModel, Field, ConfigDict


class ProductCreate(BaseModel):
    name: str = Field(min_length=2, max_length=150)
    description: str | None = Field(default=None, max_length=500)
    price: float = Field(gt=0)
    category: str = Field(min_length=2, max_length=100)


class ProductResponse(BaseModel):
    id: int
    name: str
    description: str | None
    price: float
    category: str

    model_config = ConfigDict(from_attributes=True)


class ProductUpdate(BaseModel):
    name: str = Field(min_length=2, max_length=150)
    description: str | None = Field(default=None, max_length=500)
    price: float = Field(gt=0)
    category: str = Field(min_length=2, max_length=100)



class ProductPatch(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=150)
    description: str | None = Field(default=None, max_length=500)
    price: float | None = Field(default=None, gt=0)
    category: str | None = Field(default=None, min_length=2, max_length=100)
