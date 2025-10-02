from typing import Optional

from pydantic import BaseModel, Field


class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    ph: float
    sulphates: float
    alcohol: float
    type_white: Optional[int] = Field(0, description="1 if white, else 0 (red)")
