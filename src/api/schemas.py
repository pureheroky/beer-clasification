from __future__ import annotations

from pydantic import BaseModel, Field


class BeerRecipeInput(BaseModel):
    abv: float = Field(..., examples=[6.5])
    ibu: float | None = Field(None, examples=[55.0])
    ibu_missing: int = Field(0, ge=0, le=1, examples=[0])
    color: float = Field(..., examples=[8.0])
    og: float | None = Field(None, examples=[1.060])
    fg: float | None = Field(None, examples=[1.014])
    boil_time: float | None = Field(None, examples=[60.0])
    efficiency: float | None = Field(None, examples=[70.0])
    boil_size: float | None = Field(None, examples=[25.0])
    boil_gravity: float | None = Field(None, examples=[1.050])

    model_config = {
        "json_schema_extra": {
            "example": {
                "abv": 6.5,
                "ibu": 55.0,
                "ibu_missing": 0,
                "color": 8.0,
                "og": 1.060,
                "fg": 1.014,
                "boil_time": 60.0,
                "efficiency": 70.0,
                "boil_size": 25.0,
                "boil_gravity": 1.050,
            }
        }
    }


class PredictionResponse(BaseModel):
    style_name: str
    probability: float | None = None
    top_predictions: list[dict[str, float]] | None = None
