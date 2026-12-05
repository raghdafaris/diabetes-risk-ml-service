"""Request and response schemas. Pydantic validates every request before the
model sees it, so impossible values are rejected with a clear 422 error."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PatientFeatures(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "pregnancies": 2,
                "glucose": 138,
                "blood_pressure": 62,
                "skin_thickness": 35,
                "insulin": 0,
                "bmi": 33.6,
                "diabetes_pedigree": 0.127,
                "age": 47,
            }
        },
    )

    pregnancies: int = Field(ge=0, le=20, description="Number of pregnancies")
    glucose: float = Field(ge=0, le=300, description="Plasma glucose (mg/dL); 0 = not recorded")
    blood_pressure: float = Field(ge=0, le=200, description="Diastolic BP (mm Hg); 0 = not recorded")
    skin_thickness: float = Field(ge=0, le=100, description="Triceps skin fold (mm); 0 = not recorded")
    insulin: float = Field(ge=0, le=1000, description="2-hour serum insulin (mu U/ml); 0 = not recorded")
    bmi: float = Field(ge=0, le=80, description="Body mass index; 0 = not recorded")
    diabetes_pedigree: float = Field(ge=0, le=3, description="Diabetes pedigree function")
    age: int = Field(ge=18, le=120, description="Age in years")


class Prediction(BaseModel):
    probability: float = Field(description="Calibrated probability of the positive class")
    label: str = Field(description="'high_risk' if probability >= threshold, else 'low_risk'")
    threshold: float
    model_version: str


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[PatientFeatures] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    model_version: str
    model_name: str
    threshold: float
    features: list[str]
    trained_at: str
    training_rows: int
    metrics: dict[str, float]
