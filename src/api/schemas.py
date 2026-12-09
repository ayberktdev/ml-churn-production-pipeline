from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    # Numerical fields
    tenure_months: int = Field(..., ge=0, alias="Tenure Months")
    monthly_charges: float = Field(..., gt=0, alias="Monthly Charges")
    total_charges: float | None = Field(default=None, ge=0, alias="Total Charges")
    latitude: float = Field(..., alias="Latitude")
    longitude: float = Field(..., alias="Longitude")

    # Categorical fields
    gender: str = Field(..., alias="Gender")
    senior_citizen: str = Field(..., alias="Senior Citizen")
    partner: str = Field(..., alias="Partner")
    dependents: str = Field(..., alias="Dependents")
    phone_service: str = Field(..., alias="Phone Service")
    multiple_lines: str = Field(..., alias="Multiple Lines")
    internet_service: str = Field(..., alias="Internet Service")
    online_security: str = Field(..., alias="Online Security")
    online_backup: str = Field(..., alias="Online Backup")
    device_protection: str = Field(..., alias="Device Protection")
    tech_support: str = Field(..., alias="Tech Support")
    streaming_tv: str = Field(..., alias="Streaming TV")
    streaming_movies: str = Field(..., alias="Streaming Movies")
    contract: str = Field(..., alias="Contract")
    paperless_billing: str = Field(..., alias="Paperless Billing")
    payment_method: str = Field(..., alias="Payment Method")


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    threshold: float
    model_version: str
