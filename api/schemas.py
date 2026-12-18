from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ClaimRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    months_as_customer: int = Field(ge=0)
    age: int = Field(ge=18, le=100)
    policy_bind_date: str
    policy_state: str
    policy_csl: str = Field(pattern=r"^\d+/\d+$")
    policy_deductable: float = Field(ge=0)
    policy_annual_premium: float = Field(gt=0)
    insured_sex: str
    insured_education_level: str
    insured_occupation: str
    insured_relationship: str
    incident_date: str
    incident_type: str
    collision_type: str
    incident_severity: str
    authorities_contacted: str
    incident_state: str
    incident_city: str
    incident_hour_of_the_day: int = Field(ge=0, le=23)
    number_of_vehicles_involved: int = Field(ge=1)
    property_damage: str
    bodily_injuries: int = Field(ge=0)
    witnesses: int = Field(ge=0)
    police_report_available: str
    auto_year: int = Field(ge=1980, le=2030)
    total_claim_amount: float = Field(gt=0)
    injury_claim: float = Field(ge=0)
    property_claim: float = Field(ge=0)
    vehicle_claim: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_claim_rules(self) -> ClaimRequest:
        component_total = self.injury_claim + self.property_claim + self.vehicle_claim
        if abs(self.total_claim_amount - component_total) > 100:
            raise ValueError(
                "total_claim_amount must match injury_claim + property_claim + vehicle_claim within 100."
            )

        bind_dt = pd.to_datetime(self.policy_bind_date, errors="coerce", format="mixed")
        incident_dt = pd.to_datetime(self.incident_date, errors="coerce", format="mixed")
        if pd.isna(bind_dt) or pd.isna(incident_dt):
            raise ValueError("policy_bind_date and incident_date must be valid dates.")
        if self.auto_year > incident_dt.year:
            raise ValueError("auto_year cannot be later than incident_date year.")
        if bind_dt > incident_dt:
            raise ValueError("policy_bind_date cannot be after incident_date.")

        return self


class FeatureContribution(BaseModel):
    feature: str
    direction: Literal["Raises fraud risk", "Lowers fraud risk"]
    contribution: float
    impact: float


class PredictionResponse(BaseModel):
    base_fraud_probability: float = Field(ge=0.0, le=1.0)
    fraud_probability: float = Field(ge=0.0, le=1.0)
    prediction: Literal["Fraud", "Legitimate"]
    risk_level: Literal["Low", "Medium", "High"]
    rule_signals: list[str]
    top_features: list[FeatureContribution] | None = None


class BatchClaimRequest(BaseModel):
    claims: list[ClaimRequest] = Field(min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    total: int
    high_risk: int
    medium_risk: int
    low_risk: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_type: str
