from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd


def _num(value, default: float = 0.0) -> float:
    parsed = pd.to_numeric(value, errors="coerce")
    if pd.isna(parsed):
        return default
    return float(parsed)


def generate_internal_dates(months_as_customer: int | float, auto_year: int | float) -> tuple[date, date]:
    incident_year = max(2015, int(auto_year))
    incident_date = date(incident_year, 1, 31)
    tenure_days = max(int(float(months_as_customer) * 30.4375), 0)
    policy_bind_date = incident_date - timedelta(days=tenure_days)
    return policy_bind_date, incident_date


def validate_claim_before_prediction(claim: dict) -> list[str]:
    errors: list[str] = []
    total_claim = float(claim.get("total_claim_amount", 0))
    injury_claim = float(claim.get("injury_claim", 0))
    property_claim = float(claim.get("property_claim", 0))
    vehicle_claim = float(claim.get("vehicle_claim", 0))
    policy_premium = float(claim.get("policy_annual_premium", 0))
    auto_year = int(claim.get("auto_year", 0))
    incident_year = int(claim.get("incident_year", 0))
    days_between = int(claim.get("days_between_policy_incident", 0))

    if policy_premium <= 0:
        errors.append("Annual Premium must be greater than zero.")
    if total_claim <= 0:
        errors.append("Total Claim Amount must be greater than zero.")
    if any(value < 0 for value in [injury_claim, property_claim, vehicle_claim]):
        errors.append("Claim component amounts cannot be negative.")

    component_total = injury_claim + property_claim + vehicle_claim
    if abs(total_claim - component_total) > 100:
        errors.append(
            "Total Claim Amount should match Injury + Property + Vehicle claim amounts before prediction."
        )

    if auto_year > incident_year:
        errors.append("Vehicle Year cannot be later than the internally generated incident year.")
    if days_between < 0:
        errors.append("Policy bind date cannot be after the incident date.")

    return errors


def business_rule_adjustment(claim: pd.Series, base_probability: float) -> tuple[float, list[str]]:
    adjusted_probability = float(base_probability)
    signals: list[str] = []

    injury_claim = _num(claim.get("injury_claim", 0))
    property_claim = _num(claim.get("property_claim", 0))
    vehicle_claim = _num(claim.get("vehicle_claim", 0))
    total_claim = _num(claim.get("total_claim_amount", 0))
    months = _num(claim.get("months_as_customer", 0))
    severity = str(claim.get("incident_severity", "")).strip().lower()
    police_report = str(claim.get("police_report_available", "")).strip().upper()
    witnesses = int(_num(claim.get("witnesses", 0)))

    physical_damage = property_claim + vehicle_claim
    injury_to_damage_ratio = injury_claim / max(physical_damage, 1)
    injury_share = injury_claim / max(total_claim, 1)
    claim_per_month = total_claim / max(months, 1)

    if severity == "minor damage" and injury_claim >= 10000 and injury_to_damage_ratio >= 1.5:
        adjusted_probability += 0.18
        signals.append("Unusually high injury claim relative to minor damage severity.")

    if police_report in {"NO", "?", "UNKNOWN"} and witnesses == 0 and injury_claim >= 10000:
        adjusted_probability += 0.12
        signals.append("High injury claim has limited supporting police or witness documentation.")

    if months <= 12 and total_claim >= 50000:
        adjusted_probability += 0.10
        signals.append("Very high claim amount for a short-tenure customer.")

    if injury_share >= 0.65 and total_claim >= 25000:
        adjusted_probability += 0.08
        signals.append("Injury claim dominates the total claim amount.")

    adjusted_probability = min(max(adjusted_probability, 0.0), 0.95)
    return adjusted_probability, signals


def apply_business_rules_batch(
    df: pd.DataFrame,
    base_probabilities: np.ndarray | list[float],
) -> tuple[np.ndarray, list[list[str]]]:
    n = len(df)
    adjusted = np.asarray(base_probabilities, dtype=float).copy()
    if n == 0:
        return np.clip(adjusted, 0.0, 0.95), []

    def _col_num(name: str) -> np.ndarray:
        if name not in df.columns:
            return np.zeros(n, dtype=float)
        return pd.to_numeric(df[name], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    def _col_str(name: str) -> pd.Series:
        if name not in df.columns:
            return pd.Series([""] * n, index=df.index)
        return df[name].fillna("").astype(str).str.strip()

    injury = _col_num("injury_claim")
    prop = _col_num("property_claim")
    vehicle = _col_num("vehicle_claim")
    total = _col_num("total_claim_amount")
    months = _col_num("months_as_customer")
    witnesses = _col_num("witnesses").astype(int)
    severity = _col_str("incident_severity").str.lower().to_numpy()
    police = _col_str("police_report_available").str.upper().to_numpy()

    physical_damage = np.maximum(prop + vehicle, 1.0)
    injury_to_damage_ratio = injury / physical_damage
    injury_share = injury / np.maximum(total, 1.0)

    r1 = (severity == "minor damage") & (injury >= 10000) & (injury_to_damage_ratio >= 1.5)
    r2 = np.isin(police, ["NO", "?", "UNKNOWN"]) & (witnesses == 0) & (injury >= 10000)
    r3 = (months <= 12) & (total >= 50000)
    r4 = (injury_share >= 0.65) & (total >= 25000)

    adjusted = adjusted + r1 * 0.18 + r2 * 0.12 + r3 * 0.10 + r4 * 0.08
    adjusted = np.clip(adjusted, 0.0, 0.95)

    rules = [
        (r1, "Unusually high injury claim relative to minor damage severity."),
        (r2, "High injury claim has limited supporting police or witness documentation."),
        (r3, "Very high claim amount for a short-tenure customer."),
        (r4, "Injury claim dominates the total claim amount."),
    ]
    signals_list = [
        [msg for mask, msg in rules if mask[i]]
        for i in range(n)
    ]
    return adjusted, signals_list
