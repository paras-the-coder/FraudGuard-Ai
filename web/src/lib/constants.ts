import type { ClaimPayload } from "./api";

export const OPTIONS = {
  incident_severity: ["Minor Damage", "Major Damage", "Total Loss", "Trivial Damage"],
  incident_type: ["Multi-vehicle Collision", "Single Vehicle Collision", "Parked Car", "Vehicle Theft"],
  collision_type: ["Front Collision", "Rear Collision", "Side Collision", "?"],
  authorities_contacted: ["Police", "Ambulance", "Fire", "Other"],
  property_damage: ["YES", "NO", "?"],
  police_report_available: ["YES", "NO", "?"],
  policy_state: ["IN", "IL", "OH"],
  policy_csl: ["100/300", "250/500", "500/1000"],
  insured_sex: ["FEMALE", "MALE"],
  insured_education_level: ["Associate", "College", "High School", "JD", "MD", "Masters", "PhD"],
  insured_occupation: [
    "adm-clerical",
    "armed-forces",
    "craft-repair",
    "exec-managerial",
    "farming-fishing",
    "handlers-cleaners",
    "machine-op-inspct",
    "other-service",
    "priv-house-serv",
    "prof-specialty",
    "protective-serv",
    "sales",
    "tech-support",
    "transport-moving",
  ],
  insured_relationship: ["husband", "wife", "not-in-family", "other-relative", "own-child", "unmarried"],
  incident_state: ["NC", "NY", "OH", "PA", "SC", "VA", "WV"],
  incident_city: ["Arlington", "Columbus", "Hillsdale", "Northbend", "Northbrook", "Riverwood", "Springfield"],
};

/** "?" is the dataset marker for an unknown value. */
export const displayOption = (value: string) => (value === "?" ? "Unknown" : value);

export const RISK_BANDS = [
  { band: "Genuine", range: "0.00 – 0.34", action: "Auto-approve with sample audit", tone: "green" },
  { band: "Monitor", range: "0.35 – 0.64", action: "Queue for SIU triage", tone: "amber" },
  { band: "High risk", range: "0.65 – 1.00", action: "Assign investigator today", tone: "red" },
] as const;

export const BUSINESS_RULES = [
  {
    id: "R1",
    condition: "Minor damage severity, injury claim ≥ $10,000, injury ≥ 1.5× physical damage",
    weight: "+0.18",
  },
  { id: "R2", condition: "No police report (or unknown) and 0 witnesses, injury claim ≥ $10,000", weight: "+0.12" },
  { id: "R3", condition: "Customer tenure ≤ 12 months and total claim ≥ $50,000", weight: "+0.10" },
  { id: "R4", condition: "Injury claim ≥ 65% of total claim and total claim ≥ $25,000", weight: "+0.08" },
];

export const MODEL_METRICS = [
  { label: "Accuracy", xgb: 0.83, lr: 0.74 },
  { label: "Recall", xgb: 0.735, lr: 0.755 },
  { label: "F1", xgb: 0.679, lr: 0.587 },
  { label: "F2", xgb: 0.711, lr: 0.678 },
  { label: "ROC-AUC", xgb: 0.778, lr: 0.796 },
];

export const DEFAULT_CLAIM: ClaimPayload = {
  months_as_customer: 134,
  age: 29,
  policy_bind_date: "2004-02-01",
  policy_state: "OH",
  policy_csl: "100/300",
  policy_deductable: 2000,
  policy_annual_premium: 1413.14,
  insured_sex: "FEMALE",
  insured_education_level: "PhD",
  insured_occupation: "sales",
  insured_relationship: "own-child",
  incident_date: "2015-02-22",
  incident_type: "Multi-vehicle Collision",
  collision_type: "Rear Collision",
  incident_severity: "Minor Damage",
  authorities_contacted: "Police",
  incident_state: "NY",
  incident_city: "Columbus",
  incident_hour_of_the_day: 7,
  number_of_vehicles_involved: 3,
  property_damage: "NO",
  bodily_injuries: 2,
  witnesses: 3,
  police_report_available: "YES",
  auto_year: 2007,
  total_claim_amount: 34650,
  injury_claim: 7700,
  property_claim: 3850,
  vehicle_claim: 23100,
};

/** A claim built to trigger all four business rules. */
export const SUSPICIOUS_CLAIM: ClaimPayload = {
  ...DEFAULT_CLAIM,
  months_as_customer: 6,
  policy_bind_date: "2015-01-02",
  incident_date: "2015-02-22",
  incident_severity: "Minor Damage",
  collision_type: "Rear Collision",
  authorities_contacted: "Ambulance",
  police_report_available: "NO",
  witnesses: 0,
  total_claim_amount: 55000,
  injury_claim: 38000,
  property_claim: 7000,
  vehicle_claim: 10000,
};
