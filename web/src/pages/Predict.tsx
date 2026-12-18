import { useEffect, useMemo, useRef, useState } from "react";

import { Card, CardHeader, Field, RiskBadge, Select, TextInput } from "../components/ui";
import type { ClaimPayload, Prediction } from "../lib/api";
import { fetchPrediction, fetchReport, saveBlob } from "../lib/api";
import { DEFAULT_CLAIM, OPTIONS, SUSPICIOUS_CLAIM, displayOption } from "../lib/constants";

const NUMERIC_KEYS = [
  "age",
  "months_as_customer",
  "policy_deductable",
  "policy_annual_premium",
  "incident_hour_of_the_day",
  "number_of_vehicles_involved",
  "bodily_injuries",
  "witnesses",
  "auto_year",
  "total_claim_amount",
  "injury_claim",
  "property_claim",
  "vehicle_claim",
] as const;

const SECTIONS = [
  { id: "policy", label: "Policy" },
  { id: "incident", label: "Incident" },
  { id: "damage", label: "Damage" },
  { id: "amounts", label: "Amounts" },
] as const;

type FormState = Record<string, string>;

const toForm = (claim: ClaimPayload): FormState =>
  Object.fromEntries(Object.entries(claim).map(([key, value]) => [key, String(value)]));

const money = (value: number) =>
  value.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });

/** Policy bind date = incident date minus the customer's tenure in days. */
function bindDate(incidentDate: string, months: number): string {
  const incident = new Date(`${incidentDate}T00:00:00`);
  if (Number.isNaN(incident.getTime())) return "";
  const days = Math.max(Math.round(months * 30.4375), 0);
  const bind = new Date(incident.getTime() - days * 86_400_000);
  return bind.toISOString().slice(0, 10);
}

function buildPayload(form: FormState): ClaimPayload {
  const payload: Record<string, unknown> = { ...form };
  for (const key of NUMERIC_KEYS) payload[key] = Number(form[key] || 0);
  payload.policy_bind_date = bindDate(form.incident_date, Number(form.months_as_customer || 0));
  return payload as unknown as ClaimPayload;
}

function validate(form: FormState): string[] {
  const errors: string[] = [];
  const numbers = Object.fromEntries(NUMERIC_KEYS.map((key) => [key, Number(form[key])]));
  if (NUMERIC_KEYS.some((key) => Number.isNaN(numbers[key]))) {
    errors.push("Every numeric field needs a number.");
    return errors;
  }
  if (numbers.policy_annual_premium <= 0) errors.push("Annual premium must be greater than zero.");
  if (numbers.total_claim_amount <= 0) errors.push("Total claim amount must be greater than zero.");

  const componentTotal = numbers.injury_claim + numbers.property_claim + numbers.vehicle_claim;
  if (Math.abs(numbers.total_claim_amount - componentTotal) > 100) {
    errors.push(
      `Total claim (${money(numbers.total_claim_amount)}) must match injury + property + vehicle (${money(componentTotal)}) within $100.`,
    );
  }

  const incidentYear = new Date(`${form.incident_date}T00:00:00`).getFullYear();
  if (Number.isNaN(incidentYear)) errors.push("Incident date is not valid.");
  else if (numbers.auto_year > incidentYear) errors.push("Vehicle year cannot be later than the incident year.");

  return errors;
}

/** Sticky quick-jump bar. Highlights the section you are reading. */
function QuickJumps() {
  const [active, setActive] = useState<string>("policy");

  useEffect(() => {
    const update = () => {
      let current: string = SECTIONS[0].id;
      for (const section of SECTIONS) {
        const node = document.getElementById(section.id);
        if (node && node.getBoundingClientRect().top <= 140) current = section.id;
      }
      const atBottom =
        window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 8;
      setActive(atBottom ? SECTIONS[SECTIONS.length - 1].id : current);
    };
    update();
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    return () => {
      window.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
    };
  }, []);

  return (
    <div className="sticky top-14 z-10 -mx-1 mb-5 bg-canvas py-1.5">
      <nav
        aria-label="Form sections"
        className="no-scrollbar flex items-center gap-1 overflow-x-auto rounded-md border border-line bg-surface p-1 shadow-[0_1px_2px_0_rgb(15_23_42_/_0.04)]"
      >
        {SECTIONS.map((section) => {
          const isActive = active === section.id;
          return (
            <a
              key={section.id}
              href={`#${section.id}`}
              onClick={() => setActive(section.id)}
              aria-current={isActive ? "true" : undefined}
              className={`whitespace-nowrap rounded px-2.5 py-1 text-[12px] font-medium transition-colors ${
                isActive ? "bg-navy text-white" : "text-muted hover:bg-slate-100 hover:text-ink"
              }`}
            >
              {section.label}
            </a>
          );
        })}
      </nav>
    </div>
  );
}

const SPLIT = [
  { key: "injury_claim", label: "Injury", color: "#1E3A8A" },
  { key: "property_claim", label: "Property", color: "#60A5FA" },
  { key: "vehicle_claim", label: "Vehicle", color: "#CBD5E1" },
] as const;

/** Stacked split of the claim amount. Exposes a high injury share at a glance. */
function AmountSplit({ numbers }: { numbers: Record<string, number> }) {
  const total = numbers.total_claim_amount || 0;
  const parts = SPLIT.map((part) => ({
    ...part,
    value: numbers[part.key] || 0,
    share: total > 0 ? (numbers[part.key] || 0) / total : 0,
  }));
  const injuryShare = parts[0].share;
  const empty = parts.every((part) => part.value <= 0);

  return (
    <div className="border-t border-line px-5 py-4">
      <div className="flex items-baseline justify-between gap-3">
        <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-muted">Claim split</p>
        <p className="text-[11.5px] text-muted">
          {injuryShare >= 0.65 ? (
            <span className="font-semibold text-[#B45309]">
              Injury share {Math.round(injuryShare * 100)}% — above the 65% rule line
            </span>
          ) : (
            <span className="tabular-nums">Injury share {(injuryShare * 100).toFixed(1)}%</span>
          )}
        </p>
      </div>

      {empty ? (
        <div className="mt-2.5 h-2 rounded-full bg-slate-100" />
      ) : (
        <div className="mt-2.5 flex h-2 overflow-hidden rounded-full bg-slate-100">
          {parts.map((part) =>
            part.share > 0 ? (
              <span
                key={part.key}
                style={{ width: `${part.share * 100}%`, backgroundColor: part.color }}
                title={`${part.label} ${money(part.value)} (${(part.share * 100).toFixed(1)}%)`}
                className="h-full"
              />
            ) : null,
          )}
        </div>
      )}

      <dl className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1.5">
        {parts.map((part) => (
          <div key={part.key} className="flex items-center gap-1.5 text-[11.5px]">
            <span className="size-2 rounded-[2px]" style={{ backgroundColor: part.color }} />
            <dt className="text-muted">{part.label}</dt>
            <dd className="font-semibold tabular-nums">{money(part.value)}</dd>
            <dd className="tabular-nums text-muted">{(part.share * 100).toFixed(1)}%</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function ScoreSpectrum({ value }: { value: number }) {
  const left = `${Math.min(Math.max(value, 0), 1) * 100}%`;
  return (
    <div>
      <div className="relative h-2 rounded-full bg-slate-100">
        <div className="absolute inset-y-0 left-0 w-[35%] rounded-l-full bg-[#DCFCE7]" />
        <div className="absolute inset-y-0 left-[35%] w-[30%] bg-[#FDE68A]" />
        <div className="absolute inset-y-0 left-[65%] right-0 rounded-r-full bg-[#FECACA]" />
        <span
          className="absolute -top-1 size-4 -translate-x-1/2 rounded-full border-2 border-white bg-navy shadow-[0_1px_3px_rgb(15_23_42_/_0.25)] transition-[left] duration-500 ease-out"
          style={{ left }}
        />
      </div>
      <div className="mt-1.5 flex justify-between text-[10.5px] tabular-nums text-muted">
        <span>0.00</span>
        <span>0.35</span>
        <span>0.65</span>
        <span>1.00</span>
      </div>
    </div>
  );
}

function ShapDrivers({ features }: { features: Prediction["top_features"] }) {
  const list = features ?? [];
  const maxImpact = Math.max(...list.map((item) => Math.abs(item.contribution)), 1e-9);
  const half = (contribution: number) => `${(Math.abs(contribution) / maxImpact) * 50}%`;

  return (
    <Card>
      <CardHeader
        title="Why this score"
        hint="SHAP drivers on the model score, before the rules."
        right={
          <span className="hidden text-[11px] tabular-nums text-muted sm:block">top {list.length}</span>
        }
      />
      {list.length === 0 ? (
        <p className="px-5 py-4 text-[12.5px] text-muted">No explanation returned.</p>
      ) : (
        <>
          <div className="flex items-center justify-between px-5 pb-1 pt-3 text-[10.5px] font-semibold uppercase tracking-[0.06em] text-muted">
            <span className="text-[#15803D]">Protective</span>
            <span className="text-[#B91C1C]">Fraud driver</span>
          </div>
          <ul className="divide-y divide-line">
            {list.map((feature) => {
              const raises = feature.contribution >= 0;
              return (
                <li key={feature.feature} className="px-5 py-2.5">
                  <div className="flex items-baseline justify-between gap-3">
                    <span className="truncate font-mono text-[11.5px] text-ink">{feature.feature}</span>
                    <span
                      className={`shrink-0 text-[11.5px] font-semibold tabular-nums ${
                        raises ? "text-[#B91C1C]" : "text-[#15803D]"
                      }`}
                    >
                      {raises ? "+" : "−"}
                      {Math.abs(feature.contribution).toFixed(3)}
                    </span>
                  </div>
                  <div className="relative mt-1.5 h-1.5 rounded-full bg-slate-100">
                    <span
                      aria-hidden
                      className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-[#CBD5E1]"
                    />
                    <span
                      className={`absolute inset-y-0 ${
                        raises ? "left-1/2 rounded-r-full bg-[#DC2626]" : "right-1/2 rounded-l-full bg-[#16A34A]"
                      }`}
                      style={{ width: half(feature.contribution), minWidth: 2 }}
                    />
                  </div>
                </li>
              );
            })}
          </ul>
        </>
      )}
    </Card>
  );
}

/** Download the investigation report for the claim that produced this score. */
function ReportButtons({ claim }: { claim: ClaimPayload | null }) {
  const [busy, setBusy] = useState<"html" | "pdf" | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function download(format: "html" | "pdf") {
    if (!claim) return;
    setBusy(format);
    setError(null);
    try {
      const blob = await fetchReport(claim, format);
      saveBlob(blob, `fraudguard_prediction_report.${format}`);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The report could not be generated.");
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="border-t border-line px-5 py-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[11.5px] text-muted">Investigation report</span>
        <div className="flex gap-1.5">
          {(["html", "pdf"] as const).map((format) => (
            <button
              key={format}
              type="button"
              onClick={() => download(format)}
              disabled={busy !== null || !claim}
              className="rounded-md border border-line-strong bg-surface px-2.5 py-1 text-[12px] font-medium uppercase transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {busy === format ? "Building…" : format}
            </button>
          ))}
        </div>
      </div>
      {error && <p className="mt-1.5 text-[11.5px] text-[#B91C1C]">{error}</p>}
    </div>
  );
}

const SCORE_TONE = {
  High: { card: "border-[#FECACA]", wash: "from-[#FEF2F2]" },
  Medium: { card: "border-[#FDE68A]", wash: "from-[#FFFBEB]" },
  Low: { card: "border-[#BBF7D0]", wash: "from-[#F0FDF4]" },
} as const;

function ResultPanel({
  result,
  claim,
  loading,
  error,
}: {
  result: Prediction | null;
  claim: ClaimPayload | null;
  loading: boolean;
  error: string | null;
}) {
  if (loading) {
    return (
      <Card>
        <CardHeader title="Result" />
        <div className="space-y-3 px-5 py-5">
          <div className="h-8 w-28 animate-pulse rounded bg-slate-100" />
          <div className="h-2 w-full animate-pulse rounded-full bg-slate-100" />
          <div className="h-11 w-full animate-pulse rounded bg-slate-100" />
          <p className="text-[12px] text-muted">Scoring claim…</p>
        </div>
      </Card>
    );
  }

  if (error) {
    return (
      <Card className="border-[#FECACA]">
        <CardHeader title="Scoring failed" />
        <div className="px-5 py-4">
          <p className="text-[12.5px] leading-relaxed text-ink">{error}</p>
          <p className="mt-3 text-[11.5px] text-muted">
            If this is a connection error, start the API:{" "}
            <span className="font-mono">uv run uvicorn api.main:app --port 8000</span>
          </p>
        </div>
      </Card>
    );
  }

  if (!result) {
    return (
      <Card>
        <CardHeader title="Result" hint="Waiting for a claim." />
        <div className="px-5 py-4">
          <p className="text-[12.5px] leading-relaxed text-muted">
            Fill the form and press <span className="font-semibold text-ink">Score claim</span>. The
            score, the rule signals and the top drivers appear here.
          </p>
          <div className="mt-4 grid grid-cols-2 gap-3 border-t border-line pt-3 text-[11.5px]">
            {[
              ["Bands", "0.35 / 0.65"],
              ["Rules", "4 SIU checks"],
              ["Drivers", "top 12"],
              ["Model", "XGBoost"],
            ].map(([label, value]) => (
              <div key={label}>
                <p className="text-muted">{label}</p>
                <p className="mt-0.5 font-semibold">{value}</p>
              </div>
            ))}
          </div>
        </div>
      </Card>
    );
  }

  const uplift = result.fraud_probability - result.base_fraud_probability;
  const tone = SCORE_TONE[result.risk_level];
  const drivers = result.top_features ?? [];
  const fraudDrivers = drivers.filter((item) => item.contribution > 0).length;

  return (
    <div className="space-y-4">
      <Card className={`overflow-hidden transition-colors duration-300 ${tone.card}`}>
        <div className={`bg-gradient-to-b ${tone.wash} to-white px-5 pb-5 pt-4`}>
          <div className="flex items-center justify-between gap-3">
            <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-muted">Fraud score</p>
            <RiskBadge risk={result.risk_level} size="lg" />
          </div>
          <p className="mt-3 text-[36px] font-semibold leading-none tracking-[-0.02em]">
            {(result.fraud_probability * 100).toFixed(1)}
            <span className="ml-1 text-[16px] font-medium text-muted">%</span>
          </p>
          <p className="mt-1.5 text-[11.5px] text-muted">
            raw {result.fraud_probability.toFixed(4)} · {fraudDrivers} of {drivers.length} drivers raise
            risk
          </p>
          <div className="mt-4">
            <ScoreSpectrum value={result.fraud_probability} />
          </div>
          <dl className="mt-4 grid grid-cols-2 gap-x-3 gap-y-2.5 border-t border-line pt-3 text-[12px]">
            <div>
              <dt className="text-muted">Model score</dt>
              <dd className="font-semibold tabular-nums">{result.base_fraud_probability.toFixed(4)}</dd>
            </div>
            <div>
              <dt className="text-muted">Rule uplift</dt>
              <dd className="font-semibold tabular-nums">
                {uplift > 0.00005 ? `+${uplift.toFixed(4)}` : "none"}
              </dd>
            </div>
            <div>
              <dt className="text-muted">Prediction</dt>
              <dd className="font-semibold">{result.prediction}</dd>
            </div>
            <div>
              <dt className="text-muted">Queue</dt>
              <dd className="font-semibold">
                {result.risk_level === "High"
                  ? "Investigator"
                  : result.risk_level === "Medium"
                    ? "SIU triage"
                    : "Auto-approve"}
              </dd>
            </div>
          </dl>
        </div>
        <ReportButtons claim={claim} />
      </Card>

      <Card>
        <CardHeader
          title="Rule signals"
          hint="Rules that changed the model score."
          right={
            <span className="text-[11px] tabular-nums text-muted">{result.rule_signals.length} fired</span>
          }
        />
        <div className="px-5 py-3.5">
          {result.rule_signals.length === 0 ? (
            <p className="text-[12.5px] text-muted">No business rule fired for this claim.</p>
          ) : (
            <ul className="space-y-2">
              {result.rule_signals.map((signal) => (
                <li key={signal} className="flex gap-2 text-[12.5px] leading-snug">
                  <span className="mt-1.5 size-1.5 shrink-0 rounded-full bg-[#B45309]" />
                  <span>{signal}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </Card>

      <ShapDrivers features={result.top_features} />
    </div>
  );
}

export default function Predict() {
  const [form, setForm] = useState<FormState>(() => toForm(DEFAULT_CLAIM));
  const [result, setResult] = useState<Prediction | null>(null);
  const [scoredClaim, setScoredClaim] = useState<ClaimPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [touched, setTouched] = useState(false);
  const resultRef = useRef<HTMLDivElement>(null);

  const set = (key: string, value: string) => {
    setForm((previous) => ({ ...previous, [key]: value }));
    setResult(null);
    setScoredClaim(null);
    setError(null);
  };

  const loadPreset = (claim: ClaimPayload) => {
    setForm(toForm(claim));
    setResult(null);
    setScoredClaim(null);
    setError(null);
    setTouched(false);
  };

  const errors = useMemo(() => validate(form), [form]);
  const numbers = useMemo(
    () => Object.fromEntries(NUMERIC_KEYS.map((key) => [key, Number(form[key] || 0)])),
    [form],
  );
  const componentTotal = numbers.injury_claim + numbers.property_claim + numbers.vehicle_claim;
  const computedBind = bindDate(form.incident_date, numbers.months_as_customer);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setTouched(true);
    if (errors.length > 0) return;

    setLoading(true);
    setError(null);
    try {
      const payload = buildPayload(form);
      const data = await fetchPrediction(payload, 12);
      setResult(data);
      setScoredClaim(payload);
      if (window.innerWidth < 1024) {
        requestAnimationFrame(() =>
          resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }),
        );
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unknown error.");
    } finally {
      setLoading(false);
    }
  }

  const blocked = errors.length > 0 && touched;

  return (
    <div>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[22px] font-semibold tracking-tight">Score a claim</h1>
          <p className="mt-1 text-[13px] text-muted">
            Enter the claim, then read the model score, the rule signals and the SHAP drivers.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-[11.5px] text-muted">Preset</span>
          <button
            type="button"
            onClick={() => loadPreset(DEFAULT_CLAIM)}
            className="rounded-md border border-line-strong bg-surface px-2.5 py-1.5 text-[12px] font-medium transition-colors hover:bg-slate-50"
          >
            Genuine profile
          </button>
          <button
            type="button"
            onClick={() => loadPreset(SUSPICIOUS_CLAIM)}
            className="rounded-md border border-line-strong bg-surface px-2.5 py-1.5 text-[12px] font-medium transition-colors hover:bg-slate-50"
          >
            Suspicious profile
          </button>
        </div>
      </div>

      <form onSubmit={submit} className="mt-5 grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_390px]">
        <div>
          <QuickJumps />

          <div className="space-y-4">
            <Card id="policy" className="scroll-mt-[124px]">
              <CardHeader title="Policy and customer" tint />
              <div className="grid gap-3.5 px-5 py-4 sm:grid-cols-2 lg:grid-cols-3">
                <Field label="Age">
                  <TextInput type="number" min={18} max={100} value={form.age} onChange={(v) => set("age", v)} />
                </Field>
                <Field label="Months as customer">
                  <TextInput
                    type="number"
                    min={0}
                    value={form.months_as_customer}
                    onChange={(v) => set("months_as_customer", v)}
                  />
                </Field>
                <Field label="Policy state">
                  <Select
                    value={form.policy_state}
                    options={OPTIONS.policy_state}
                    onChange={(v) => set("policy_state", v)}
                  />
                </Field>
                <Field label="Coverage limit" hint="Combined single limit, per person / per accident.">
                  <Select
                    value={form.policy_csl}
                    options={OPTIONS.policy_csl}
                    onChange={(v) => set("policy_csl", v)}
                  />
                </Field>
                <Field label="Deductible ($)">
                  <Select
                    value={form.policy_deductable}
                    options={["500", "1000", "2000"]}
                    onChange={(v) => set("policy_deductable", v)}
                  />
                </Field>
                <Field label="Annual premium ($)">
                  <TextInput
                    type="number"
                    min={0}
                    step={0.01}
                    value={form.policy_annual_premium}
                    onChange={(v) => set("policy_annual_premium", v)}
                  />
                </Field>
                <Field label="Sex">
                  <Select
                    value={form.insured_sex}
                    options={OPTIONS.insured_sex}
                    onChange={(v) => set("insured_sex", v)}
                  />
                </Field>
                <Field label="Education">
                  <Select
                    value={form.insured_education_level}
                    options={OPTIONS.insured_education_level}
                    onChange={(v) => set("insured_education_level", v)}
                  />
                </Field>
                <Field label="Occupation">
                  <Select
                    value={form.insured_occupation}
                    options={OPTIONS.insured_occupation}
                    onChange={(v) => set("insured_occupation", v)}
                  />
                </Field>
                <Field label="Relationship">
                  <Select
                    value={form.insured_relationship}
                    options={OPTIONS.insured_relationship}
                    onChange={(v) => set("insured_relationship", v)}
                  />
                </Field>
              </div>
            </Card>

            <Card id="incident" className="scroll-mt-[124px]">
              <CardHeader title="Incident" hint={`Policy bind date (derived): ${computedBind || "—"}`} tint />
              <div className="grid gap-3.5 px-5 py-4 sm:grid-cols-2 lg:grid-cols-3">
                <Field label="Incident date">
                  <TextInput type="date" value={form.incident_date} onChange={(v) => set("incident_date", v)} />
                </Field>
                <Field label="Hour of day">
                  <TextInput
                    type="number"
                    min={0}
                    max={23}
                    value={form.incident_hour_of_the_day}
                    onChange={(v) => set("incident_hour_of_the_day", v)}
                  />
                </Field>
                <Field label="Incident type">
                  <Select
                    value={form.incident_type}
                    options={OPTIONS.incident_type}
                    onChange={(v) => set("incident_type", v)}
                  />
                </Field>
                <Field label="Collision type">
                  <Select
                    value={form.collision_type}
                    options={OPTIONS.collision_type}
                    display={displayOption}
                    onChange={(v) => set("collision_type", v)}
                  />
                </Field>
                <Field label="Severity">
                  <Select
                    value={form.incident_severity}
                    options={OPTIONS.incident_severity}
                    onChange={(v) => set("incident_severity", v)}
                  />
                </Field>
                <Field label="Authorities contacted">
                  <Select
                    value={form.authorities_contacted}
                    options={OPTIONS.authorities_contacted}
                    onChange={(v) => set("authorities_contacted", v)}
                  />
                </Field>
                <Field label="Incident state">
                  <Select
                    value={form.incident_state}
                    options={OPTIONS.incident_state}
                    onChange={(v) => set("incident_state", v)}
                  />
                </Field>
                <Field label="Incident city">
                  <Select
                    value={form.incident_city}
                    options={OPTIONS.incident_city}
                    onChange={(v) => set("incident_city", v)}
                  />
                </Field>
                <Field label="Vehicles involved">
                  <TextInput
                    type="number"
                    min={1}
                    max={4}
                    value={form.number_of_vehicles_involved}
                    onChange={(v) => set("number_of_vehicles_involved", v)}
                  />
                </Field>
              </div>
            </Card>

            <Card id="damage" className="scroll-mt-[124px]">
              <CardHeader title="Damage, documents and vehicle" tint />
              <div className="grid gap-3.5 px-5 py-4 sm:grid-cols-2 lg:grid-cols-3">
                <Field label="Property damage">
                  <Select
                    value={form.property_damage}
                    options={OPTIONS.property_damage}
                    display={displayOption}
                    onChange={(v) => set("property_damage", v)}
                  />
                </Field>
                <Field label="Police report">
                  <Select
                    value={form.police_report_available}
                    options={OPTIONS.police_report_available}
                    display={displayOption}
                    onChange={(v) => set("police_report_available", v)}
                  />
                </Field>
                <Field label="Witnesses">
                  <TextInput
                    type="number"
                    min={0}
                    max={3}
                    value={form.witnesses}
                    onChange={(v) => set("witnesses", v)}
                  />
                </Field>
                <Field label="Bodily injuries">
                  <TextInput
                    type="number"
                    min={0}
                    max={2}
                    value={form.bodily_injuries}
                    onChange={(v) => set("bodily_injuries", v)}
                  />
                </Field>
                <Field
                  label="Vehicle year"
                  hint={`Vehicle age: ${(new Date(form.incident_date).getFullYear() || 0) - numbers.auto_year} years`}
                >
                  <TextInput
                    type="number"
                    min={1980}
                    max={2030}
                    value={form.auto_year}
                    onChange={(v) => set("auto_year", v)}
                  />
                </Field>
              </div>
            </Card>

            <Card id="amounts" className="scroll-mt-[124px]">
              <CardHeader
                title="Claim amounts"
                hint="The four amounts must agree, or the API rejects the claim."
                tint
              />
              <div className="grid gap-3.5 px-5 py-4 sm:grid-cols-2 lg:grid-cols-4">
                <Field label="Total claim ($)">
                  <TextInput
                    type="number"
                    min={0}
                    step={0.01}
                    value={form.total_claim_amount}
                    onChange={(v) => set("total_claim_amount", v)}
                  />
                </Field>
                <Field label="Injury ($)">
                  <TextInput
                    type="number"
                    min={0}
                    step={0.01}
                    value={form.injury_claim}
                    onChange={(v) => set("injury_claim", v)}
                  />
                </Field>
                <Field label="Property ($)">
                  <TextInput
                    type="number"
                    min={0}
                    step={0.01}
                    value={form.property_claim}
                    onChange={(v) => set("property_claim", v)}
                  />
                </Field>
                <Field label="Vehicle ($)">
                  <TextInput
                    type="number"
                    min={0}
                    step={0.01}
                    value={form.vehicle_claim}
                    onChange={(v) => set("vehicle_claim", v)}
                  />
                </Field>
              </div>
              <AmountSplit numbers={numbers} />
              <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border-t border-line bg-[#F8FAFC] px-5 py-2.5 text-[12px] text-muted">
                <span className="tabular-nums">
                  Components total <span className="font-semibold text-ink">{money(componentTotal)}</span>
                </span>
                <button
                  type="button"
                  onClick={() => set("total_claim_amount", String(componentTotal))}
                  className="text-[12px] font-medium text-navy underline decoration-navy/30 underline-offset-2 hover:decoration-navy"
                >
                  Set total from components
                </button>
              </div>
            </Card>

            {blocked && (
              <div className="rounded-md border border-[#FECACA] bg-[#FEF2F2] px-4 py-3">
                <p className="text-[12px] font-semibold text-[#B91C1C]">Fix these before scoring</p>
                <ul className="mt-1 space-y-0.5 text-[12px] text-[#B91C1C]">
                  {errors.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="flex items-center justify-between gap-4">
              <p className="text-[11.5px] text-muted">
                Scores are model output plus SIU rules. Not a final claim decision.
              </p>
              <button
                type="submit"
                disabled={loading}
                className="shrink-0 whitespace-nowrap rounded-md bg-navy px-4 py-2 text-[13px] font-semibold text-white transition-colors hover:bg-[#172f70] disabled:cursor-not-allowed disabled:opacity-60"
              >
                {loading ? "Scoring…" : "Score claim"}
              </button>
            </div>
          </div>
        </div>

        <div ref={resultRef} className="scroll-mt-[124px] lg:sticky lg:top-[104px]">
          <ResultPanel result={result} claim={scoredClaim} loading={loading} error={error} />
        </div>
      </form>
    </div>
  );
}
