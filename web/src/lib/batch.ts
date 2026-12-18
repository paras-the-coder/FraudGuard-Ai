import type { ClaimPayload } from "./api";

/** Text columns that accept the dataset marker "?" for an unknown value. */
const UNKNOWN_TEXT_KEYS = ["collision_type", "property_damage", "police_report_available"] as const;

const NUMBER_KEYS = [
  "months_as_customer",
  "age",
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

const TEXT_KEYS = [
  "policy_state",
  "insured_sex",
  "insured_education_level",
  "insured_occupation",
  "insured_relationship",
  "incident_type",
  "incident_severity",
  "authorities_contacted",
  "incident_state",
  "incident_city",
] as const;

export interface ParsedCsv {
  headers: string[];
  rows: Record<string, string>[];
}

export interface BatchRow {
  /** 1-based data row number, header excluded. */
  line: number;
  original: Record<string, string>;
  claim: ClaimPayload;
}

/** Parse RFC 4180 style CSV text: quoted fields, escaped quotes, CRLF, BOM. */
export function parseCsv(text: string): ParsedCsv {
  const clean = text.replace(/^\uFEFF/, "");
  const records: string[][] = [];
  let record: string[] = [];
  let field = "";
  let quoted = false;

  for (let i = 0; i < clean.length; i += 1) {
    const char = clean[i];

    if (quoted) {
      if (char === '"') {
        if (clean[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          quoted = false;
        }
      } else {
        field += char;
      }
      continue;
    }

    if (char === '"') {
      quoted = true;
    } else if (char === ",") {
      record.push(field);
      field = "";
    } else if (char === "\n" || char === "\r") {
      if (char === "\r" && clean[i + 1] === "\n") i += 1;
      record.push(field);
      records.push(record);
      record = [];
      field = "";
    } else {
      field += char;
    }
  }

  if (field.length > 0 || record.length > 0) {
    record.push(field);
    records.push(record);
  }

  const nonEmpty = records.filter((row) => row.some((cell) => cell.trim() !== ""));
  if (nonEmpty.length === 0) return { headers: [], rows: [] };

  const headers = nonEmpty[0].map((header) => header.trim());
  const rows = nonEmpty.slice(1).map((cells) => {
    const row: Record<string, string> = {};
    headers.forEach((header, index) => {
      row[header] = (cells[index] ?? "").trim();
    });
    return row;
  });
  return { headers, rows };
}

export function toCsv(headers: string[], rows: (string | number)[][]): string {
  const escape = (cell: string | number) => {
    const text = String(cell);
    return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  return [headers, ...rows].map((row) => row.map(escape).join(",")).join("\r\n");
}

/** m/d/yyyy, yyyy-mm-dd and yyyy/mm/dd all become yyyy-mm-dd. */
function toIsoDate(value: string): string | null {
  const text = value.trim();
  if (!text) return null;
  let year: number;
  let month: number;
  let day: number;

  const iso = /^(\d{4})-(\d{1,2})-(\d{1,2})$/.exec(text);
  const slashYearLast = /^(\d{1,2})\/(\d{1,2})\/(\d{4})$/.exec(text);
  const slashYearFirst = /^(\d{4})\/(\d{1,2})\/(\d{1,2})$/.exec(text);

  if (iso) {
    [year, month, day] = [Number(iso[1]), Number(iso[2]), Number(iso[3])];
  } else if (slashYearLast) {
    [month, day, year] = [Number(slashYearLast[1]), Number(slashYearLast[2]), Number(slashYearLast[3])];
  } else if (slashYearFirst) {
    [year, month, day] = [Number(slashYearFirst[1]), Number(slashYearFirst[2]), Number(slashYearFirst[3])];
  } else {
    return null;
  }

  const date = new Date(Date.UTC(year, month - 1, day));
  if (date.getUTCFullYear() !== year || date.getUTCMonth() !== month - 1 || date.getUTCDate() !== day) {
    return null;
  }
  return `${year}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

function toNumber(value: string): number {
  const clean = value.replace(/[$,\s]/g, "");
  return clean === "" ? Number.NaN : Number(clean);
}

function coverageLimit(row: Record<string, string>): string {
  const csl = (row.policy_csl ?? "").trim();
  if (/^\d+\/\d+$/.test(csl)) return csl;
  const person = toNumber(row.csl_per_person ?? "250");
  const accident = toNumber(row.csl_per_accident ?? "500");
  const safe = (value: number, fallback: number) => (Number.isFinite(value) && value > 0 ? Math.round(value) : fallback);
  return `${safe(person, 250)}/${safe(accident, 500)}`;
}

/** Turn one raw CSV row into a claim body, or list what stops it. */
function buildRow(row: Record<string, string>, line: number): BatchRow | string[] {
  const problems: string[] = [];
  const claim: Record<string, unknown> = {};

  for (const key of NUMBER_KEYS) {
    if (!(key in row)) {
      problems.push(`missing column "${key}"`);
      continue;
    }
    const value = toNumber(row[key]);
    if (!Number.isFinite(value)) {
      problems.push(`"${key}" is not a number (row ${line})`);
      continue;
    }
    claim[key] = value;
  }

  for (const key of TEXT_KEYS) {
    if (!(key in row)) {
      problems.push(`missing column "${key}"`);
      continue;
    }
    claim[key] = row[key];
  }

  for (const key of UNKNOWN_TEXT_KEYS) {
    if (!(key in row)) {
      problems.push(`missing column "${key}"`);
      continue;
    }
    claim[key] = row[key] === "" ? "?" : row[key];
  }

  claim.policy_csl = coverageLimit(row);

  const incident = toIsoDate(row.incident_date ?? "");
  if (!incident) {
    problems.push(`"incident_date" is not a valid date (row ${line})`);
  } else {
    claim.incident_date = incident;
  }

  const months = Number(claim.months_as_customer);
  let bind = toIsoDate(row.policy_bind_date ?? "");
  if (!bind && incident && Number.isFinite(months)) {
    const date = new Date(`${incident}T00:00:00Z`);
    date.setUTCDate(date.getUTCDate() - Math.max(Math.round(months * 30.4375), 0));
    bind = date.toISOString().slice(0, 10);
  }
  if (!bind) problems.push(`"policy_bind_date" is missing and cannot be derived (row ${line})`);
  else claim.policy_bind_date = bind;

  if (problems.length > 0) return problems;

  const numbers = claim as Record<string, number>;
  if (numbers.total_claim_amount <= 0) problems.push(`total claim must be above zero (row ${line})`);
  if (numbers.policy_annual_premium <= 0) problems.push(`annual premium must be above zero (row ${line})`);

  const components = numbers.injury_claim + numbers.property_claim + numbers.vehicle_claim;
  if (Math.abs(numbers.total_claim_amount - components) > 100) {
    problems.push(`claim amounts do not add up to the total (row ${line})`);
  }

  const incidentYear = Number(String(claim.incident_date).slice(0, 4));
  if (numbers.auto_year > incidentYear) problems.push(`vehicle year is later than the incident (row ${line})`);
  if (String(claim.policy_bind_date) > String(claim.incident_date)) {
    problems.push(`policy bind date is after the incident (row ${line})`);
  }

  if (problems.length > 0) return problems;
  return { line, original: row, claim: claim as unknown as ClaimPayload };
}

/** Convert every CSV row. Returns the good rows and one message per bad row. */
export function rowsToClaims(rows: Record<string, string>[]): { claims: BatchRow[]; errors: string[] } {
  const claims: BatchRow[] = [];
  const errors: string[] = [];
  rows.forEach((row, index) => {
    const built = buildRow(row, index + 1);
    if (Array.isArray(built)) errors.push(...built);
    else claims.push(built);
  });
  return { claims, errors };
}
