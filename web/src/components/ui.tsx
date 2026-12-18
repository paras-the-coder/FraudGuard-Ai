import type { ReactNode } from "react";

import type { RiskLevel } from "../lib/api";

export function Card({
  children,
  className = "",
  id,
}: {
  children: ReactNode;
  className?: string;
  id?: string;
}) {
  return (
    <section id={id} className={`card ${className}`}>
      {children}
    </section>
  );
}

export function CardHeader({
  title,
  hint,
  right,
  tint = false,
}: {
  title: string;
  hint?: string;
  right?: ReactNode;
  tint?: boolean;
}) {
  return (
    <header
      className={`flex items-start justify-between gap-4 rounded-t-[7px] border-b border-line px-5 py-3 ${
        tint ? "bg-[#F1F5F9]" : ""
      }`}
    >
      <div>
        <h2 className="text-[13px] font-semibold text-ink">{title}</h2>
        {hint && <p className="mt-0.5 text-[12px] leading-snug text-muted">{hint}</p>}
      </div>
      {right}
    </header>
  );
}

export function Field({
  label,
  hint,
  error,
  children,
}: {
  label: string;
  hint?: string;
  error?: string;
  children: ReactNode;
}) {
  return (
    <label className="block">
      <span className="label">{label}</span>
      <div className="mt-1.5">{children}</div>
      {error ? (
        <p className="mt-1 text-[11px] text-[#b91c1c]">{error}</p>
      ) : (
        hint && <p className="mt-1 text-[11px] text-muted">{hint}</p>
      )}
    </label>
  );
}

export function Select({
  value,
  onChange,
  options,
  display = (option: string) => option,
  disabled,
}: {
  value: string;
  onChange: (value: string) => void;
  options: readonly string[];
  display?: (option: string) => string;
  disabled?: boolean;
}) {
  return (
    <select
      className="field-input"
      value={value}
      disabled={disabled}
      onChange={(event) => onChange(event.target.value)}
    >
      {options.map((option) => (
        <option key={option} value={option}>
          {display(option)}
        </option>
      ))}
    </select>
  );
}

export function TextInput({
  value,
  onChange,
  type = "text",
  min,
  max,
  step,
  disabled,
}: {
  value: string | number;
  onChange: (value: string) => void;
  type?: "text" | "number" | "date";
  min?: number;
  max?: number;
  step?: number;
  disabled?: boolean;
}) {
  return (
    <input
      className="field-input tabular-nums"
      type={type}
      value={value}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      onChange={(event) => onChange(event.target.value)}
    />
  );
}

const RISK_STYLE: Record<RiskLevel, string> = {
  High: "bg-[#FEF2F2] text-[#B91C1C] border-[#FECACA]",
  Medium: "bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]",
  Low: "bg-[#F0FDF4] text-[#15803D] border-[#BBF7D0]",
};

export function RiskBadge({ risk, size = "md" }: { risk: RiskLevel; size?: "md" | "lg" }) {
  const label = risk === "Low" ? "Genuine" : risk === "Medium" ? "Monitor" : "High risk";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-semibold ${RISK_STYLE[risk]} ${
        size === "lg" ? "px-3 py-1 text-[13px]" : "px-2 py-0.5 text-[11px]"
      }`}
    >
      <span className="size-1.5 rounded-full bg-current" />
      {label}
    </span>
  );
}

export function Stat({
  label,
  value,
  note,
}: {
  label: string;
  value: string;
  note?: string;
}) {
  return (
    <div className="card px-4 py-3.5">
      <p className="label">{label}</p>
      <p className="mt-1.5 text-[22px] font-semibold leading-none tracking-tight tabular-nums">{value}</p>
      {note && <p className="mt-1.5 text-[11.5px] text-muted">{note}</p>}
    </div>
  );
}
