import { useMemo, useState } from "react";

import { Card, CardHeader, RiskBadge } from "../components/ui";
import type { BatchPrediction, Prediction } from "../lib/api";
import { fetchBatchPredictions } from "../lib/api";
import { parseCsv, rowsToClaims, toCsv, type BatchRow } from "../lib/batch";

type Filter = "all" | "High" | "Medium" | "Low";

const money = (value: number) =>
  value.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });

const FILTERS: { key: Filter; label: string }[] = [
  { key: "all", label: "All" },
  { key: "High", label: "High" },
  { key: "Medium", label: "Medium" },
  { key: "Low", label: "Low" },
];

interface ScoredRow extends BatchRow {
  prediction: Prediction;
}

function Summary({ batch }: { batch: BatchPrediction }) {
  const items = [
    { label: "Claims scored", value: batch.total },
    { label: "High risk", value: batch.high_risk },
    { label: "Medium", value: batch.medium_risk },
    { label: "Low", value: batch.low_risk },
  ];
  return (
    <dl className="grid grid-cols-2 divide-line border-b border-line sm:grid-cols-4 sm:divide-x">
      {items.map((item) => (
        <div key={item.label} className="px-5 py-3">
          <dt className="label">{item.label}</dt>
          <dd className="mt-1 text-[20px] font-semibold leading-none tabular-nums">
            {item.value.toLocaleString("en-US")}
          </dd>
        </div>
      ))}
    </dl>
  );
}

export default function Batch() {
  const [fileName, setFileName] = useState<string | null>(null);
  const [rows, setRows] = useState<BatchRow[]>([]);
  const [batch, setBatch] = useState<BatchPrediction | null>(null);
  const [filter, setFilter] = useState<Filter>("all");
  const [error, setError] = useState<string | null>(null);
  const [skipped, setSkipped] = useState<string[]>([]);
  const [progress, setProgress] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const scored = useMemo<ScoredRow[]>(() => {
    if (!batch) return [];
    return rows
      .map((row, index) => ({ ...row, prediction: batch.predictions[index] }))
      .filter((row): row is ScoredRow => Boolean(row.prediction))
      .sort((a, b) => b.prediction.fraud_probability - a.prediction.fraud_probability);
  }, [batch, rows]);

  const counts = useMemo(() => {
    const tally = { all: scored.length, High: 0, Medium: 0, Low: 0 };
    for (const row of scored) tally[row.prediction.risk_level] += 1;
    return tally;
  }, [scored]);

  const visible = filter === "all" ? scored : scored.filter((row) => row.prediction.risk_level === filter);
  const busy = progress !== null;

  function reset() {
    setBatch(null);
    setRows([]);
    setFilter("all");
    setError(null);
    setSkipped([]);
  }

  function readFile(file: File) {
    if (!/\.csv$/i.test(file.name) && file.type !== "text/csv") {
      reset();
      setFileName(file.name);
      setError("That is not a CSV file. Choose a file that ends with .csv.");
      return;
    }

    reset();
    setFileName(file.name);
    const reader = new FileReader();

    reader.onload = () => {
      try {
        const parsed = parseCsv(String(reader.result ?? ""));
        if (parsed.rows.length === 0) {
          setError("This file has no claim rows under the header.");
          return;
        }
        const { claims, errors } = rowsToClaims(parsed.rows);
        setSkipped(errors);
        if (claims.length === 0) {
          setError(
            `No row in this file can be scored: ${errors.slice(0, 6).join("; ")}` +
              (errors.length > 6 ? `; and ${errors.length - 6} more.` : "."),
          );
          return;
        }
        setRows(claims);
        setError(null);
      } catch {
        setError("This file is not valid CSV text.");
      }
    };

    reader.onerror = () => setError("The browser could not read this file.");
    reader.readAsText(file);
  }

  async function score() {
    if (rows.length === 0) return;
    setError(null);
    setProgress(`Scoring 0 of ${rows.length}…`);
    try {
      const result = await fetchBatchPredictions(
        rows.map((row) => row.claim),
        (done, total) => setProgress(`Scoring ${Math.min(done, total)} of ${total}…`),
      );
      setBatch(result);
      setFilter("all");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unknown error.");
    } finally {
      setProgress(null);
    }
  }

  function download() {
    if (!batch) return;
    const headers = [
      "row",
      "policy_number",
      "total_claim_amount",
      "fraud_probability",
      "risk_level",
      "prediction",
      "rule_signals",
    ];
    const body = scored.map((row) => [
      row.line,
      row.original.policy_number ?? "",
      row.original.total_claim_amount ?? "",
      row.prediction.fraud_probability.toFixed(4),
      row.prediction.risk_level,
      row.prediction.prediction,
      row.prediction.rule_signals.join(" | "),
    ]);
    const blob = new Blob([toCsv(headers, body)], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "fraudguard_batch_predictions.csv";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <div>
      <div className="max-w-[62ch]">
        <h1 className="text-[22px] font-semibold tracking-tight">Batch scoring</h1>
        <p className="mt-1 text-[13px] leading-relaxed text-muted">
          Upload a CSV of raw claims to score a whole book at once. Large files are split into calls of
          500 rows.{" "}
          <span className="font-mono text-[12px] text-ink">data/insurance_claims.csv</span> works as a
          template.
        </p>
      </div>

      <div className="mt-5 space-y-4">
        <Card>
          <CardHeader title="Claims file" hint="Raw claim columns, one claim per row." tint />
          <div className="px-5 py-4">
            <label
              onDragOver={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault();
                setDragging(false);
                const file = event.dataTransfer.files?.[0];
                if (file) readFile(file);
              }}
              className={`flex cursor-pointer flex-col items-center gap-2 rounded-md border border-dashed px-4 py-8 text-center transition-colors focus-within:border-navy ${
                dragging ? "border-navy bg-navy-soft/60" : "border-line-strong bg-[#F8FAFC] hover:border-[#94A3B8]"
              }`}
            >
              <p className="text-[13px] font-medium">
                {fileName ?? "Drop a CSV here, or click to choose a file"}
              </p>
              <p className="text-[11.5px] text-muted">
                {rows.length > 0
                  ? `${rows.length.toLocaleString("en-US")} claims ready to score`
                  : "Any file size — calls go out 500 rows at a time. Dates can be m/d/yyyy or yyyy-mm-dd."}
              </p>
              <input
                type="file"
                accept=".csv,text/csv"
                className="sr-only"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) readFile(file);
                  event.target.value = "";
                }}
              />
            </label>

            {error && (
              <div className="mt-3 rounded-md border border-[#FECACA] bg-[#FEF2F2] px-4 py-3">
                <p className="text-[12px] font-semibold text-[#B91C1C]">This file was not scored</p>
                <p className="mt-1 text-[12px] leading-relaxed text-[#B91C1C]">{error}</p>
              </div>
            )}

            {skipped.length > 0 && !error && (
              <div className="mt-3 rounded-md border border-[#FDE68A] bg-[#FFFBEB] px-4 py-3">
                <p className="text-[12px] font-semibold text-[#B45309]">
                  {skipped.length} row{skipped.length === 1 ? " was" : "s were"} skipped
                </p>
                <ul className="mt-1 space-y-0.5 text-[12px] leading-relaxed text-[#B45309]">
                  {skipped.slice(0, 4).map((message) => (
                    <li key={message}>{message}</li>
                  ))}
                </ul>
                {skipped.length > 4 && (
                  <p className="mt-1 text-[11.5px] text-[#B45309]">
                    and {skipped.length - 4} more. Fix the file to score{" "}
                    {skipped.length === 1 ? "that claim" : "those claims"}.
                  </p>
                )}
              </div>
            )}

            <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
              <p className="text-[11.5px] text-muted">
                {batch
                  ? `Scored ${batch.total.toLocaleString("en-US")} claims from ${fileName}.`
                  : "Rows with a broken amount, date or vehicle year are skipped and listed here."}
              </p>
              <button
                type="button"
                onClick={score}
                disabled={rows.length === 0 || busy}
                className="shrink-0 whitespace-nowrap rounded-md bg-navy px-4 py-2 text-[13px] font-semibold text-white transition-colors hover:bg-[#172f70] disabled:cursor-not-allowed disabled:opacity-60"
              >
                {busy ? progress : rows.length > 0 ? `Score ${rows.length.toLocaleString("en-US")} claims` : "Score claims"}
              </button>
            </div>
          </div>
        </Card>

        {batch && (
          <Card>
            <CardHeader
              title="Results"
              hint="Sorted by final score, highest first."
              tint
              right={
                <button
                  type="button"
                  onClick={download}
                  className="shrink-0 whitespace-nowrap rounded-md border border-line-strong bg-surface px-2.5 py-1.5 text-[12px] font-medium transition-colors hover:bg-slate-50"
                >
                  Download CSV
                </button>
              }
            />
            <Summary batch={batch} />

            <div className="flex flex-wrap items-center gap-1 border-b border-line px-4 py-2">
              {FILTERS.map((item) => {
                const isActive = filter === item.key;
                return (
                  <button
                    key={item.key}
                    type="button"
                    onClick={() => setFilter(item.key)}
                    aria-pressed={isActive}
                    className={`whitespace-nowrap rounded px-2.5 py-1 text-[12px] font-medium transition-colors ${
                      isActive ? "bg-navy text-white" : "text-muted hover:bg-slate-100 hover:text-ink"
                    }`}
                  >
                    {item.label}
                    <span className={`ml-1.5 tabular-nums ${isActive ? "text-white/70" : "text-muted"}`}>
                      {counts[item.key]}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] border-collapse text-[12.5px]">
                <thead>
                  <tr className="border-b border-line text-left text-[10.5px] uppercase tracking-[0.06em] text-muted">
                    <th className="px-4 py-2 font-semibold">Row</th>
                    <th className="px-4 py-2 font-semibold">Policy</th>
                    <th className="px-4 py-2 text-right font-semibold">Claim</th>
                    <th className="px-4 py-2 text-right font-semibold">Score</th>
                    <th className="px-4 py-2 font-semibold">Risk</th>
                    <th className="px-4 py-2 text-right font-semibold">Rules</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {visible.map((row) => (
                    <tr key={row.line} className="hover:bg-[#F8FAFC]">
                      <td className="px-4 py-2 tabular-nums text-muted">{row.line}</td>
                      <td className="px-4 py-2 font-mono text-[11.5px]">{row.original.policy_number || "—"}</td>
                      <td className="px-4 py-2 text-right tabular-nums">
                        {money(Number(row.original.total_claim_amount || 0))}
                      </td>
                      <td className="px-4 py-2 text-right font-semibold tabular-nums">
                        {(row.prediction.fraud_probability * 100).toFixed(1)}%
                      </td>
                      <td className="px-4 py-2">
                        <RiskBadge risk={row.prediction.risk_level} />
                      </td>
                      <td className="px-4 py-2 text-right tabular-nums text-muted">
                        {row.prediction.rule_signals.length}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {visible.length === 0 && (
              <p className="px-5 py-6 text-center text-[12.5px] text-muted">
                No claim in this file falls in that band.
              </p>
            )}
          </Card>
        )}
      </div>
    </div>
  );
}
