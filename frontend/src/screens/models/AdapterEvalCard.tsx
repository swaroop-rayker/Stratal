// SCR-11 Base-vs-Adapter & Remote Evaluation card (EVAL-1.5, EVAL-1.6; ADR-0034, ADR-0035;
// G2 mockups M20-adapters-external_v1 Frame C & M21-remote-compute_v2 Frame C).
import type { CSSProperties } from "react";

import { type AdapterEvalReport, useAdapterEvalReports } from "../../api/externalModels";
import { Badge, Icon, Skeleton } from "../../components/ui";

function fmtMetric(val: unknown): string {
  return typeof val === "number" && Number.isFinite(val) ? val.toFixed(4) : "—";
}

function fmtDelta(delta: number): string {
  const sign = delta > 0 ? "+" : "";
  return `${sign}${delta.toFixed(4)}`;
}

export function AdapterEvalView({ report }: { report: AdapterEvalReport["report"] }) {
  const prov = report.provenance;
  const isRemote = Boolean(prov?.computed_remotely);
  const spot = prov?.spot_check;

  // Remote-only EVAL-1.6 report (locally recomputed metrics + provenance + spot-check status).
  if (isRemote && !report.base && report.metrics) {
    const m = report.metrics;
    const rowsScored = report.rows_scored ?? (typeof m.n === "number" ? m.n : 0);
    const kpiEntries = Object.entries(m).filter(
      ([k, v]) => typeof v === "number" && Number.isFinite(v) && k !== "n",
    );
    return (
      <section
        className="card"
        aria-label="Remote evaluation report"
        style={{ padding: "var(--sp-3)", display: "flex", flexDirection: "column", gap: "var(--sp-2)" }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", flexWrap: "wrap" }}>
          <h3 style={{ margin: 0, fontSize: "var(--fs-13)" }}>Remote test evaluation</h3>
          <span className="req">EVAL-1.6</span>
          <Badge tone="info">Computed remotely</Badge>
          {spot?.status === "passed" ? (
            <Badge tone="ok">
              Spot-check passed ({String(spot.matched_count ?? spot.sample_size ?? 0)}/{String(spot.sample_size ?? 0)})
            </Badge>
          ) : spot?.status === "skipped_too_large_for_local" ? (
            <Badge tone="warn">Not spot-checked · &gt; 6 GB local VRAM</Badge>
          ) : null}
        </div>

        <div className="kv">
          <span>Rows verified</span>
          <span className="mono">{rowsScored.toLocaleString()}</span>
          {kpiEntries.slice(0, 6).map(([k, v]) => (
            <span key={k} style={{ display: "contents" }}>
              <span>{k.replace(/_/g, " ")}</span>
              <span className="mono"><b>{fmtMetric(v)}</b></span>
            </span>
          ))}
        </div>

        <div className="callout info">
          <Icon name="info" />
          <span>
            <b>Provenance:</b> {prov?.gpu ?? "Remote GPU"} · <span className="mono">{prov?.precision ?? "fp16"}</span>
            {prov?.remote_run_id ? <> · <span className="mono">{prov.remote_run_id}</span></> : null}.
            {prov?.recomputed_locally ? " All row_keys verified and aggregate metrics recomputed locally from per_row.parquet." : ""}
          </span>
        </div>
      </section>
    );
  }

  // Standard EVAL-1.5 base-vs-adapter report (local or remote).
  const better = report.better ?? 0;
  const same = report.same ?? 0;
  const worse = report.worse ?? 0;
  const total = Math.max(1, better + same + worse);
  const pct = (n: number) => `${String((n / total) * 100)}%`;
  const primary = report.primary_metric ?? "accuracy";
  const baseVal = report.base?.[primary];
  const adapterVal = report.adapter?.[primary];
  const [ciLo, ciHi] = report.ci_95 ?? [0, 0];
  const delta = report.delta ?? 0;

  return (
    <section
      className="card"
      aria-label="Base vs adapter evaluation"
      style={{ padding: "var(--sp-3)", display: "flex", flexDirection: "column", gap: "var(--sp-2)" }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", flexWrap: "wrap" }}>
        <h3 style={{ margin: 0, fontSize: "var(--fs-13)" }}>Base vs adapter</h3>
        <span className="req">{isRemote ? "EVAL-1.5 · EVAL-1.6" : "EVAL-1.5"}</span>
        {isRemote ? <Badge tone="info">Computed remotely</Badge> : null}
        {isRemote && spot?.status === "passed" ? <Badge tone="ok">Spot-check passed</Badge> : null}
        {isRemote && spot?.status === "skipped_too_large_for_local" ? (
          <Badge tone="warn">Not spot-checked · &gt; 6 GB local VRAM</Badge>
        ) : null}
        <span className="spacer" />
        <Badge tone={report.improved ? "ok" : "warn"}>
          {report.improved ? "Improved" : "Not improved"}
        </Badge>
      </div>

      {report.base_head_untrained ? (
        <div className="callout info">
          <Icon name="info" />
          <span>
            The base model’s task head was freshly initialised for this dataset’s classes, so base
            accuracy reflects an untrained head before adapter fine-tuning.
          </span>
        </div>
      ) : null}

      <div className="kv">
        <span>Primary metric</span>
        <span className="mono">{primary} ({String(report.rows ?? report.rows_scored ?? 0)} held-out rows)</span>
        <span>Base</span>
        <span className="mono">{fmtMetric(baseVal)}</span>
        <span>Adapter</span>
        <span className="mono"><b>{fmtMetric(adapterVal)}</b></span>
        <span>Paired delta (95% CI)</span>
        <span className="mono">
          <b>{fmtDelta(delta)}</b> [{fmtDelta(ciLo)}, {fmtDelta(ciHi)}]
        </span>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-1)" }}>
        <div
          className="stackbar"
          role="img"
          aria-label={`Better ${String(better)}, same ${String(same)}, worse ${String(worse)}`}
        >
          <i style={{ "--c": "var(--ok)", width: pct(better) } as CSSProperties} />
          <i style={{ "--c": "var(--border-strong)", width: pct(same) } as CSSProperties} />
          <i style={{ "--c": "var(--danger)", width: pct(worse) } as CSSProperties} />
        </div>
        <div className="note2" style={{ display: "flex", gap: "var(--sp-3)" }}>
          <span>Better: <b>{String(better)}</b></span>
          <span>Same: <b>{String(same)}</b></span>
          <span>Worse: <b>{String(worse)}</b></span>
        </div>
      </div>
    </section>
  );
}

export function AdapterEvalCard({ versionId }: { versionId: string }) {
  const reports = useAdapterEvalReports(versionId);
  if (reports.isPending) return <Skeleton width={420} height={96} />;
  const latest = reports.data?.[0];
  if (!latest) return null;
  return <AdapterEvalView report={latest.report} />;
}
