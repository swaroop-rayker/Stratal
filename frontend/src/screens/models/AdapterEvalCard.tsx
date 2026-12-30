// SCR-11 Base-vs-Adapter evaluation card (EVAL-1.5, ADR-0034; G2 mockup M20-adapters-external_v1 Frame C):
// Renders side-by-side base vs adapter KPIs, paired delta + 95 % bootstrap CI, better/same/worse bar,
// and an explanatory note whenever the base classification/regression head was freshly initialized.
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
  const total = Math.max(1, report.better + report.same + report.worse);
  const pct = (n: number) => `${String((n / total) * 100)}%`;
  const baseVal = report.base[report.primary_metric];
  const adapterVal = report.adapter[report.primary_metric];
  const [ciLo, ciHi] = report.ci_95;

  return (
    <section className="card" aria-label="Base vs adapter evaluation" style={{ padding: "var(--sp-3)", display: "flex", flexDirection: "column", gap: "var(--sp-2)" }}>
      <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
        <h3 style={{ margin: 0, fontSize: "var(--fs-13)" }}>Base vs adapter</h3>
        <span className="req">EVAL-1.5</span>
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
        <span className="mono">{report.primary_metric} ({String(report.rows)} held-out rows)</span>
        <span>Base</span>
        <span className="mono">{fmtMetric(baseVal)}</span>
        <span>Adapter</span>
        <span className="mono"><b>{fmtMetric(adapterVal)}</b></span>
        <span>Paired delta (95% CI)</span>
        <span className="mono">
          <b>{fmtDelta(report.delta)}</b> [{fmtDelta(ciLo)}, {fmtDelta(ciHi)}]
        </span>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-1)" }}>
        <div
          className="stackbar"
          role="img"
          aria-label={`Better ${String(report.better)}, same ${String(report.same)}, worse ${String(report.worse)}`}
        >
          <i style={{ "--c": "var(--ok)", width: pct(report.better) } as CSSProperties} />
          <i style={{ "--c": "var(--border-strong)", width: pct(report.same) } as CSSProperties} />
          <i style={{ "--c": "var(--danger)", width: pct(report.worse) } as CSSProperties} />
        </div>
        <div className="note2" style={{ display: "flex", gap: "var(--sp-3)" }}>
          <span>Better: <b>{String(report.better)}</b></span>
          <span>Same: <b>{String(report.same)}</b></span>
          <span>Worse: <b>{String(report.worse)}</b></span>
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
