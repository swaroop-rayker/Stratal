// SCR-06, the caption comparison (mockup M13-sheets_v1 frames B and C, G2 2026-12-01;
// LABEL-1.7; ADR-0025 rule 19): raw against refined captions of a refine version, by CLIP score
// against the same stored image vectors. Raw is a hatched outline and refined a filled bar: the
// pattern tells them apart. Differences are signed numbers in text colour: a higher CLIP score
// is a better match, not a success state.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useMemo } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";

import { ApiError, api, call, type Job, type Schemas } from "../../api/client";
import { useVersion } from "../../api/queries";
import { useFeedMessage } from "../../api/stream";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon, Progress, Skeleton, StatePill } from "../../components/ui";
import { clock, count, errorDetail, stagePercent } from "../../lib/format";
import { useCrumbs } from "../../shell/hooks";

type Distribution = Schemas["Distribution"];

interface Change {
  row_key: string;
  derived_sha256: string;
  caption: string;
  refined_caption: string;
  raw: number;
  refined: number;
  difference: number;
}
/** The report's body (stratal.eval.caption_report). */
export interface CaptionBody {
  version_id: string;
  clip: { model: string; revision: string; display: string };
  refine: { model: string; display: string };
  rows: { accepted: number; compared: number; not_refined: number; no_vector: number };
  comparison: {
    rows: number;
    mean_raw: number;
    mean_refined: number;
    difference: { estimate: number; low: number; high: number; confidence: number };
    improved: number;
    tied: number;
    worsened: number;
  };
  distributions: { raw: Distribution; refined: Distribution };
  largest: { improved: Change[]; worsened: Change[] };
  texts: { distinct: number; from_cache: number };
  seconds: number;
}

/** "+0.012" or "−0.003", with a real minus sign. */
export function signed(x: number, digits = 3): string {
  const text = Math.abs(x).toFixed(digits);
  return x < 0 && Number(text) !== 0 ? `−${text}` : `+${text}`;
}

export function verdict(d: { estimate: number; low: number; high: number }): string {
  if (d.low <= 0 && d.high >= 0) return "The interval contains 0: on this data neither kind of caption is shown to match its image better.";
  const better = d.low > 0 ? "refined" : "raw";
  return `The interval does not contain 0: on this data the ${better} captions match their images better.`;
}

const share = (n: number, of: number) => (of ? `${String(Math.round((100 * n) / of))} %` : "–");

function useCaptionReport(versionId: string, reportId: string | null) {
  return useQuery({
    queryKey: ["versions", versionId, "report", "caption_compare", reportId ?? "latest"],
    queryFn: async () => {
      try {
        return reportId
          ? await call(() => api.GET("/api/v1/reports/{report_id}", { params: { path: { report_id: Number(reportId) } } }))
          : await call(() =>
              api.GET("/api/v1/versions/{version_id}/reports/latest", { params: { path: { version_id: versionId }, query: { kind: "caption_compare" } } }),
            );
      } catch (error) {
        if (error instanceof ApiError && error.problem.status === 404 && /no .*report/i.test(error.problem.detail)) return null;
        throw error;
      }
    },
    retry: false,
  });
}

// ---------------------------------------------------------------------------- region 8

/** The interval against zero: an axis that holds both, on round tick steps. */
export function axisOf(low: number, high: number): { from: number; to: number; ticks: number[] } {
  const a = Math.min(0, low);
  const b = Math.max(0, high);
  const span = Math.max(b - a, 0.001);
  const step = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10].find((s) => span / s <= 5) ?? 20;
  const from = Math.floor(a / step - (a < 0 ? 0 : 0.5)) * step;
  const to = Math.ceil(b / step + (b > 0 ? 0 : 0.5)) * step;
  const ticks: number[] = [];
  for (let i = Math.round(from / step); i <= Math.round(to / step); i++) ticks.push(i * step);
  return { from: ticks[0] ?? from, to: ticks[ticks.length - 1] ?? to, ticks };
}

function IntervalBar({ d }: { d: CaptionBody["comparison"]["difference"] }) {
  const { from, to, ticks } = axisOf(d.low, d.high);
  const at = (x: number) => `${String(((x - from) / (to - from)) * 100)}%`;
  const digits = ticks.some((t) => Math.abs(t * 100 - Math.round(t * 100)) > 1e-9) ? 3 : 2;
  return (
    <div>
      <div
        className="rf-ci"
        role="img"
        aria-label={`The difference, ${signed(d.estimate)}, with its interval from ${signed(d.low)} to ${signed(d.high)}; zero is ${d.low <= 0 && d.high >= 0 ? "inside" : "outside"} it`}
      >
        <span className="ax" />
        <span className="zero" style={{ left: at(0) }} />
        <span className="bar" style={{ left: at(d.low), width: `${String(((d.high - d.low) / (to - from)) * 100)}%` }} />
        <span className="pt" style={{ left: at(d.estimate) }} />
      </div>
      <div className="rf-ax" aria-hidden="true">
        {ticks.map((t) => (
          <span key={t}>{Math.abs(t) < 1e-9 ? "0" : signed(t, digits)}</span>
        ))}
      </div>
      <p className="ptext">
        {verdict(d)} The bar is the {String(Math.round(d.confidence * 100))} % interval, the mark its middle, the dashed line no difference.
      </p>
    </div>
  );
}

function BetterOrWorse({ body }: { body: CaptionBody }) {
  const c = body.comparison;
  const rows: [string, number][] = [
    ["scores higher", c.improved],
    ["the same", c.tied],
    ["scores lower", c.worsened],
  ];
  return (
    <section className="panel" aria-label="Better or worse">
      <header>
        <h2>Better or worse</h2>
        <span className="sub">per image: refined minus raw</span>
      </header>
      <div className="rf-two">
        <div className="table-wrap">
          <table className="t dense" aria-label="Images by which caption scores higher">
            <thead>
              <tr>
                <th>Refined caption</th>
                <th className="r">Images</th>
                <th className="r">Share</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(([name, n]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td className="r">{count(n)}</td>
                  <td className="r">{share(n, c.rows)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <IntervalBar d={c.difference} />
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------- region 9

/** The bins either caption falls in, with one empty bin each side kept for shape. */
export function shownBins(raw: number[], refined: number[]): { first: number; last: number } {
  const used = raw.map((n, i) => n + (refined[i] ?? 0) > 0);
  const first = used.indexOf(true);
  const last = used.lastIndexOf(true);
  if (first < 0) return { first: 0, last: raw.length - 1 };
  return { first: Math.max(0, first - 1), last: Math.min(raw.length - 1, last + 1) };
}

function Distributions({ body }: { body: CaptionBody }) {
  const { raw, refined } = body.distributions;
  const { first, last } = shownBins(raw.histogram, refined.histogram);
  const bins = Array.from({ length: last - first + 1 }, (_, i) => first + i);
  const max = Math.max(1, ...raw.histogram, ...refined.histogram);
  const height = (n: number) => `${String((n / max) * 100)}%`;
  const edge = (i: number) => raw.edges[i] ?? 0;
  const every = Math.max(1, Math.round(bins.length / 8));
  const outside = raw.below + raw.above + refined.below + refined.above;
  return (
    <section className="panel" aria-label="Both score distributions">
      <header>
        <h2>Both score distributions</h2>
        <span className="sub">images per CLIP score</span>
      </header>
      <div className="rf-key" aria-hidden="true">
        <span><i className="raw" />raw</span>
        <span><i className="ref" />refined</span>
      </div>
      <div
        className="rf-hist"
        role="img"
        aria-label="CLIP scores of raw and refined captions; the table of the bins follows"
        style={{ gridTemplateColumns: `repeat(${String(bins.length)}, 1fr)` }}
      >
        {bins.map((i) => (
          <div key={i} title={`${edge(i).toFixed(3)}–${edge(i + 1).toFixed(3)}: ${count(raw.histogram[i])} raw, ${count(refined.histogram[i])} refined`}>
            <i className={raw.histogram[i] ? "raw" : "z"} style={{ height: height(raw.histogram[i] ?? 0) }} />
            <i className={refined.histogram[i] ? "ref" : "z"} style={{ height: height(refined.histogram[i] ?? 0) }} />
          </div>
        ))}
      </div>
      <div className="rf-ax bins" aria-hidden="true" style={{ gridTemplateColumns: `repeat(${String(bins.length)}, 1fr)` }}>
        {bins.map((i, n) => (
          <span key={i}>{n % every === 0 ? edge(i).toFixed(2) : ""}</span>
        ))}
      </div>
      {outside ? <p className="ptext">{count(outside)} scores lie outside the bins and are not drawn.</p> : null}
      <table className="sr-only">
        <caption>CLIP score bins</caption>
        <thead>
          <tr><th>From</th><th>To</th><th>Raw</th><th>Refined</th></tr>
        </thead>
        <tbody>
          {bins.map((i) => (
            <tr key={i}>
              <td>{edge(i).toFixed(3)}</td>
              <td>{edge(i + 1).toFixed(3)}</td>
              <td>{raw.histogram[i]}</td>
              <td>{refined.histogram[i]}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

// ---------------------------------------------------------------------------- region 10

function Changes({ title, items, versionId }: { title: string; items: Change[]; versionId: string }) {
  return (
    <section className="panel" aria-label={title}>
      <header>
        <h2>{title}</h2>
        <span className="sub">{items.length}</span>
      </header>
      {items.length ? (
        <div className="table-wrap tall">
          {items.map((c) => (
            <Link
              key={c.row_key}
              className="rf-ch"
              to={`/versions/${versionId}?row=${encodeURIComponent(c.row_key)}`}
              aria-label={`${c.row_key}: ${c.raw.toFixed(3)} raw, ${c.refined.toFixed(3)} refined, ${signed(c.difference)}`}
            >
              <img className="im" src={`/api/v1/blobs/${c.derived_sha256}?w=128`} alt="" loading="lazy" />
              <div>
                <span title={c.caption}><b>raw</b>{c.caption}</span>
                <span title={c.refined_caption}><b>refined</b>{c.refined_caption}</span>
              </div>
              <span className="num">
                {c.raw.toFixed(3)} → {c.refined.toFixed(3)}
                <small>{signed(c.difference)}</small>
              </span>
            </Link>
          ))}
        </div>
      ) : (
        <p className="ptext">No image {title === "Most improved" ? "scores higher" : "scores lower"} with its refined caption.</p>
      )}
    </section>
  );
}

// ---------------------------------------------------------------------------- the page

export function CaptionReport() {
  const { versionId = "" } = useParams();
  const navigate = useNavigate();
  const client = useQueryClient();
  const [params, setParams] = useSearchParams();
  const version = useVersion(versionId);
  const report = useCaptionReport(versionId, params.get("report"));
  const buildingId = params.get("job");

  useCrumbs([
    { label: "Datasets", to: "/datasets" },
    ...(version.data ? [{ label: version.data.dataset, to: `/datasets/${version.data.dataset}` }] : []),
    { label: versionId, to: `/versions/${versionId}`, id: true },
    { label: "Caption comparison" },
  ]);

  const building = useQuery({
    queryKey: ["jobs", buildingId ?? ""],
    queryFn: () => call(() => api.GET("/api/v1/jobs/{job_id}", { params: { path: { job_id: buildingId ?? "" } } })),
    enabled: buildingId !== null,
  });
  const finish = useCallback(() => {
    void client.invalidateQueries({ queryKey: ["versions", versionId, "report"] });
    setParams((p) => {
      const next = new URLSearchParams(p);
      next.delete("job");
      next.delete("report");
      return next;
    }, { replace: true });
  }, [client, versionId, setParams]);
  const onJob = useCallback(
    (job: Job) => {
      if (job.id !== buildingId) return;
      client.setQueryData(["jobs", job.id], job);
      if (job.state === "completed") finish();
    },
    [buildingId, client, finish],
  );
  useFeedMessage("job", onJob);

  const build = useMutation({
    mutationFn: () =>
      call(() => api.POST("/api/v1/versions/{version_id}/reports", { params: { path: { version_id: versionId } }, body: { kind: "caption_compare" } })),
    onSuccess: (job) => {
      setParams((p) => {
        const next = new URLSearchParams(p);
        next.set("job", job.id);
        next.delete("report");
        return next;
      }, { replace: true });
    },
  });

  const body = useMemo(() => (report.data ? (report.data.report as unknown as CaptionBody) : null), [report.data]);
  const v = version.data;
  const job = building.data;
  const buildError = build.error instanceof ApiError ? build.error.problem : null;

  if (v && v.stage !== "refine") {
    return (
      <div className="scr06">
        <div className="callout info" role="status">
          <Icon name="info" />
          <span>
            Caption comparisons are built on a refine version. <span className="mono">{v.version_id}</span> is a {v.stage} version: open its{" "}
            <Link to={`/versions/${v.version_id}`}>lineage</Link> to find one.
          </span>
        </div>
      </div>
    );
  }

  if (job && job.state !== "completed") {
    const stage = job.stages[0];
    const failed = job.state === "failed" || job.state === "cancelled";
    const code = job.error?.code ?? job.state;
    return (
      <div className="scr06">
        {failed ? (
          <div className="state err" role="alert">
            <Icon name="alert" />
            {code === "no_image_embeddings" ? (
              <>
                <b className="mono">{code}</b>
                <p>This version&apos;s images have no CLIP vectors. The label stage computes them; a report never does.</p>
              </>
            ) : (
              <>
                <b>The comparison could not be built</b>
                <Badge tone="err">{code}</Badge>
                <p>{job.error?.reason ?? errorDetail(job.error?.detail) ?? "The caption_compare stage did not finish."}</p>
              </>
            )}
            <div style={{ display: "flex", gap: "var(--sp-2)" }}>
              <Button size="sm" disabled={build.isPending} onClick={() => { build.mutate(); }}>
                <Icon name="refresh" />
                Retry
              </Button>
              <Link className="btn sm ghost" to={`/jobs/${job.id}`}>
                Open {job.id}
                <Icon name="chevron" />
              </Link>
            </div>
          </div>
        ) : (
          <div className="state" style={{ minHeight: 258 }}>
            <span role="status">
              <StatePill state={job.state === "queued" ? "queued" : "running"} />
            </span>
            <b>
              {stage?.step !== null && stage?.step !== undefined && stage.total
                ? `Encoding captions ${count(stage.step)} of ${count(stage.total)}`
                : (stage?.activity ?? "Waiting for a cpu worker…")}
            </b>
            <div style={{ display: "grid", width: 320, maxWidth: "100%" }}>
              <Progress value={stagePercent(stage?.step, stage?.total)} state="running" />
            </div>
            <Link className="btn sm ghost" to={`/jobs/${job.id}`}>
              Open {job.id}
              <Icon name="chevron" />
            </Link>
          </div>
        )}
      </div>
    );
  }

  if (report.isPending) {
    return (
      <div className="scr06" aria-busy="true">
        <Skeleton width={240} height={22} />
        <span className="skeleton" style={{ height: 84, display: "block" }} />
        <span className="skeleton" style={{ height: 160, display: "block" }} />
      </div>
    );
  }
  if (report.isError) {
    return (
      <div className="scr06">
        <ErrorState error={report.error} title="The comparison could not be read" onRetry={() => void report.refetch()} />
      </div>
    );
  }
  const r = report.data;
  if (!r || !body) {
    return (
      <div className="scr06">
        <div className="state" style={{ minHeight: 258 }}>
          <Icon name="report" />
          <b>No caption comparison yet</b>
          <p>Compares each image&apos;s raw and refined caption by CLIP score, on the CPU.</p>
          <Button variant="primary" style={{ marginTop: "var(--sp-2)" }} disabled={build.isPending} onClick={() => { build.mutate(); }}>
            <Icon name="report" />
            {build.isPending ? "Starting…" : "Build the comparison"}
          </Button>
          {buildError ? (
            <p role="alert">
              <Badge tone="err">{buildError.code}</Badge> {buildError.detail}
            </p>
          ) : null}
        </div>
      </div>
    );
  }

  const c = body.comparison;
  const left = body.rows.not_refined + body.rows.no_vector;
  const why = [
    body.rows.not_refined ? `${count(body.rows.not_refined)} not refined` : "",
    body.rows.no_vector ? `${count(body.rows.no_vector)} without a CLIP vector` : "",
  ].filter(Boolean);
  return (
    <div className="scr06">
      <div className="rhead">
        <h1>
          Caption comparison <span className="mono">{r.version_id}</span>
        </h1>
        <Badge>{r.kind}</Badge>
        <span className="sub">
          refine · built {clock(r.created_at)}
          {r.job_id ? (
            <>
              {" by "}
              <Link className="mono" to={`/jobs/${r.job_id}`}>{r.job_id}</Link>
            </>
          ) : null}
        </span>
        <span className="spacer" />
        <Button onClick={() => void navigate(`/versions/${versionId}`)}>Open the version</Button>
        <Button disabled={build.isPending} onClick={() => { build.mutate(); }}>
          <Icon name="refresh" />
          {build.isPending ? "Starting…" : "Rebuild"}
        </Button>
      </div>
      {buildError ? (
        <div className="callout warn" role="alert">
          <Icon name="alert" />
          <span>
            <b>{buildError.code}</b> · {buildError.detail}
          </span>
        </div>
      ) : null}
      <div className="rr-meta">
        <span>
          {body.clip.display} <span className="mono">{body.clip.revision.slice(0, 7)}</span>
        </span>
        <span>both captions encoded on the CPU, against the same image vectors</span>
        <span>{count(body.rows.compared)} rows with both</span>
        {left ? <span>{count(left)} left out: {why.join(", ")}</span> : null}
        <span>{body.seconds.toFixed(body.seconds < 10 ? 1 : 0)} s</span>
      </div>
      <div className="heads">
        <div className="head">
          <span className="k">Mean CLIP score, raw</span>
          <span className="v">{c.mean_raw.toFixed(3)}</span>
          <span className="d">the captioner&apos;s captions</span>
        </div>
        <div className="head">
          <span className="k">Mean CLIP score, refined</span>
          <span className="v">{c.mean_refined.toFixed(3)}</span>
          <span className="d">{body.refine.display}&apos;s, joined by the template</span>
        </div>
        <div className="head">
          <span className="k">Difference, paired</span>
          <span className="v">{signed(c.difference.estimate)}</span>
          <span className="d">
            {Math.round(c.difference.confidence * 100)} % interval {signed(c.difference.low)} to {signed(c.difference.high)}
          </span>
        </div>
      </div>
      <BetterOrWorse body={body} />
      <Distributions body={body} />
      <div className="grid2">
        <Changes title="Most improved" items={body.largest.improved} versionId={versionId} />
        <Changes title="Most worsened" items={body.largest.worsened} versionId={versionId} />
      </div>
    </div>
  );
}
