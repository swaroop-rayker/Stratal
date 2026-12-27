// SCR-04 live job view (SCREENS.md §3; mockup SCR-04_v1; MON-4.1, MON-4.2, MON-4.3,
// MON-1.1–1.5, MON-2.1, 2.4, 2.5; RUN-1.1/1.2 slice).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";

import { ApiError, api, call, type Job, type StreamEvent, type StreamSample } from "../../api/client";
import { useGpuTemperature } from "../../api/queries";
import { useJobFeed } from "../../api/stream";
import { Modal, ModalClose } from "../../components/Modal";
import { copy, ErrorState } from "../../components/states";
import { Badge, Button, Icon, Progress, Skeleton, StatePill } from "../../components/ui";
import { bytes, clock, count, duration, errorDetail, gb } from "../../lib/format";
import { useNow } from "../../lib/useNow";
import { useCrumbs } from "../../shell/hooks";
import { useActiveJobs } from "../../shell/JobIndicator";
import { ActivityLog, type Level, type LogFilters } from "./ActivityLog";
import { ACTIVE, failedStage, inputVersion, isTraining, jobSeconds, liveProgress, runningStage, stageSeconds, loraSuggestion, suggestedBatch, trainingModel, trainingPosition, waitingFor } from "./jobs";
import { deriveLora, isScratch, text, type LoraData, LoraCharts, LoraResult, LoraSamples, LoraTiles, stepSeconds } from "./LoraView";
import { isLoraJob } from "../build/LoraRun";
import { isSeq2SeqJob } from "../build/Seq2SeqRun";
import { ExportResult, ImportView } from "./BundleView";
import { type Point, ResourceTiles } from "./ResourceTiles";
import { StageDrawer } from "./StageDrawer";
import { Timeline } from "./Timeline";
import { BenchPanel, deriveTraining, Epochs, StateBanner, type TrainingData, TrainingCharts, useTrainingEvents } from "./Training";

const POINTS = 240;

function useJob(id: string) {
  return useQuery({
    queryKey: ["jobs", id],
    queryFn: () => call(() => api.GET("/api/v1/jobs/{job_id}", { params: { path: { job_id: id } } })),
    retry: false,
  });
}

function Header({ job, now, onCancel, device }: { job: Job; now: number; onCancel: () => void; device: string | null }) {
  const navigate = useNavigate();
  const client = useQueryClient();
  const retry = useMutation({
    mutationFn: () => call(() => api.POST("/api/v1/jobs/{job_id}/retry", { params: { path: { job_id: job.id } } })),
    onSuccess: (next) => {
      client.setQueryData(["jobs", job.id], next);
      void client.invalidateQueries({ queryKey: ["jobs"] });
    },
  });
  // Pause and resume (RUN-1.2): Pause is secondary beside Cancel; Resume is the primary
  // action of a paused job (SCR-04 v2).
  const pause = useMutation({
    mutationFn: () => call(() => api.POST("/api/v1/jobs/{job_id}/pause", { params: { path: { job_id: job.id } } })),
    onSuccess: (next) => { client.setQueryData(["jobs", job.id], next); },
  });
  const resume = useMutation({
    mutationFn: () => call(() => api.POST("/api/v1/jobs/{job_id}/resume", { params: { path: { job_id: job.id } } })),
    onSuccess: (next) => {
      client.setQueryData(["jobs", job.id], next);
      void client.invalidateQueries({ queryKey: ["jobs"] });
    },
  });
  const cancelling = job.desired_state === "cancelled" && (ACTIVE.has(job.state) || job.state === "paused");
  const pausing = job.desired_state === "paused" && job.state === "running";
  const input = inputVersion(job);
  const seconds = jobSeconds(job, now);
  const sub =
    job.state === "queued"
      ? `created ${clock(job.created_at)} · waiting ${duration((now - new Date(job.created_at).getTime()) / 1000)}`
      : `attempt ${String(job.attempt)} · ${job.finished_at ? `ran ${duration(seconds)} · finished ${clock(job.finished_at)}` : `started ${clock(job.started_at)} · ${duration(seconds)}`}`;
  const model = trainingModel(job);
  const error = [retry, pause, resume].find((m) => m.error instanceof ApiError)?.error;
  return (
    <div className="jhead">
      <h1>{job.id}</h1>
      {cancelling ? (
        <span className="pill cancelled lg" style={{ textDecoration: "none" }} role="status">
          <span className="spinner" />
          Cancelling…
        </span>
      ) : pausing ? (
        <span className="pill paused lg" role="status">
          <Icon name="pause" />
          Pausing…
        </span>
      ) : (
        <span role={job.state === "failed" ? "alert" : "status"} style={{ display: "inline-flex" }}>
          <StatePill state={job.state} size="lg" />
        </span>
      )}
      {model ? (
        <span className="sub">
          {job.study?.trial != null ? <>trial {String(job.study.trial)} of <Link className="mono" to={`/studies/${job.study.id}`}>{job.study.id}</Link> · </> : null}
          train · <span className="mono">{model}</span>
          {input ? (
            <>
              {" on "}
              <span className="mono">{input}</span>
            </>
          ) : null}
          {device ? (
            <>
              {" · "}
              <span className="why">{device}</span>
            </>
          ) : null}{" "}
          · {sub}
        </span>
      ) : (
        <span className="sub">
          {job.kind} · {job.dataset ?? "–"}
          {input ? (
            <>
              {" · from "}
              <span className="mono">{input}</span>
            </>
          ) : null}{" "}
          · {sub}
        </span>
      )}
      <span className="spacer" />
      {job.study ? (
        <Button variant={job.kind === "hpo_study" ? "primary" : "secondary"} onClick={() => void navigate(`/studies/${job.study?.id ?? ""}`)}>
          <Icon name="sliders" />
          Open the study
        </Button>
      ) : null}
      <span className="wide-action">
        <Button size="sm" variant="ghost" onClick={() => void navigate(`/system?tab=compare&a=${job.id}`)}>
          <Icon name="chart" />
          Compare with…
        </Button>
        <Button size="sm" variant="ghost" onClick={() => void copy(job.id)}>
          <Icon name="copy" />
          Copy ID
        </Button>
      </span>
      {job.state === "running" && job.desired_state !== "cancelled" ? (
        <Button disabled={pausing || pause.isPending} onClick={() => { pause.mutate(); }}>
          <Icon name="pause" />
          Pause
        </Button>
      ) : null}
      {job.state === "paused" ? (
        <Button variant="primary" disabled={resume.isPending} onClick={() => { resume.mutate(); }}>
          <Icon name="play" />
          {job.pause_reason === "thermal" ? "Resume now" : "Resume"}
        </Button>
      ) : null}
      {ACTIVE.has(job.state) || job.state === "paused" ? (
        <Button variant="danger" onClick={onCancel} disabled={cancelling}>
          <Icon name="ban" />
          Cancel job
        </Button>
      ) : null}
      {job.state === "failed" || job.state === "cancelled" ? (
        <>
          {input ? (
            <Button onClick={() => void navigate(`/versions/${input}`)}>
              <Icon name="db" />
              Open input version
            </Button>
          ) : null}
          {/* A refused import's upload is gone: another upload, not a retry (SCR-04 frame G). */}
          {job.state === "failed" && job.kind !== "import" ? (
            <Button variant="primary" disabled={retry.isPending} onClick={() => { retry.mutate(); }}>
              <Icon name="refresh" />
              {retry.isPending ? "Retrying…" : "Retry"}
            </Button>
          ) : null}
        </>
      ) : null}
      {job.state === "completed" && job.output_version_id ? (
        <Button variant="primary" onClick={() => void navigate(`/versions/${job.output_version_id ?? ""}`)}>
          <Icon name="db" />
          Open {job.output_version_id}
        </Button>
      ) : null}
      {job.state === "completed" && job.model_version_id && job.model_lineage_id ? (
        <Button
          variant="primary"
          onClick={() => void navigate(`/models/${job.model_lineage_id ?? ""}?version=${job.model_version_id ?? ""}`)}
        >
          <Icon name="grid" />
          Open {job.model_version_id}
        </Button>
      ) : null}
      {error instanceof ApiError ? <Badge tone="err">{error.problem.code}</Badge> : null}
    </div>
  );
}

function Failure({ job, onOpenStage }: { job: Job; onOpenStage: (name: string) => void }) {
  const client = useQueryClient();
  const retry = useMutation({
    mutationFn: () => call(() => api.POST("/api/v1/jobs/{job_id}/retry", { params: { path: { job_id: job.id } } })),
    onSuccess: (next) => {
      client.setQueryData(["jobs", job.id], next);
    },
  });
  const stage = failedStage(job);
  const error = job.error ?? stage?.error ?? null;
  const kept = job.stages.filter((s) => s.status === "completed" && s.output_version_id);
  return (
    <div className="failure" role="alert">
      <Icon name="alert" />
      <div style={{ flex: 1 }}>
        <h2>
          {stage ? `${stage.name} failed` : "The job failed"}
          {error?.reason ? `: ${error.reason}` : ""} {error ? <Badge tone="err">{error.code}</Badge> : null}
        </h2>
        {errorDetail(error?.detail) ? <p>{errorDetail(error?.detail)}</p> : null}
        <p>
          {error?.suggested_action ? (
            <>
              <b>Do</b> {error.suggested_action}{" "}
            </>
          ) : null}
          <b>Kept</b>{" "}
          {kept.length
            ? `the versions made by ${kept.map((s) => s.name).join(", ")}; a retry reuses them and any cached results.`
            : "nothing yet; a retry starts the failed stage again, reusing any cached results."}
        </p>
        <div style={{ display: "flex", gap: "var(--sp-2)", marginTop: "var(--sp-2)" }}>
          {loraSuggestion(job) ? (
            <Link className="btn sm primary" to={`/runs/new?from=${job.id}&${loraSuggestion(job)?.field ?? ""}=${String(loraSuggestion(job)?.value)}`}>
              <Icon name="refresh" />
              Start again with {loraSuggestion(job)?.field} {String(loraSuggestion(job)?.value)}
            </Link>
          ) : null}
          {suggestedBatch(job) !== null ? (
            <Link className="btn sm primary" to={`/runs/new?from=${job.id}&batch_size=${String(suggestedBatch(job))}`}>
              <Icon name="refresh" />
              Start again with {String(suggestedBatch(job))}
            </Link>
          ) : null}
          <Button size="sm" disabled={retry.isPending} onClick={() => { retry.mutate(); }}>
            <Icon name="refresh" />
            Retry
          </Button>
          {stage ? (
            <Button size="sm" variant="ghost" onClick={() => { onOpenStage(stage.name); }}>
              Open the failed stage
              <Icon name="chevron" />
            </Button>
          ) : null}
        </div>
      </div>
    </div>
  );
}

function Summary({ job, now }: { job: Job; now: number }) {
  const peak = (k: string) => Math.max(0, ...job.stages.map((s) => Number(s.peaks?.[k] ?? 0)));
  return (
    <div className="table-wrap summary-wrap">
      <table className="t" aria-label="Summary">
        <thead>
          <tr>
            <th>Stage</th>
            <th className="r">Duration</th>
            <th className="r">Steps</th>
            <th className="r">Rate</th>
            <th className="r">Peak RAM</th>
            <th className="r">Peak VRAM</th>
            <th className="r">Max temp</th>
            <th>Output</th>
          </tr>
        </thead>
        <tbody>
          {job.stages.map((s) => {
            const p = (s.peaks ?? {}) as Record<string, number | undefined>;
            return (
              <tr key={s.idx}>
                <td>
                  {s.name}
                  {s.cache_hit ? <span className="muted"> · cached</span> : null}
                </td>
                <td className="r">{duration(stageSeconds(s, now))}</td>
                <td className="r">{count(s.total)}</td>
                <td className="r">{s.throughput !== null ? `${s.throughput.toFixed(1)}/s` : "—"}</td>
                <td className="r">{p.ram_used_mb !== undefined ? `${gb(p.ram_used_mb)} GB` : "—"}</td>
                <td className="r">{s.queue === "gpu" && p.vram_used_mb !== undefined ? `${gb(p.vram_used_mb)} GB` : "—"}</td>
                <td className="r">{p.gpu_temp_c !== undefined ? `${String(Math.round(p.gpu_temp_c))} °C` : "—"}</td>
                <td className="id">{s.output_version_id ? <Link to={`/versions/${s.output_version_id}`}>{s.output_version_id}</Link> : "–"}</td>
              </tr>
            );
          })}
          <tr className="total">
            <td>job</td>
            <td className="r">{duration(jobSeconds(job, now))}</td>
            <td className="r" />
            <td className="r" />
            <td className="r">{gb(peak("ram_used_mb"))} GB</td>
            <td className="r">{peak("vram_used_mb") ? `${gb(peak("vram_used_mb"))} GB` : "—"}</td>
            <td className="r">{peak("gpu_temp_c") ? `${String(Math.round(peak("gpu_temp_c")))} °C` : "—"}</td>
            <td />
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function CancelDialog({ job, open, onOpenChange }: { job: Job; open: boolean; onOpenChange: (o: boolean) => void }) {
  const client = useQueryClient();
  const cancel = useMutation({
    mutationFn: () => call(() => api.POST("/api/v1/jobs/{job_id}/cancel", { params: { path: { job_id: job.id } } })),
    onSuccess: (next) => {
      client.setQueryData(["jobs", job.id], next);
      onOpenChange(false);
    },
  });
  const stage = runningStage(job);
  const kept = job.stages.filter((s) => s.status === "completed").map((s) => s.name);
  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title={`Cancel ${job.id}?`}
      icon={<Icon name="alert" style={{ color: "var(--danger)" }} />}
      footer={
        <>
          <ModalClose asChild>
            <Button>Keep running</Button>
          </ModalClose>
          <Button variant="danger" disabled={cancel.isPending} onClick={() => { cancel.mutate(); }}>
            <Icon name="ban" />
            Cancel job
          </Button>
        </>
      }
    >
      {stage && job.state === "running" ? (
        <>
          The <b>{stage.name}</b> stage stops at its next safe point.{" "}
        </>
      ) : (
        "The job will not start. "
      )}
      <b>Kept</b> {kept.length ? `the versions made by ${kept.join(", ")}, and cached results.` : "cached results."}{" "}
      <b>Lost</b> the rest of this run; a new run continues from the cache.
      {cancel.error instanceof ApiError ? (
        <p role="alert" style={{ color: "var(--danger)" }}>
          {cancel.error.problem.code}: {cancel.error.problem.detail}
        </p>
      ) : null}
    </Modal>
  );
}

/** The header's device clause for a training run: what it trains on and, under `auto`, why
 * (RUN-1.9): "GPU, auto: 12 ms/step against 41 on the CPU". */
function deviceText(job: Job, data: TrainingData): string | null {
  const bench = data.bench;
  if (bench?.choice && bench.gpu !== null && bench.cpu !== null) {
    const [mine, other] = bench.choice === "gpu" ? [bench.gpu, bench.cpu] : [bench.cpu, bench.gpu];
    const name = bench.choice === "gpu" ? "GPU" : "CPU";
    return `${name}, auto: ${mine.toFixed(0)} ms/step against ${other.toFixed(0)} on the ${bench.choice === "gpu" ? "CPU" : "GPU"}`;
  }
  if (bench) return "device auto";
  const st = job.stages.find((s) => s.name === "train" || s.name === "train_classical") ?? job.stages[0];
  const device = st?.metrics?.device;
  return device === "gpu" ? "GPU" : device === "cpu" ? "CPU" : null;
}

/** The training run's loader workers, from its setup event's metrics. */
function loaderWorkers(job: Job): number | null {
  const st = job.stages.find((s) => s.name === "train" || s.name === "train_classical") ?? job.stages[0];
  const value = st?.metrics?.loader_workers;
  return typeof value === "number" ? value : null;
}

/** The header's facts for an image LoRA: its rank and base (SCR-04finetune frame A). */
function loraFacts(job: Job): string {
  const seq = job.stages.find((s) => s.name === "seq2seq")?.config as { method?: unknown; layers?: unknown; width?: unknown; rank?: unknown; base?: unknown; source_lang?: unknown; target_lang?: unknown } | undefined;
  if (seq?.method === "scratch") return `from scratch · ${text(seq.source_lang, "?")} → ${text(seq.target_lang, "?")} · ${text(seq.layers, "?")} + ${text(seq.layers, "?")} layers, width ${text(seq.width, "?")}`;
  if (seq) return `base ${text(seq.base, "?")} · ${text(seq.source_lang, "?")} → ${text(seq.target_lang, "?")} · rank ${text(seq.rank, "?")}`;
  const config = job.stages.find((s) => s.name === "lora")?.config as { rank?: unknown; base?: unknown } | undefined;
  return `base ${text(config?.base, "sd-1.5")} · rank ${text(config?.rank, "?")}`;
}

/** Region 3 for an image LoRA: "step 1,200 / 7,893 · 0.55 s/step". */
function LoraProgress({ job, data, step, total }: { job: Job; data: LoraData; step: number | null; total: number | null }) {
  const s = stepSeconds(job, data);
  return (
    <>
      step <b>{count(step)}</b> / {count(total)} · <b>{s === null ? "—" : s.toFixed(2)}</b> s/step
    </>
  );
}

interface JobGenerationFile {
  n: number;
  seed: number;
  bytes: number;
  url: string;
}

interface JobGenerationItem {
  id: string;
  job_id: string | null;
  job_state: string | null;
  prompt: string;
  seed: number;
  images: number;
  steps: number;
  guidance: number;
  scheduler: string;
  sampler: string | null;
  size: number;
  model_version_id: string | null;
  files: JobGenerationFile[];
  seconds: number | null;
  peak_vram_reserved_mb: number | null;
}

function GenerationResult({ job }: { job: Job }) {
  const gen = useQuery<{ items: JobGenerationItem[] }>({
    queryKey: ["jobs", job.id, "generations", job.state],
    queryFn: async () => {
      const res = await fetch(`/api/v1/generations?job_id=${encodeURIComponent(job.id)}&limit=1`);
      if (!res.ok) throw new Error(`HTTP ${String(res.status)}`);
      return (await res.json()) as { items: JobGenerationItem[] };
    },
    refetchInterval: job.state === "queued" || job.state === "running" ? 1500 : false,
  });
  const item = gen.data?.items[0] ?? null;
  if (!item) return null;
  return (
    <section className="card" style={{ padding: "var(--sp-4)", display: "grid", gap: "var(--sp-3)" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "var(--sp-2)" }}>
        <h2 style={{ margin: 0, fontSize: "var(--fs-14)" }}>Generated samples</h2>
        <div className="mono sub" style={{ display: "flex", flexWrap: "wrap", gap: "var(--sp-2)", fontSize: "var(--fs-12)" }}>
          <Badge>{item.sampler ?? item.scheduler}</Badge>
          <span>{item.files.length}/{item.images} img</span>
          <span>{item.size}×{item.size}</span>
          <span>{item.steps} steps</span>
          <span>CFG {item.guidance}</span>
          <span>seed {item.seed}</span>
          {item.seconds !== null ? <span>{item.seconds.toFixed(1)} s</span> : null}
          {item.peak_vram_reserved_mb !== null ? <span>{Math.round(item.peak_vram_reserved_mb)} MiB VRAM</span> : null}
          {item.model_version_id ? <span className="mono">{item.model_version_id}</span> : null}
        </div>
      </div>
      {item.prompt ? (
        <div className="sub" style={{ fontSize: "var(--fs-12)" }}>
          Prompt: <strong style={{ color: "var(--text-primary)" }}>{item.prompt}</strong>
        </div>
      ) : null}
      {item.files.length > 0 ? (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(180px, 1fr))", gap: "var(--sp-3)" }}>
          {item.files.map((im) => (
            <figure
              key={im.n}
              style={{
                margin: 0,
                border: "var(--bw) solid var(--border)",
                borderRadius: "var(--r-md)",
                overflow: "hidden",
                background: "var(--surface-sunken)",
              }}
            >
              <img src={im.url} alt={`Generated image ${String(im.n + 1)}, seed ${String(im.seed)}`} style={{ width: "100%", display: "block" }} />
              <figcaption
                className="mono sub"
                style={{
                  padding: "4px 8px",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  fontSize: "var(--fs-11)",
                }}
              >
                <span>seed {im.seed} · {bytes(im.bytes)}</span>
                <a href={im.url} download={`seed-${String(im.seed)}.png`}>PNG</a>
              </figcaption>
            </figure>
          ))}
        </div>
      ) : (
        <div className="sub">Waiting for generated images…</div>
      )}
    </section>
  );
}

const MODEL_EVAL_STAGES = new Set(["gen_eval", "lm_eval", "img_compare", "translate_compare"]);

interface ModelEvalReportItem {
  id: number;
  kind: string;
  job_id: string | null;
  model_version_id: string | null;
  report: Record<string, unknown>;
}

function evalVersionId(job: Job): string | null {
  const st = job.stages.find((s) => MODEL_EVAL_STAGES.has(s.name));
  if (!st) return null;
  const cfg = st.config as Record<string, unknown>;
  if (typeof cfg.model_version_id === "string") return cfg.model_version_id;
  if (typeof cfg.adapter_version_id === "string") return cfg.adapter_version_id;
  if (Array.isArray(cfg.systems) && typeof cfg.systems[0] === "string") return cfg.systems[0];
  return null;
}

function ModelEvalResult({ job }: { job: Job }) {
  const stage = job.stages.find((s) => MODEL_EVAL_STAGES.has(s.name));
  const versionId = evalVersionId(job);
  const reports = useQuery<{ items: ModelEvalReportItem[] }>({
    queryKey: ["jobs", job.id, "model-eval-report", versionId, job.state],
    queryFn: async () => {
      const res = await fetch(
        `/api/v1/model-versions/${encodeURIComponent(versionId ?? "")}/reports`,
      );
      if (!res.ok) throw new Error(`HTTP ${String(res.status)}`);
      return (await res.json()) as { items: ModelEvalReportItem[] };
    },
    enabled: Boolean(stage && versionId && job.state === "completed"),
  });
  const versionDetail = useQuery<{ lineage_id: string; lineage_name: string }>({
    queryKey: ["jobs", job.id, "model-version-link", versionId],
    queryFn: async () => {
      const res = await fetch(`/api/v1/model-versions/${encodeURIComponent(versionId ?? "")}`);
      if (!res.ok) throw new Error(`HTTP ${String(res.status)}`);
      return (await res.json()) as { lineage_id: string; lineage_name: string };
    },
    enabled: Boolean(stage && versionId),
  });

  if (!stage || !versionId) return null;
  const matched =
    reports.data?.items.find((r) => r.job_id === job.id) ??
    reports.data?.items.find((r) => r.kind === stage.name) ??
    null;
  const body = matched?.report ?? null;
  const modelHref = versionDetail.data
    ? `/models/${versionDetail.data.lineage_id}?version=${encodeURIComponent(versionId)}`
    : "/models";

  return (
    <section className="card" style={{ padding: "var(--sp-4)", display: "grid", gap: "var(--sp-3)" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "var(--sp-2)" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
          <h2 style={{ margin: 0, fontSize: "var(--fs-14)" }}>Evaluation report</h2>
          <Badge>{stage.name}</Badge>
          <span className="mono sub">{versionId}</span>
        </div>
        <Link className="btn sm primary" to={modelHref}>
          Open in Models
        </Link>
      </div>
      {job.state !== "completed" ? (
        <div className="sub">Report metrics will appear here once the evaluation completes.</div>
      ) : reports.isLoading ? (
        <Skeleton width={260} height={60} />
      ) : matched && body ? (
        <>
          {stage.name === "gen_eval" ? (
            <div style={{ display: "grid", gap: "var(--sp-3)" }}>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: "var(--sp-2)" }}>
                <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                  <div className="sub">CLIP-FID ↓</div>
                  <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                    {typeof body.clip_fid === "number" ? body.clip_fid.toFixed(2) : "—"}
                  </div>
                </div>
                <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                  <div className="sub">Inception-v3 FID ↓</div>
                  <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                    {typeof body.inception_fid === "number" ? body.inception_fid.toFixed(2) : "—"}
                  </div>
                </div>
                <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                  <div className="sub">Diversity ↑</div>
                  <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                    {typeof body.diversity === "number" ? body.diversity.toFixed(3) : "—"}
                  </div>
                </div>
                <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                  <div className="sub">Memorization p95 ↓</div>
                  <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                    {typeof (body.memorization as { p95_nn_sim?: unknown } | undefined)?.p95_nn_sim === "number"
                      ? (body.memorization as { p95_nn_sim: number }).p95_nn_sim.toFixed(3)
                      : "—"}
                  </div>
                </div>
              </div>
              {typeof body.grid === "string" ? (
                <img
                  src={`/api/v1/reports/${String(matched.id)}/grid.jpg`}
                  alt="Real test images above generated samples"
                  style={{ width: "100%", maxWidth: 720, borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}
                />
              ) : null}
            </div>
          ) : stage.name === "lm_eval" && Array.isArray(body.systems) ? (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: "var(--sp-2)" }}>
              {(() => {
                const sys = (body.systems as Record<string, unknown>[]).find((s) => s.version_id === versionId)
                  ?? (body.systems as Record<string, unknown>[])[0];
                if (!sys) return null;
                return (
                  <>
                    <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                      <div className="sub">Test BPB ↓</div>
                      <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                        {typeof sys.bpb === "number" ? sys.bpb.toFixed(4) : "—"}
                      </div>
                    </div>
                    <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                      <div className="sub">Test Perplexity ↓</div>
                      <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                        {typeof sys.perplexity === "number" ? sys.perplexity.toFixed(2) : "—"}
                      </div>
                    </div>
                    <div style={{ padding: "var(--sp-2)", background: "var(--surface-sunken)", borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}>
                      <div className="sub">Throughput</div>
                      <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                        {typeof sys.tokens_per_s === "number" ? `${String(Math.round(sys.tokens_per_s))} tok/s` : "—"}
                      </div>
                    </div>
                  </>
                );
              })()}
            </div>
          ) : stage.name === "img_compare" && typeof body.grid === "string" ? (
            <img
              src={`/api/v1/reports/${String(matched.id)}/grid.jpg`}
              alt="Base above, LoRA below"
              style={{ width: "100%", maxWidth: 720, borderRadius: "var(--r-md)", border: "var(--bw) solid var(--border)" }}
            />
          ) : (
            <div className="sub">Report #{matched.id} stored. Open in Models to inspect the full comparison.</div>
          )}
        </>
      ) : (
        <div className="sub">Evaluation completed — open in Models to view the report.</div>
      )}
    </section>
  );
}

/** Region 3 for training: "epoch 7/20 · step 140/312 · 10,640 samples/s". */
function TrainingProgress({ job, data }: { job: Job; data: TrainingData }) {
  const stage = runningStage(job);
  const position = trainingPosition(stage);
  const perEpoch = stage?.total && position.epochs ? Math.round(stage.total / position.epochs) : null;
  const rate = data.steps[data.steps.length - 1]?.samplesPerS ?? null;
  return (
    <>
      {position.epoch && position.epochs ? `epoch ${String(position.epoch)}/${String(position.epochs)} · ` : ""}
      {position.step !== null && perEpoch ? `step ${String(position.step)}/${String(perEpoch)} · ` : ""}
      <b>{rate === null ? "—" : count(Math.round(rate))}</b> samples/s
    </>
  );
}

export function JobScreen() {
  const { jobId = "" } = useParams();
  const navigate = useNavigate();
  const client = useQueryClient();
  const [params, setParams] = useSearchParams();
  const job = useJob(jobId);
  const active = useActiveJobs();
  const now = useNow();
  const [cancelOpen, setCancelOpen] = useState(false);
  const [latest, setLatest] = useState<StreamEvent | null>(null);
  const system = useQuery({ queryKey: ["system"], queryFn: () => call(() => api.GET("/api/v1/system")), staleTime: 300_000 });

  useCrumbs([{ label: "Jobs", to: "/jobs" }, { label: jobId, id: true }]);

  const selected = params.get("stage");
  const select = useCallback(
    (stage: string | null) => {
      setParams((p) => {
        const next = new URLSearchParams(p);
        if (stage) next.set("stage", stage);
        else next.delete("stage");
        return next;
      }, { replace: true });
    },
    [setParams],
  );
  const filters: LogFilters = {
    scope: params.get("log") === "all" ? "all" : "job",
    level: (params.get("level") as Level | null) ?? "INFO",
    stage: selected ?? params.get("logstage"),
    job: params.get("logjob"),
    text: params.get("q") ?? "",
  };
  const setFilters = (f: LogFilters) => {
    setParams((p) => {
      const next = new URLSearchParams(p);
      const put = (k: string, v: string | null, dflt: string | null = null) => {
        if (v === null || v === dflt || v === "") next.delete(k);
        else next.set(k, v);
      };
      put("log", f.scope, "job");
      put("level", f.level, "INFO");
      if (f.stage !== selected) {
        next.delete("stage");
        put("logstage", f.stage);
      }
      put("logjob", f.job);
      put("q", f.text);
      return next;
    }, { replace: true });
  };

  // History: the job's telemetry (thinned), then live samples from its stream.
  const telemetry = useQuery({
    queryKey: ["jobs", jobId, "telemetry", selected ?? "all"],
    queryFn: () =>
      call(() =>
        api.GET("/api/v1/jobs/{job_id}/telemetry", {
          params: { path: { job_id: jobId }, query: { max_points: POINTS, ...(selected ? { stage: selected } : {}) } },
        }),
      ),
    enabled: job.isSuccess,
  });
  const history = useMemo<Point[]>(() => {
    if (!telemetry.data) return [];
    const rss = telemetry.data.process;
    return telemetry.data.resource.map((r) => {
      const t = new Date(r.ts).getTime();
      const p = rss.reduce<(typeof rss)[number] | null>((best, x) => (Math.abs(new Date(x.ts).getTime() - t) < 2000 ? x : best), null);
      return { ...r, rss_mb: p?.rss_mb ?? null, torch_allocated_mb: p?.torch_allocated_mb ?? null, torch_reserved_mb: p?.torch_reserved_mb ?? null };
    });
  }, [telemetry.data]);
  // Live samples since the history was read; a new history (another stage) starts over.
  const [livePoints, setLivePoints] = useState<{ key: unknown; points: Point[] }>({ key: null, points: [] });
  const points = [...history, ...(livePoints.key === (selected ?? "all") ? livePoints.points : [])].slice(-POINTS);

  const live = job.data ? ACTIVE.has(job.data.state) : false;
  // A paused job keeps its feed, so a resume (by the person or the watchdog) shows at once.
  const watching = live || job.data?.state === "paused";
  const { feed, connection } = useJobFeed(jobId, undefined, job.isSuccess && watching);
  const isTrainingJob = job.data ? isTraining(job.data) : false;
  const trainingEvents = useTrainingEvents(jobId, feed, job.isSuccess && (isTrainingJob || job.data.kind === "import"));
  const training = useMemo(() => deriveTraining(trainingEvents), [trainingEvents]);
  const seqStage = job.data && isSeq2SeqJob(job.data);
  const loraData = useMemo(() => deriveLora(trainingEvents, seqStage ? "seq2seq" : "lora"), [trainingEvents, seqStage]);
  const gpuTemp = useGpuTemperature();
  useEffect(() => {
    if (!feed) return;
    const offJob = feed.on("job", (next: Job) => {
      client.setQueryData(["jobs", jobId], next);
      if (!ACTIVE.has(next.state)) void client.invalidateQueries({ queryKey: ["jobs"] });
    });
    const offEvent = feed.on("event", (e: StreamEvent) => {
      if (e.step !== null || e.type === "activity" || e.type === "stage_progress") setLatest(e);
    });
    const offSample = feed.on("sample", (s: StreamSample) => {
      if (selected) return; // a selected stage shows its own history
      setLivePoints((lp) => ({ key: "all", points: [...(lp.key === "all" ? lp.points : []), s as Point].slice(-POINTS) }));
    });
    return () => {
      offJob();
      offEvent();
      offSample();
    };
  }, [feed, client, jobId, selected]);

  const onOpenStage = select;

  const stageNames = useMemo(() => job.data?.stages.map((s) => s.name) ?? [], [job.data]);

  if (job.isPending) {
    return (
      <div className="scr04" aria-busy="true">
        <Skeleton width={220} height={22} />
        <span className="skeleton" style={{ height: 46, display: "block" }} />
        <span className="skeleton" style={{ height: 8, display: "block" }} />
        <span className="skeleton" style={{ height: 40, display: "block" }} />
      </div>
    );
  }
  if (job.isError) {
    const notFound = job.error instanceof ApiError && job.error.problem.status === 404;
    return (
      <div className="scr04">
        {notFound ? (
          <div className="state err" role="alert">
            <Icon name="alert" />
            <b>Job {jobId} not found</b>
            <Badge tone="err">not_found</Badge>
            <p>
              No job &apos;{jobId}&apos;. <b style={{ color: "var(--text-primary)" }}>Do</b> open it from the jobs list.
            </p>
            <Button size="sm" onClick={() => void navigate("/jobs")}>
              <Icon name="list" />
              Go to jobs
            </Button>
          </div>
        ) : (
          <ErrorState error={job.error} title={`Job ${jobId} could not be loaded`} onRetry={() => void job.refetch()} />
        )}
      </div>
    );
  }

  const j = job.data;
  const stage = runningStage(j);
  const progress = liveProgress(stage, latest);
  const pct = progress.total ? Math.min(100, ((progress.step ?? 0) / progress.total) * 100) : null;
  const drawerStage = selected ? j.stages.find((s) => s.name === selected) ?? null : null;
  const reconnecting = live && connection === "reconnecting";
  const trains = isTraining(j);
  const seq2seq = isSeq2SeqJob(j);
  const lora = isLoraJob(j) || seq2seq;
  const loraStarted = lora && (loraData.base !== null || loraData.train.length > 0);
  const banner = trains && (j.state === "paused" || j.state === "stalled");
  const benchmarking = trains && j.state === "running" && training.bench !== null && training.bench.choice === null;

  return (
    <div className={live ? "scr04" : "scr04 done"}>
      <Header job={j} now={now} onCancel={() => { setCancelOpen(true); }} device={lora ? loraFacts(j) : trains ? deviceText(j, training) : null} />

      {j.state === "failed" && !(j.kind === "import" && (j.error ?? failedStage(j)?.error)?.code === "bundle_invalid") ? <Failure job={j} onOpenStage={onOpenStage} /> : null}

      {banner ? (
        <StateBanner
          job={j}
          data={training}
          now={now}
          gpuTemp={gpuTemp}
          limits={{ pause: system.data?.thermal_pause_c ?? null, resume: system.data?.thermal_resume_c ?? null }}
        />
      ) : null}

      {live && !banner ? (
        <>
          <div className="activity" aria-live="polite" style={j.state === "queued" ? ({ "--c": "var(--state-queued)" } as React.CSSProperties) : undefined}>
            {stage ? <span className="stage-tag">{stage.name}</span> : null}
            <span className="msg" style={j.state === "queued" ? { fontWeight: "var(--fw-regular)", color: "var(--text-secondary)" } : undefined}>
              {j.state === "queued" ? (
                waitingFor(j, active.data?.items ?? [])
              ) : j.desired_state === "cancelled" ? (
                "Stopping at the next safe point…"
              ) : (
                <>
                  <Icon name="play" />
                  {progress.activity ?? "Starting…"}
                </>
              )}
            </span>
            {reconnecting ? <span className="muted" style={{ marginLeft: "auto" }}>Reconnecting…</span> : null}
          </div>
          {benchmarking && training.bench ? <BenchPanel bench={training.bench} /> : null}
          {j.state !== "queued" && !benchmarking ? (
            <div className={trains ? "prog train" : "prog"}>
              <Progress value={pct} state={j.state} />
              <b className="r">{pct === null ? "—" : `${String(Math.round(pct))}%`}</b>
              {lora && (stage?.name === "lora" || stage?.name === "seq2seq") ? (
                <span className="items">
                  <LoraProgress job={j} data={loraData} step={progress.step} total={progress.total} />
                </span>
              ) : trains && !lora ? (
                <span className="items">
                  <TrainingProgress job={j} data={training} />
                </span>
              ) : (
                <span className="items">
                  {progress.total ? `${count(progress.step)} / ${count(progress.total)} · ` : ""}
                  <b>{progress.rate === null ? "—" : progress.rate.toFixed(1)}</b>/s
                </span>
              )}
              <span className="r">
                ETA <b>{duration(progress.eta)}</b>
              </span>
            </div>
          ) : null}
        </>
      ) : null}

      {lora && j.state === "completed" ? <LoraResult job={j} data={loraData} /> : null}
      {j.kind === "sample_gen" || j.kind === "generate" ? <GenerationResult job={j} /> : null}
      <ModelEvalResult job={j} />
      {j.kind === "export" ? <ExportResult job={j} /> : null}
      {j.kind === "import" ? <ImportView job={j} events={trainingEvents} /> : null}
      {lora ? (
        <>
          <Timeline job={j} now={now} selected={selected} onSelect={(name) => { select(selected === name ? null : name); }} />
          {loraStarted ? (
            <>
              <LoraTiles job={j} data={loraData} />
              <div className="lora-main">
                <LoraCharts data={loraData} scratch={isScratch(j)} />
                {seq2seq ? null : <LoraSamples jobId={j.id} data={loraData} />}
              </div>
            </>
          ) : (
            <div className="lora-main">
              <div className="lora-empty"><Icon name="clock" />The charts and tiles start with the {seq2seq ? "seq2seq" : "lora"} stage{isScratch(j) ? "’s first steps" : ", after the base’s validation loss"}.</div>
              {seq2seq ? null : <div className="lora-empty"><Icon name="image" />Samples appear at step 0 (the base), then every few hundred steps.</div>}
            </div>
          )}
        </>
      ) : trains ? (
        <>
          <Epochs job={j} data={training} />
          <TrainingCharts job={j} data={training} />
        </>
      ) : (
        <Timeline job={j} now={now} selected={selected} onSelect={(name) => { select(selected === name ? null : name); }} />
      )}

      {selected ? (
        <p className="note stage-note">
          Charts and log on this page now show <b style={{ color: "var(--text-primary)" }}>{selected}</b> only.
          <Button size="sm" variant="ghost" onClick={() => { select(null); }}>
            <Icon name="x" />
            Show all stages
          </Button>
        </p>
      ) : null}

      {!live && j.state === "completed" && !lora ? <Summary job={j} now={now} /> : null}

      <ResourceTiles
        points={points}
        cores={system.data?.cpu_count ?? null}
        gpuError={system.data?.gpu_error ?? null}
        training={trains ? { loaderWorkers: loaderWorkers(j), pauseAt: system.data?.thermal_pause_c ?? null } : undefined}
      />

      <ActivityLog jobId={j.id} stages={stageNames} feed={feed} filters={filters} onFilters={setFilters} />

      {drawerStage ? <StageDrawer job={j} stage={drawerStage} now={now} onClose={() => { select(null); }} /> : null}
      {cancelOpen ? <CancelDialog job={j} open onOpenChange={setCancelOpen} /> : null}
    </div>
  );
}
