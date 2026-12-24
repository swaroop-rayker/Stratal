// SCR-04's fine-tuning view for an image LoRA (M14; mockup SCR-04finetune_v1 frames A–D, G2
// 2026-12-04; IMG-1.2, MON-3.1), and for a translation fine-tune, stage ``seq2seq`` (M15,
// TRANS-1.2; M15-sheets_v1 frame E): the same tiles and charts, no samples. The run's stages (encode, lora) are the timeline; six tiles;
// the validation loss as the main chart with the base's as a long-dashed line, the noisy
// training loss small below; the 4 fixed prompts' samples with a step slider (0 = the base).
import { useQuery } from "@tanstack/react-query";
import { type CSSProperties, useRef, useState } from "react";
import { Link } from "react-router";

import { api, call, type Job, type StreamEvent } from "../../api/client";
import { Modal } from "../../components/Modal";
import { Button, Icon } from "../../components/ui";
import { bytes, count } from "../../lib/format";

/** The stage whose events these are: an image LoRA's ``lora`` or a translation ``seq2seq``. */
export type LoraStage = "lora" | "seq2seq";

export interface LoraData {
  stage: LoraStage;
  base: number | null;
  /** [step, validation loss], step 0 being the base. */
  val: [number, number][];
  /** [step, training loss (a moving average)]. */
  train: [number, number][];
  lr: number | null;
  updateS: number[];
  headroomMb: number | null;
  trainable: number | null;
  totalSteps: number | null;
  /** The adapter's size, or the whole model's from scratch. */
  adapterBytes: number | null;
  versionId: string | null;
  checkpointStep: number | null;
  sampleSteps: number[];
}

/** A config value as text: numbers and strings only. */
export function text(value: unknown, fallback: string): string {
  return typeof value === "number" || typeof value === "string" ? String(value) : fallback;
}

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** The run's numbers from its events (the lora stage's substages, ADR-0026). */
export function deriveLora(events: StreamEvent[], stage: LoraStage = "lora"): LoraData {
  const d: LoraData = {
    stage,
    base: null, val: [], train: [], lr: null, updateS: [], headroomMb: null, trainable: null,
    totalSteps: null, adapterBytes: null, versionId: null, checkpointStep: null, sampleSteps: [],
  };
  for (const e of events) {
    if (e.stage !== stage) continue;
    const m = e.metrics ?? {};
    if (e.substage === "setup") {
      d.trainable = num(m.trainable_parameters) ?? d.trainable;
      d.totalSteps = num(m.total_steps) ?? d.totalSteps;
    } else if (e.substage === "train" && e.step !== null) {
      const loss = num(m.loss);
      if (loss !== null) d.train.push([e.step, loss]);
      d.lr = num(m.learning_rate) ?? d.lr;
      const u = num(m.update_s) ?? num(m.step_s);
      if (u !== null) d.updateS.push(u);
      d.headroomMb = num(m.vram_headroom_mb) ?? d.headroomMb;
      d.totalSteps = e.total ?? d.totalSteps;
    } else if (e.substage === "validate") {
      const base = num(m.base_val_loss);
      if (base !== null && d.base === null) {
        d.base = base;
        d.val.push([0, base]);
      }
      const v = num(m.val_loss);
      const step = num(m.step);
      if (v !== null && step !== null && !d.val.some(([s]) => s === step)) d.val.push([step, v]);
    } else if (e.substage === "checkpoint") {
      d.checkpointStep = num(m.step) ?? d.checkpointStep;
    } else if (e.substage === "samples") {
      const s = num(m.sample_step);
      if (s !== null && !d.sampleSteps.includes(s)) d.sampleSteps.push(s);
    } else if (e.substage === "finish") {
      d.adapterBytes = num(m.adapter_bytes) ?? num(m.model_bytes) ?? d.adapterBytes;
      d.versionId = typeof m.model_version_id === "string" ? m.model_version_id : d.versionId;
    }
  }
  d.val.sort((a, b) => a[0] - b[0]);
  return d;
}

function median(xs: number[]): number | null {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)] ?? null;
}

function quantile(xs: number[], q: number): number | null {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * s.length))] ?? null;
}

const stageOf = (job: Job, name: string) => job.stages.find((s) => s.name === name) ?? null;

function accumulate(job: Job): number {
  return num((stageOf(job, "lora")?.config as { accumulate?: unknown } | undefined)?.accumulate) ?? 1;
}

/** A translation run's learning rate: a linear warm-up, then constant (ADR-0028 rule 18). */
const SEQ2SEQ_SCHEDULE = "warm-up, then constant";

/** A model from scratch (EVAL-1.4): no base to compare with, and full weights. */
export function isScratch(job: Job): boolean {
  return (stageOf(job, "seq2seq")?.config as { method?: unknown } | undefined)?.method === "scratch";
}

/** Seconds a micro-step takes: the median optimizer update over the accumulation. */
export function stepSeconds(job: Job, d: LoraData): number | null {
  const m = median(d.updateS);
  return m === null ? null : m / accumulate(job);
}

const f4 = (v: number | null) => (v === null ? "—" : v.toFixed(4));

/** The six tiles (SCREENS.md v8 §3e, frame A region 5). */
export function LoraTiles({ job, data }: { job: Job; data: LoraData }) {
  const last = data.val[data.val.length - 1] ?? null;
  const latestVal = last && last[0] > 0 ? last[1] : null;
  const trainLoss = data.train[data.train.length - 1]?.[1] ?? null;
  const config = stageOf(job, data.stage)?.config as { schedule?: unknown; batch_size?: unknown; rank?: unknown; layers?: unknown; width?: unknown } | undefined;
  const scratch = isScratch(job);
  const seq2seq = data.stage === "seq2seq";
  const s = stepSeconds(job, data);
  const p95 = quantile(data.updateS, 0.95);
  const adapter = data.adapterBytes ?? (data.trainable === null ? null : data.trainable * 4);
  return (
    <div className="lora-tiles">
      <div className="tchart"><div className="k">Validation loss</div><div className="v">{f4(latestVal)}</div><div className="d" title={latestVal !== null && data.base !== null ? `LoRA minus base: ${(latestVal - data.base).toFixed(4)}` : undefined}>{scratch ? "from random weights" : <>base <b>{f4(data.base)}</b></>}</div></div>
      <div className="tchart">
        <div className="k">Training loss <span className="lora-noisy" title={seq2seq ? "Each step's batch of pairs varies; a moving average." : "Noisy: each step draws a new noise level, so single steps vary a lot. A moving average."}>noisy <Icon name="info" /></span></div>
        <div className="v">{f4(trainLoss)}</div><div className="d">moving average</div>
      </div>
      <div className="tchart"><div className="k">Learning rate</div><div className="v">{data.lr === null ? "—" : data.lr.toExponential(1)}</div><div className="d">{scratch ? "warm-up, then cosine" : seq2seq ? SEQ2SEQ_SCHEDULE : typeof config?.schedule === "string" ? config.schedule : "—"}</div></div>
      <div className="tchart"><div className="k">Step time</div><div className="v">{s === null ? "—" : `${s.toFixed(2)} s`}</div><div className="d">{p95 === null ? "—" : `p95 ${(p95 / accumulate(job)).toFixed(2)} s`} · batch {text(config?.batch_size, "1")}</div></div>
      <div className="tchart"><div className="k">VRAM headroom</div><div className="v">{data.headroomMb === null ? "—" : `${(data.headroomMb / 1024).toFixed(1)} GB`}</div><div className="d">under the 0.85 cap</div></div>
      <div className="tchart"><div className="k">{scratch ? "Model size" : "Adapter size"}</div><div className="v">{adapter === null ? "—" : bytes(adapter)}</div><div className="d">{data.trainable === null ? "—" : scratch
        ? `${(data.trainable / 1e6).toFixed(1)} M · ${text(config?.layers, "?")} + ${text(config?.layers, "?")} layers`
        : `${(data.trainable / 1e6).toFixed(2)} M · rank ${text(config?.rank, "?")}`}</div></div>
    </div>
  );
}

const W = 100;

function path(points: [number, number][], x: (v: number) => number, y: (v: number) => number): string {
  return points.map(([a, b]) => `${x(a).toFixed(2)},${y(b).toFixed(2)}`).join(" ");
}

/** Region 6: the validation loss, the base dashed, and the training loss below. Each opens a
 * table view with the same numbers (RUN-1.8). */
export function LoraCharts({ data, scratch = false }: { data: LoraData; scratch?: boolean }) {
  const [table, setTable] = useState(false);
  const H = 132;
  const vals = data.val.map((p) => p[1]);
  const lo = Math.min(...vals, data.base ?? Infinity);
  const hi = Math.max(...vals, data.base ?? -Infinity);
  const pad = hi === lo ? Math.max(Math.abs(hi) * 0.02, 1e-4) : (hi - lo) * 0.15;
  const xMax = Math.max(1, ...data.val.map((p) => p[0]), ...data.train.map((p) => p[0])) * 1.05;
  const x = (v: number) => (v / xMax) * W;
  const y = (v: number) => H - 4 - ((v - (lo - pad)) / (hi - lo + 2 * pad)) * (H - 8);
  const tl = data.train.map((p) => p[1]);
  const tlo = Math.min(...tl);
  const thi = Math.max(...tl);
  const ty = (v: number) => 40 - ((v - tlo) / (thi - tlo || 1)) * 36;
  const toggle = { role: "button", tabIndex: 0, "aria-expanded": table, onClick: () => { setTable((t) => !t); }, onKeyDown: (e: React.KeyboardEvent) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setTable((t) => !t); } } };
  return (
    <div className="lora-charts">
      <div className="tchart" {...toggle} aria-label={`Validation loss ${f4(vals[vals.length - 1] ?? null)}, ${scratch ? "from random weights" : `the base's ${f4(data.base)}`}. Opens the table view.`}>
        <div className="k">Validation loss<span className="spacer" /><span className="series"><span><i className="dot" style={{ "--c": "var(--cat-2)" } as CSSProperties} />{scratch ? "from scratch" : "LoRA"}</span>{scratch ? null : <span><i className="base" />base (step 0)</span>}</span></div>
        {vals.length ? (
          <svg className="ch big" viewBox={`0 0 ${String(W)} ${String(H)}`} preserveAspectRatio="none" aria-hidden="true">
            <line className="grid" x1="0" y1={H / 2} x2={W} y2={H / 2} />
            {data.base !== null ? <line x1="0" y1={y(data.base)} x2={W} y2={y(data.base)} stroke="var(--text-secondary)" strokeWidth="1.2" strokeDasharray="7 4" vectorEffect="non-scaling-stroke" /> : null}
            <polyline fill="none" stroke="var(--cat-2)" strokeWidth="1.4" strokeDasharray="3 3" vectorEffect="non-scaling-stroke" points={path(data.val, x, y)} />
            {/* Dots as round caps of zero-length lines: they stay round however wide the chart is. */}
            <g stroke="var(--cat-2)" strokeWidth="6" strokeLinecap="round" vectorEffect="non-scaling-stroke">{data.val.map(([a, b]) => <line key={a} x1={x(a)} y1={y(b)} x2={x(a)} y2={y(b)} vectorEffect="non-scaling-stroke" />)}</g>
          </svg>
        ) : <div className="lora-empty">{scratch ? "The first validation loss appears after a few hundred steps." : "The validation loss appears after the base’s, before step 1."}</div>}
        <div className="lora-axis"><span>0</span><span>{count(Math.round(xMax / 2))}</span><span>{count(Math.round(xMax))} steps{vals.length ? ` · y ${f4(lo - pad)}–${f4(hi + pad)}` : ""}</span></div>
      </div>
      <div className="tchart" {...toggle} aria-label={`Training loss, noisy, ${f4(tl[tl.length - 1] ?? null)}. Opens the table view.`}>
        <div className="k">Training loss<span className="lora-noisy">noisy</span><span className="spacer" /><span className="series"><span><i style={{ "--c": "var(--cat-1)" } as CSSProperties} />moving average</span></span></div>
        <svg className="ch small" viewBox={`0 0 ${String(W)} 44`} preserveAspectRatio="none" aria-hidden="true">
          <line className="grid" x1="0" y1="22" x2={W} y2="22" />
          {data.train.length ? <polyline fill="none" stroke="var(--cat-1)" strokeWidth="1.2" vectorEffect="non-scaling-stroke" points={path(data.train, x, ty)} /> : null}
        </svg>
      </div>
      {table ? (
        <div className="table-wrap" style={{ maxHeight: 220, overflow: "auto" }}>
          <table className="t dense">
            <caption className="sr-only">Validation loss by step</caption>
            <thead><tr><th className="r">Step</th><th className="r">Validation loss</th>{scratch ? null : <th className="r">Base</th>}</tr></thead>
            <tbody>{data.val.map(([s, v]) => <tr key={s}><td className="r">{count(s)}</td><td className="r">{v.toFixed(4)}</td>{scratch ? null : <td className="r">{f4(data.base)}</td>}</tr>)}</tbody>
          </table>
        </div>
      ) : null}
    </div>
  );
}

const imageUrl = (job: string, step: number, i: number) => `/api/v1/jobs/${job}/samples/${String(step)}/${String(i)}.png`;

/** Region 7: the 4 prompts at a sample step; the slider stops only at sample steps, and
 * follows the latest unless moved back. */
export function LoraSamples({ jobId, data }: { jobId: string; data: LoraData }) {
  const samples = useQuery({
    queryKey: ["jobs", jobId, "samples", data.sampleSteps.length],
    queryFn: () => call(() => api.GET("/api/v1/jobs/{job_id}/samples", { params: { path: { job_id: jobId } } })),
  });
  const items = samples.data?.items ?? [];
  const [picked, setPicked] = useState<number | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const close = useRef<HTMLButtonElement>(null);
  const at = picked !== null && picked < items.length ? picked : items.length - 1;
  const current = items[at] ?? null;
  if (!items.length) {
    return (
      <section className="lora-samples" aria-label="Samples">
        <div className="k">Samples</div>
        <div className="lora-empty"><Icon name="image" />Samples appear at step 0 (the base), then every few hundred steps.</div>
      </section>
    );
  }
  const step = current?.step ?? 0;
  return (
    <section className="lora-samples" aria-label="Samples">
      <div className="k">Samples<span className="spacer" />at step <b>{step === 0 ? "0 · base" : count(step)}</b>{step === 0 ? " · LoRA off" : ""}</div>
      <div className="lora-row">
        {current?.prompts.map((p, i) => (
          <button key={`${String(step)}-${String(i)}`} type="button" className="lora-img" onClick={() => { setOpen(i); }} aria-label={`Open full size: ${p}, step ${String(step)}`}>
            <img src={imageUrl(jobId, step, i)} alt={`${p}, at step ${String(step)}`} loading="lazy" />
            <span className="cap" title={p}>{p}</span>
          </button>
        ))}
      </div>
      <div className="lora-slider">
        <label htmlFor={`lora-step-${jobId}`}>Step</label>
        <input
          id={`lora-step-${jobId}`}
          type="range"
          min={0}
          max={items.length - 1}
          step={1}
          value={at}
          aria-valuetext={step === 0 ? "step 0, the base" : `step ${count(step)}`}
          onChange={(e) => { const v = Number(e.target.value); setPicked(v === items.length - 1 ? null : v); }}
        />
        <span><b>{count(step)}</b>{picked === null ? " · latest" : ""}</span>
      </div>
      <div className="lora-ticks" aria-hidden="true"><span>{items[0]?.step === 0 ? "0 · base" : count(items[0]?.step)}</span><span>{count(items[items.length - 1]?.step)}</span></div>
      <Modal
        open={open !== null && current !== null}
        onOpenChange={(o) => { if (!o) setOpen(null); }}
        title={`Sample ${String((open ?? 0) + 1)} of ${String(current?.prompts.length ?? 0)}, step ${count(step)}`}
        icon={<Icon name="image" />}
        width={600}
        initialFocus={close}
        footer={<><span className="spacer" /><Button ref={close} size="sm" variant="ghost" onClick={() => { setOpen(null); }}>Close <kbd>Esc</kbd></Button></>}
      >
        <div className="gen-big">
          {open !== null && current ? <img src={imageUrl(jobId, step, open)} alt={`${current.prompts[open] ?? ""}, step ${String(step)}, full size`} width={512} height={512} /> : null}
          {open !== null && current ? <p className="sub">{current.prompts[open]}</p> : null}
        </div>
      </Modal>
    </section>
  );
}

/** A completed run: the adapter it registered and what follows (frame C). */
export function LoraResult({ job, data }: { job: Job; data: LoraData }) {
  const metrics = stageOf(job, data.stage)?.metrics ?? {};
  const seq2seq = data.stage === "seq2seq";
  const versionId = data.versionId ?? (typeof metrics.model_version_id === "string" ? metrics.model_version_id : null);
  const val = num(metrics.val_loss);
  const base = num(metrics.base_val_loss) ?? data.base;
  const scratch = isScratch(job);
  const adapter = num(metrics.adapter_bytes) ?? num(metrics.model_bytes) ?? data.adapterBytes;
  const page = scratch ? "the model’s page" : "the adapter’s page";
  const report = useQuery({
    queryKey: ["model-versions", versionId, "reports"],
    queryFn: () => call(() => api.GET("/api/v1/model-versions/{version_id}/reports", { params: { path: { version_id: versionId ?? "" } } })),
    enabled: versionId !== null,
  });
  const version = useQuery({
    queryKey: ["model-versions", versionId],
    queryFn: () => call(() => api.GET("/api/v1/model-versions/{version_id}", { params: { path: { version_id: versionId ?? "" } } })),
    enabled: versionId !== null,
  });
  if (!versionId) return null;
  const lineage = version.data ? `/models/${version.data.lineage_id}?version=${versionId}` : "/models";
  const reports = report.data?.items ?? [];
  const building = report.data?.building ?? null;
  return (
    <>
      <div className="lora-result" role="status">
        <Icon name="check" />
        <div>
          <h2>Registered <Link className="mono" to={lineage}>{versionId}</Link>{version.data ? ` · ${version.data.lineage_name}` : ""}</h2>
          {scratch ? (
            <p>The whole model, <b>{adapter === null ? "—" : bytes(adapter)}</b>, from random weights; validation loss <b>{f4(val)}</b>. It is for comparing with MarianMT, so it is not offered in chat.</p>
          ) : <p>Adapter <b>{adapter === null ? "—" : bytes(adapter)}</b>{version.data?.base_model ? <> on <span className="mono">{version.data.base_model.replace(/@(.{7}).*/, "@$1")}</span></> : null}; validation loss <b>{f4(val)}</b> against the base’s <b>{f4(base)}</b>.</p>}
        </div>
        <span className="acts">
          <Link className="btn" to={lineage}><Icon name="grid" />Open on Models</Link>
          {scratch ? null : seq2seq ? (
            <Link className="btn primary" to={`/chat?adapter=${versionId}`}><Icon name="translate" />Translate with this adapter</Link>
          ) : (
            <Link className="btn primary" to={`/chat?lora=${versionId}`}><Icon name="wand" />Generate with this LoRA</Link>
          )}
        </span>
      </div>
      {building ? (
        <div className="lora-next" role="status"><Icon name="clock" /><span>{seq2seq ? "A translation report was queued" : "Before/after report"}: <Link className="mono" to={`/jobs/${building.id}`}>{building.id}</Link> {building.state === "running" ? "building" : "queued"}, about {scratch ? "4" : seq2seq ? "2" : "20"} min. It appears on {page} on Models.</span></div>
      ) : reports.length ? (
        <div className="lora-next" role="status"><Icon name="report" /><span>{seq2seq ? "Translation report" : "Before/after report"} built: <Link to={lineage}>on {page}</Link>.</span></div>
      ) : null}
    </>
  );
}
