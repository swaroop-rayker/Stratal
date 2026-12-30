// SCR-04 v2, the parts of the live job view that are about training (mockup SCR-04v2_v1,
// G2 approved 2026-11-17): the epochs strip with checkpoints (RUN-1.3), the training charts
// (RUN-1.8), the paused and stalled banners (RUN-1.2, RUN-1.6, RUN-1.7) and the device
// benchmark (RUN-1.9). Everything is derived from the job's events.
import { useQuery } from "@tanstack/react-query";
import { type CSSProperties, Fragment, type KeyboardEvent, useEffect, useMemo, useState } from "react";

import { api, call, type Job, type Schemas, type StreamEvent } from "../../api/client";
import type { Feed } from "../../api/stream";
import { Icon } from "../../components/ui";
import { clock, duration } from "../../lib/format";
import { isTraining, runningStage, trainingPosition } from "./jobs";

type Metrics = Record<string, unknown>;

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function metrics(e: StreamEvent): Metrics {
  return e.metrics ?? {};
}

export interface StepPoint {
  step: number;
  loss: number | null;
  /** Per-output training losses keyed by output name (BUILD-2.9.AC1, e.g. ``loss_lm_head``). */
  losses: Record<string, number>;
  /** The run's score metric at this step (see SCORES), whatever the task. */
  score: number | null;
  lr: number | null;
  gradNorm: number | null;
  stepMs: number | null;
  samplesPerS: number | null;
}

export interface EpochPoint {
  epoch: number;
  trainLoss: number | null;
  trainScore: number | null;
  valLoss: number | null;
  valScore: number | null;
  trainLosses: Record<string, number>;
  valLosses: Record<string, number>;
}

/** The score metrics a run may report beside its loss, in the order one is chosen when a run
 * reports several: classification's first, then regression's. ``percent`` shows it as a %. */
export const SCORES: readonly { key: string; label: string; percent: boolean; higherIsBetter: boolean }[] = [
  { key: "accuracy", label: "Accuracy", percent: true, higherIsBetter: true },
  { key: "macro_f1", label: "Macro F1", percent: false, higherIsBetter: true },
  { key: "f1", label: "F1", percent: false, higherIsBetter: true },
  { key: "map50", label: "mAP@50", percent: false, higherIsBetter: true },
  { key: "miou", label: "mIoU", percent: false, higherIsBetter: true },
  { key: "i2t_r1", label: "I2T R@1", percent: true, higherIsBetter: true },
  { key: "i2t_r5", label: "I2T R@5", percent: true, higherIsBetter: true },
  { key: "t2i_r1", label: "T2I R@1", percent: true, higherIsBetter: true },
  { key: "t2i_r5", label: "T2I R@5", percent: true, higherIsBetter: true },
  { key: "text_bpb", label: "Text BPB", percent: false, higherIsBetter: false },
  { key: "rmse", label: "RMSE", percent: false, higherIsBetter: false },
  { key: "mae", label: "MAE", percent: false, higherIsBetter: false },
  { key: "mse", label: "MSE", percent: false, higherIsBetter: false },
  { key: "r2", label: "R²", percent: false, higherIsBetter: true },
  { key: "d_real", label: "D(real)", percent: false, higherIsBetter: true },
];

export type Score = (typeof SCORES)[number];

/** The first score in SCORES that these metrics carry, under ``prefix`` (``""``, ``val_``, ``train_``). */
function scoreIn(m: Metrics, prefix: string): Score | null {
  return SCORES.find((s) => num(m[`${prefix}${s.key}`]) !== null) ?? null;
}

export interface Checkpoint {
  step: number;
  /** The epoch the checkpoint was written in, or at the end of. */
  epoch: number;
  atEpochEnd: boolean;
}

export interface Pause {
  /** Completed epochs when the job paused: the gap is drawn after this one. */
  afterEpoch: number;
  heat: boolean;
  at: string;
  temperature: number | null;
}

export interface Bench {
  gpu: number | null;
  cpu: number | null;
  choice: "gpu" | "cpu" | null;
  cached: boolean;
}

export interface TrainingData {
  steps: StepPoint[];
  epochs: EpochPoint[];
  checkpoints: Checkpoint[];
  pauses: Pause[];
  bench: Bench | null;
  /** A fine-tune's validation before step 1 (RUN-1.10.AC1): the val curves' starting point,
   * not an epoch done. */
  baseline: EpochPoint | null;
  /** The score metric the run reports, from its first event that has one; null until then. */
  score: Score | null;
  /** Sorted names of per-output losses emitted by a multi-output v2 run (BUILD-2.9.AC1). */
  lossNames: string[];
  /** Latest LM metrics (RUN-1.16). */
  lm: { perplexity: number | null; bpb: number | null; tokensPerS: number | null } | null;
  /** Latest MoE router health telemetry (RUN-1.21). */
  router: { entropy: number; maxLoad: number; deadExperts: number; loads: number[] } | null;
  /** Periodic greedy sample completions during LM training (RUN-1.16, open point 16b). */
  samples: { step: number; text: string }[];
  /** Latest generative training metrics (RUN-1.17 GAN / RUN-1.18 DiT & UNet). */
  gen: {
    lossG: number | null;
    lossD: number | null;
    dReal: number | null;
    dFake: number | null;
    gp: number | null;
    emaValLoss: number | null;
    quartiles: Record<string, number>;
    sampleSteps: number[];
  } | null;
  /** Latest dense prediction & multimodal training metrics (RUN-1.19, RUN-1.20, RUN-1.22). */
  m19: {
    kind: "detection" | "segmentation" | "multimodal_dual" | "multimodal_caption" | "multimodal_hybrid";
    valMap50: number | null;
    valMiou: number | null;
    lossCls: number | null;
    lossBox: number | null;
    lossCtr: number | null;
    lossHeat: number | null;
    lossWh: number | null;
    lossOff: number | null;
    lossCe: number | null;
    lossDice: number | null;
    temperature: number | null;
    valI2tR1: number | null;
    valI2tR5: number | null;
    valT2iR1: number | null;
    valT2iR5: number | null;
    valPerplexity: number | null;
    lossText: number | null;
    lossVision: number | null;
    valTextBpb: number | null;
    valVisionLoss: number | null;
    textMixRatio: number | null;
    sampleSteps: number[];
  } | null;
}

function prefixedNums(m: Metrics, prefix: string): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(m)) {
    if (!k.startsWith(prefix)) continue;
    const n = num(v);
    if (n !== null) out[k.slice(prefix.length)] = n;
  }
  return out;
}

const CHECKPOINT_END = /end of epoch (\d+)/;
const CHECKPOINT_IN = /in epoch (\d+), step (\d+)/;

/** Everything SCR-04 v2 shows about a training run, from its events in order. */
export function deriveTraining(events: StreamEvent[]): TrainingData {
  const data: TrainingData = {
    steps: [],
    epochs: [],
    checkpoints: [],
    pauses: [],
    bench: null,
    baseline: null,
    score: null,
    lossNames: [],
    lm: null,
    router: null,
    samples: [],
    gen: null,
    m19: null,
  };
  const lossNameSet = new Set<string>();
  let heatSinceResume: number | null = null;
  let sawHeat = false;
  for (const e of events) {
    const m = metrics(e);
    if (e.type === "action" && m.code === "thermal_pause") {
      sawHeat = true;
      heatSinceResume = num(m.gpu_temp_c);
    }
    if (e.type === "job_state") {
      if (m.to === "paused") {
        data.pauses.push({ afterEpoch: data.epochs.length, heat: sawHeat, at: e.ts, temperature: heatSinceResume });
      }
      if (m.to === "queued") {
        sawHeat = false;
        heatSinceResume = null;
      }
      continue;
    }
    if (e.stage !== "train" && e.stage !== "adapter") continue;
    if (e.type === "stage_progress" && e.substage === "train" && e.step !== null) {
      const stepLosses = prefixedNums(m, "loss_");
      for (const name of Object.keys(stepLosses)) lossNameSet.add(name);
      const ppl = num(m.perplexity);
      const tps = num(m.tokens_per_s);
      if (ppl !== null || tps !== null) {
        data.lm = {
          perplexity: ppl ?? data.lm?.perplexity ?? null,
          bpb: num(m.bpb) ?? data.lm?.bpb ?? null,
          tokensPerS: tps ?? data.lm?.tokensPerS ?? null,
        };
      }
      const entropy = num(m.router_entropy);
      const maxLoad = num(m.max_expert_load);
      const dead = num(m.dead_experts);
      if (entropy !== null && maxLoad !== null && dead !== null) {
        const loads: number[] = [];
        for (let i = 0; i < 64; i += 1) {
          const lv = num(m[`expert_load_${String(i)}`]);
          if (lv === null) break;
          loads.push(lv);
        }
        data.router = { entropy, maxLoad, deadExperts: dead, loads };
      }
      const lCls = num(m.loss_cls);
      const lBox = num(m.loss_box);
      const lCtr = num(m.loss_ctr);
      const lHeat = num(m.loss_heat);
      const lWh = num(m.loss_wh);
      const lOff = num(m.loss_off);
      const lCe = num(m.loss_ce);
      const lDice = num(m.loss_dice);
      const temp = num(m.temperature);
      const lText = num(m.loss_text);
      const lVision = num(m.loss_vision);
      const mixR = num(m.text_mix_ratio);
      if (
        lCls !== null ||
        lHeat !== null ||
        lCe !== null ||
        temp !== null ||
        lText !== null ||
        lVision !== null ||
        mixR !== null
      ) {
        const detectedKind =
          lText !== null || lVision !== null || mixR !== null
            ? "multimodal_hybrid"
            : lCe !== null
              ? "segmentation"
              : lCls !== null || lHeat !== null
                ? "detection"
                : "multimodal_dual";
        const prev = data.m19 ?? {
          kind: detectedKind,
          valMap50: null,
          valMiou: null,
          lossCls: null,
          lossBox: null,
          lossCtr: null,
          lossHeat: null,
          lossWh: null,
          lossOff: null,
          lossCe: null,
          lossDice: null,
          temperature: null,
          valI2tR1: null,
          valI2tR5: null,
          valT2iR1: null,
          valT2iR5: null,
          valPerplexity: null,
          lossText: null,
          lossVision: null,
          valTextBpb: null,
          valVisionLoss: null,
          textMixRatio: null,
          sampleSteps: [],
        };
        data.m19 = {
          ...prev,
          kind: detectedKind === "multimodal_hybrid" ? "multimodal_hybrid" : prev.kind,
          lossCls: lCls ?? prev.lossCls,
          lossBox: lBox ?? prev.lossBox,
          lossCtr: lCtr ?? prev.lossCtr,
          lossHeat: lHeat ?? prev.lossHeat,
          lossWh: lWh ?? prev.lossWh,
          lossOff: lOff ?? prev.lossOff,
          lossCe: lCe ?? prev.lossCe,
          lossDice: lDice ?? prev.lossDice,
          temperature: temp ?? prev.temperature,
          lossText: lText ?? prev.lossText,
          lossVision: lVision ?? prev.lossVision,
          textMixRatio: mixR ?? prev.textMixRatio,
        };
      }
      data.steps.push({
        step: e.step,
        loss: num(m.loss),
        losses: stepLosses,
        score: (() => {
          data.score ??= scoreIn(m, "");
          return data.score ? num(m[data.score.key]) : null;
        })(),
        lr: num(m.learning_rate),
        gradNorm: num(m.grad_norm),
        stepMs: num(m.step_ms),
        samplesPerS: num(m.samples_per_s),
      });
    } else if (e.substage === "validate") {
      const epoch = num(m.epoch);
      data.score ??= scoreIn(m, "val_") ?? scoreIn(m, "train_");
      const key = data.score?.key;
      const trainLosses = prefixedNums(m, "train_loss_");
      const valLosses = prefixedNums(m, "val_loss_");
      const valPpl = num(m.val_perplexity);
      const valBpb = num(m.val_bpb);
      if (valPpl !== null || valBpb !== null) {
        data.lm = {
          perplexity: valPpl ?? data.lm?.perplexity ?? null,
          bpb: valBpb ?? data.lm?.bpb ?? null,
          tokensPerS: data.lm?.tokensPerS ?? null,
        };
      }
      const vMap50 = num(m.val_map50);
      const vMiou = num(m.val_miou);
      const vI2t1 = num(m.val_i2t_r1);
      const vI2t5 = num(m.val_i2t_r5);
      const vT2i1 = num(m.val_t2i_r1);
      const vT2i5 = num(m.val_t2i_r5);
      const vTemp = num(m.temperature);
      const vTextBpb = num(m.val_text_bpb);
      const vVisLoss = num(m.val_vision_loss);
      const vMix = num(m.text_mix_ratio);
      if (
        vMap50 !== null ||
        vMiou !== null ||
        vI2t1 !== null ||
        vT2i1 !== null ||
        vTextBpb !== null ||
        vVisLoss !== null ||
        (valPpl !== null && valBpb === null)
      ) {
        const detectedKind =
          vTextBpb !== null || vVisLoss !== null
            ? "multimodal_hybrid"
            : vMap50 !== null
              ? "detection"
              : vMiou !== null
                ? "segmentation"
                : vI2t1 !== null || vT2i1 !== null
                  ? "multimodal_dual"
                  : "multimodal_caption";
        const prev = data.m19 ?? {
          kind: detectedKind,
          valMap50: null,
          valMiou: null,
          lossCls: null,
          lossBox: null,
          lossCtr: null,
          lossHeat: null,
          lossWh: null,
          lossOff: null,
          lossCe: null,
          lossDice: null,
          temperature: null,
          valI2tR1: null,
          valI2tR5: null,
          valT2iR1: null,
          valT2iR5: null,
          valPerplexity: null,
          lossText: null,
          lossVision: null,
          valTextBpb: null,
          valVisionLoss: null,
          textMixRatio: null,
          sampleSteps: [],
        };
        const stepForSample = e.step ?? num(m.sample_step);
        const nextSteps =
          stepForSample !== null && !prev.sampleSteps.includes(stepForSample)
            ? [...prev.sampleSteps, stepForSample].sort((a, b) => a - b)
            : prev.sampleSteps;
        data.m19 = {
          ...prev,
          kind: detectedKind,
          valMap50: vMap50 ?? prev.valMap50,
          valMiou: vMiou ?? prev.valMiou,
          temperature: vTemp ?? prev.temperature,
          valI2tR1: vI2t1 ?? prev.valI2tR1,
          valI2tR5: vI2t5 ?? prev.valI2tR5,
          valT2iR1: vT2i1 ?? prev.valT2iR1,
          valT2iR5: vT2i5 ?? prev.valT2iR5,
          valPerplexity: valPpl ?? prev.valPerplexity,
          valTextBpb: vTextBpb ?? prev.valTextBpb,
          valVisionLoss: vVisLoss ?? prev.valVisionLoss,
          textMixRatio: vMix ?? prev.textMixRatio,
          sampleSteps: nextSteps,
        };
      }
      for (const name of [...Object.keys(trainLosses), ...Object.keys(valLosses)]) {
        lossNameSet.add(name);
      }
      const point =
        epoch === null
          ? null
          : {
              epoch,
              trainLoss: num(m.train_loss),
              trainScore: key ? num(m[`train_${key}`]) : null,
              valLoss: num(m.val_loss),
              valScore: key ? num(m[`val_${key}`]) : null,
              trainLosses,
              valLosses,
            };
      if (point && epoch === 0) data.baseline = point;
      else if (point) {
        data.epochs = data.epochs.filter((x) => x.epoch !== epoch);
        data.epochs.push(point);
      }
    } else if (e.substage === "checkpoint") {
      const step = num(m.checkpoint_step);
      const end = CHECKPOINT_END.exec(e.message);
      const within = CHECKPOINT_IN.exec(e.message);
      if (step !== null && (end || within)) {
        data.checkpoints.push({ step, epoch: Number((end ?? within)?.[1]), atEpochEnd: end !== null });
      }
    } else if (e.substage === "sample") {
      const step = num(m.sample_step) ?? e.step;
      if (step !== null) {
        data.samples.push({ step, text: e.message.replace(/^Sample at step \d+:\s*/, "") });
      }
    } else if (e.substage === "epoch") {
      const lg = num(m.loss_g);
      const ld = num(m.loss_d);
      const emaV = num(m.ema_val_loss);
      const qs: Record<string, number> = {};
      for (const q of ["q1", "q2", "q3", "q4"]) {
        const v = num(m[`val_${q}`]);
        if (v !== null) qs[q] = v;
      }
      if (lg !== null || ld !== null || emaV !== null || Object.keys(qs).length > 0) {
        data.gen = {
          lossG: lg ?? data.gen?.lossG ?? null,
          lossD: ld ?? data.gen?.lossD ?? null,
          dReal: num(m.d_real) ?? data.gen?.dReal ?? null,
          dFake: num(m.d_fake) ?? data.gen?.dFake ?? null,
          gp: num(m.gp) ?? data.gen?.gp ?? null,
          emaValLoss: emaV ?? data.gen?.emaValLoss ?? null,
          quartiles: Object.keys(qs).length > 0 ? qs : (data.gen?.quartiles ?? {}),
          sampleSteps: data.gen?.sampleSteps ?? [],
        };
      }
    } else if (e.substage === "samples") {
      const sStep = num(m.sample_step);
      if (sStep !== null) {
        const prev = data.gen ?? {
          lossG: null,
          lossD: null,
          dReal: null,
          dFake: null,
          gp: null,
          emaValLoss: null,
          quartiles: {},
          sampleSteps: [],
        };
        if (!prev.sampleSteps.includes(sStep)) {
          prev.sampleSteps = [...prev.sampleSteps, sStep].sort((a, b) => a - b);
        }
        data.gen = prev;
      }
    } else if (e.substage === "device") {
      const bench = data.bench ?? { gpu: null, cpu: null, choice: null, cached: false };
      bench.gpu = num(m.device_gpu_step_ms) ?? bench.gpu;
      bench.cpu = num(m.device_cpu_step_ms) ?? bench.cpu;
      if (m.device_choice === "gpu" || m.device_choice === "cpu") bench.choice = m.device_choice;
      if (m.device_benchmark_cached === 1) bench.cached = true;
      data.bench = bench;
    }
  }
  data.steps.sort((a, b) => a.step - b.step);
  data.epochs.sort((a, b) => a.epoch - b.epoch);
  data.lossNames = [...lossNameSet].sort();
  return data;
}

const PAGE = 500;
const MAX_PAGES = 40;

/** The job's whole event history, then its live events; one list, in order, without repeats. */
export function useTrainingEvents(jobId: string, feed: Feed | null, enabled: boolean): StreamEvent[] {
  const history = useQuery({
    queryKey: ["jobs", jobId, "training-events"],
    queryFn: async () => {
      const all: StreamEvent[] = [];
      let cursor: string | null = null;
      for (let page = 0; page < MAX_PAGES; page++) {
        const after: string | null = cursor;
        const result: Schemas["EventList"] = await call(() =>
          api.GET("/api/v1/jobs/{job_id}/events", {
            params: { path: { job_id: jobId }, query: { limit: PAGE, ...(after ? { cursor: after } : {}) } },
          }),
        );
        all.push(...result.items);
        cursor = result.next_cursor;
        if (!cursor) break;
      }
      return all;
    },
    enabled,
  });
  const [live, setLive] = useState<StreamEvent[]>([]);
  useEffect(() => {
    if (!feed) return;
    return feed.on("event", (e: StreamEvent) => {
      setLive((l) => [...l, e]);
    });
  }, [feed]);
  return useMemo(() => {
    const seen = new Set<string>();
    const merged: StreamEvent[] = [];
    for (const e of [...(history.data ?? []), ...live]) {
      if (seen.has(e.event_uid)) continue;
      seen.add(e.event_uid);
      merged.push(e);
    }
    return merged;
  }, [history.data, live]);
}

function trainStageOf(job: Job) {
  return job.stages.find((s) => s.name === "train" || s.name === "train_classical") ?? job.stages[0] ?? null;
}

function configOf(job: Job): { epochs: number | null; lr: number | null; schedule: string | null } {
  const config: Metrics = trainStageOf(job)?.config ?? {};
  return {
    epochs: num(config.epochs),
    lr: num(config.learning_rate),
    schedule: typeof config.schedule === "string" ? config.schedule : null,
  };
}

/** Region 4: one segment per epoch in job-state colours, checkpoints as diamonds (the kept
 * one filled), and pauses as dashed amber gaps. */
export function Epochs({ job, data }: { job: Job; data: TrainingData }) {
  const { epochs } = configOf(job);
  if (!epochs) return null;
  const stage = runningStage(job);
  const position = trainingPosition(stage);
  const done = data.epochs.length;
  const running = job.state === "running" || job.state === "stalled";
  const finished = job.state === "completed";
  const latest = finished ? null : (data.checkpoints[data.checkpoints.length - 1] ?? null);
  const perEpoch = stage?.total && epochs ? stage.total / epochs : null;
  const items = Array.from({ length: epochs }, (_, i) => i + 1);
  return (
    <>
      <div className="epochs" role="list" aria-label="Epochs">
        {items.map((n) => {
          const state =
            n <= done ? "completed" : n === done + 1 && running ? "running" : n === done + 1 && job.state === "failed" ? "failed" : "pending";
          const checkpointed = data.checkpoints.some((c) => c.epoch === n && c.atEpochEnd) || (latest?.epoch === n);
          const kept = latest !== null && latest.epoch === n;
          const within =
            state === "running" && perEpoch && position.step !== null ? Math.min(99, Math.floor((position.step / perEpoch) * 100)) : null;
          const gaps = data.pauses.filter((p) => p.afterEpoch === n);
          return (
            <Fragment key={n}>
              <div
                className={`ep ${state}`}
                role="listitem"
                aria-label={`Epoch ${String(n)}: ${state}${checkpointed ? (kept ? ", checkpoint kept" : ", checkpoint removed") : ""}`}
              >
                {n}
                {within !== null ? ` · ${String(within)}%` : ""}
                {checkpointed ? <i className={kept ? "ck kept" : "ck"} /> : null}
              </div>
              {gaps.map((g) => (
                <div key={g.at} className="ep gap" role="listitem" aria-label={`Paused ${g.heat ? "for heat" : "by you"} at ${clock(g.at)}`}>
                  {g.heat ? "heat" : "paused"}
                </div>
              ))}
            </Fragment>
          );
        })}
      </div>
      <div className="eplegend" aria-hidden="true">
        <span>
          <i className="ck" />
          checkpoint (removed)
        </span>
        <span>
          <i className="ck kept" />
          checkpoint kept
        </span>
        <span>one every epoch and at least every 5 min</span>
      </div>
    </>
  );
}

// ---------------------------------------------------------------- charts (region 5)

const W = 100;
const H = 58;

function thin<T>(values: T[], max = 200): T[] {
  if (values.length <= max) return values;
  const every = values.length / max;
  return Array.from({ length: max }, (_, i) => values[Math.floor(i * every)] as T);
}

interface Scale {
  x: (v: number) => number;
  y: (v: number) => number;
}

function scale(xs: number[], ys: number[], xMax: number): Scale {
  const lo = Math.min(...ys);
  const hi = Math.max(...ys);
  const pad = hi === lo ? Math.max(Math.abs(hi) * 0.1, 1e-6) : (hi - lo) * 0.1;
  const y0 = lo - pad;
  const y1 = hi + pad;
  const top = Math.max(xMax, ...xs, 1);
  return { x: (v) => (v / top) * W, y: (v) => H - 2 - ((v - y0) / (y1 - y0)) * (H - 4) };
}

function TrainChart({ train, val, xMax }: { train: [number, number][]; val: [number, number][]; xMax: number }) {
  if (train.length + val.length === 0) return <svg className="ch" viewBox={`0 0 ${String(W)} ${String(H)}`} aria-hidden="true" />;
  const s = scale([...train, ...val].map((p) => p[0]), [...train, ...val].map((p) => p[1]), xMax);
  const pts = (ps: [number, number][]) => ps.map(([x, y]) => `${s.x(x).toFixed(1)},${s.y(y).toFixed(1)}`).join(" ");
  return (
    <svg className="ch" viewBox={`0 0 ${String(W)} ${String(H)}`} preserveAspectRatio="none" aria-hidden="true">
      <line className="grid" x1="0" y1={H / 2} x2={W} y2={H / 2} />
      <polyline fill="none" stroke="var(--cat-1)" strokeWidth="1.4" vectorEffect="non-scaling-stroke" points={pts(thin(train))} />
      {val.length ? (
        <>
          <polyline fill="none" stroke="var(--cat-2)" strokeWidth="1.2" strokeDasharray="3 3" vectorEffect="non-scaling-stroke" points={pts(val)} />
          <g fill="var(--cat-2)">
            {val.map(([x, y]) => (
              <circle key={x} cx={s.x(x)} cy={s.y(y)} r="1.8" />
            ))}
          </g>
        </>
      ) : null}
    </svg>
  );
}

function Line({ values, xMax, color = "var(--cat-1)" }: { values: [number, number][]; xMax: number; color?: string }) {
  if (!values.length) return <svg className="ch" viewBox={`0 0 ${String(W)} ${String(H)}`} aria-hidden="true" />;
  const s = scale(values.map((p) => p[0]), values.map((p) => p[1]), xMax);
  return (
    <svg className="ch" viewBox={`0 0 ${String(W)} ${String(H)}`} preserveAspectRatio="none" aria-hidden="true">
      <line className="grid" x1="0" y1={H / 2} x2={W} y2={H / 2} />
      <polyline
        fill="none"
        stroke={color}
        strokeWidth="1.4"
        vectorEffect="non-scaling-stroke"
        points={thin(values).map(([x, y]) => `${s.x(x).toFixed(1)},${s.y(y).toFixed(1)}`).join(" ")}
      />
    </svg>
  );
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

function series(steps: StepPoint[], key: Exclude<keyof StepPoint, "step" | "losses">): [number, number][] {
  return steps.flatMap((p): [number, number][] => {
    const value = p[key];
    return value === null ? [] : [[p.step, value]];
  });
}

function lossSeries(steps: StepPoint[], name: string): [number, number][] {
  return steps.flatMap((p): [number, number][] => {
    const value = p.losses[name];
    return value === undefined ? [] : [[p.step, value]];
  });
}

function Key() {
  return (
    <span className="series">
      <span>
        <i style={{ "--c": "var(--cat-1)" } as CSSProperties} />
        train
      </span>
      <span>
        <i className="dot" style={{ "--c": "var(--cat-2)" } as CSSProperties} />
        val
      </span>
    </span>
  );
}

const fixed = (v: number | null, digits: number) => (v === null ? "—" : v.toFixed(digits));

/** Region 5: loss and the run's score metric (train line, validation dots), learning rate, gradient norm
 * and step time. Clicking any chart opens the table view with the same numbers. */
export function TrainingCharts({ job, data }: { job: Job; data: TrainingData }) {
  const [table, setTable] = useState(false);
  const { epochs, lr, schedule } = configOf(job);
  const stage = trainStageOf(job);
  const total = stage?.total ?? data.steps[data.steps.length - 1]?.step ?? 1;
  const perEpoch = epochs ? total / epochs : 1;
  const last = data.steps[data.steps.length - 1] ?? null;
  const lastEpoch = data.epochs[data.epochs.length - 1] ?? null;
  const score = data.score;
  const label = score?.label ?? "Score";
  const scale = (v: number) => (score?.percent ? 100 * v : v);
  const show = (v: number | null) => (v === null ? "—" : score?.percent ? `${(100 * v).toFixed(1)}%` : v.toFixed(3));
  const valAt = (key: "valLoss" | "valScore") =>
    (data.baseline ? [data.baseline, ...data.epochs] : data.epochs).flatMap((e) => (e[key] !== null ? [[e.epoch * perEpoch, e[key]] as [number, number]] : []));
  const grads = data.steps.flatMap((p) => (p.gradNorm !== null ? [p.gradNorm] : []));
  const times = data.steps.flatMap((p) => (p.stepMs !== null ? [p.stepMs] : []));
  const toggle = { role: "button", tabIndex: 0, onClick: () => { setTable((t) => !t); }, onKeyDown: (e: KeyboardEvent) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setTable((t) => !t); } }, "aria-expanded": table };
  return (
    <>
      <div className="tcharts">
        <div className="tchart" {...toggle} aria-label={`Loss: train ${fixed(last?.loss ?? null, 3)}, validation ${fixed(lastEpoch?.valLoss ?? null, 3)}. Opens the table view.`}>
          <div className="k">
            Loss<span className="spacer" />
            <Key />
          </div>
          <div className="v">{fixed(last?.loss ?? null, 3)}</div>
          <div className="d">
            {lastEpoch?.valLoss !== null && lastEpoch ? <>val <b>{fixed(lastEpoch.valLoss, 3)}</b> after epoch {lastEpoch.epoch}</> : "no validation yet"}
          </div>
          <TrainChart train={series(data.steps, "loss")} val={valAt("valLoss")} xMax={total} />
        </div>
        <div className="tchart" {...toggle} aria-label={`${label}: train ${show(last?.score ?? null)}${score ? (score.higherIsBetter ? ", higher is better" : ", lower is better") : ""}. Opens the table view.`}>
          <div className="k">
            {label}<span className="spacer" />
            <Key />
          </div>
          <div className="v">
            {last?.score !== null && last ? (score?.percent ? (100 * last.score).toFixed(1) : last.score.toFixed(3)) : "—"}
            {score?.percent ? <small style={{ fontSize: "var(--fs-12)", color: "var(--text-muted)" }}>%</small> : null}
          </div>
          <div className="d">
            {lastEpoch?.valScore !== null && lastEpoch ? <>val <b>{show(lastEpoch.valScore)}</b> after epoch {lastEpoch.epoch}</> : score ? "no validation yet" : "no score reported yet"}
          </div>
          <TrainChart
            train={series(data.steps, "score").map(([x, y]) => [x, scale(y)])}
            val={valAt("valScore").map(([x, y]) => [x, scale(y)])}
            xMax={total}
          />
        </div>
        <div className="tchart" {...toggle} aria-label="Learning rate. Opens the table view.">
          <div className="k">Learning rate</div>
          <div className="v" style={{ fontSize: "var(--fs-16)" }}>{last?.lr !== null && last ? last.lr.toExponential(1) : "—"}</div>
          <div className="d">{schedule ?? "—"}{lr !== null ? `, from ${lr.toExponential(1)}` : ""}</div>
          <Line values={series(data.steps, "lr")} xMax={total} />
        </div>
        <div className="tchart" {...toggle} aria-label="Gradient norm. Opens the table view.">
          <div className="k">Grad norm</div>
          <div className="v" style={{ fontSize: "var(--fs-16)" }}>{fixed(last?.gradNorm ?? null, 2)}</div>
          <div className="d">median {fixed(median(grads), 2)}</div>
          <Line values={series(data.steps, "gradNorm")} xMax={total} />
        </div>
        <div className="tchart" {...toggle} aria-label="Step time. Opens the table view.">
          <div className="k">Step time</div>
          <div className="v" style={{ fontSize: "var(--fs-16)" }}>{last?.stepMs !== null && last ? `${String(Math.round(last.stepMs))} ms` : "—"}</div>
          <div className="d">p95 {quantile(times, 0.95) !== null ? `${String(Math.round(quantile(times, 0.95) ?? 0))} ms` : "—"}</div>
          <Line values={series(data.steps, "stepMs")} xMax={total} />
        </div>
      </div>
      {data.lossNames.length > 0 ? (
        <div className="tcharts" role="region" aria-label="Per-output losses">
          {data.lossNames.map((name) => {
            const cur = last?.losses[name] ?? null;
            const curVal = lastEpoch?.valLosses[name] ?? null;
            const valPts: [number, number][] = (data.baseline ? [data.baseline, ...data.epochs] : data.epochs).flatMap(
              (ep) => {
                const v = ep.valLosses[name];
                return v !== undefined ? [[ep.epoch * perEpoch, v] as [number, number]] : [];
              },
            );
            return (
              <div
                key={name}
                className="tchart"
                {...toggle}
                aria-label={`Loss ${name}: train ${fixed(cur, 3)}, validation ${fixed(curVal, 3)}. Opens the table view.`}
              >
                <div className="k">
                  <span className="mono">loss_{name}</span>
                  <span className="spacer" />
                  <Key />
                </div>
                <div className="v" style={{ fontSize: "var(--fs-16)" }}>{fixed(cur, 3)}</div>
                <div className="d">
                  {curVal !== null && lastEpoch ? (
                    <>val <b>{fixed(curVal, 3)}</b> after epoch {lastEpoch.epoch}</>
                  ) : (
                    "no validation yet"
                  )}
                </div>
                <TrainChart train={lossSeries(data.steps, name)} val={valPts} xMax={total} />
              </div>
            );
          })}
        </div>
      ) : null}
      {table ? (
        <div className="table-wrap">
          <table className="t" aria-label="Training metrics per epoch">
            <thead>
              <tr>
                <th className="r">Epoch</th>
                <th className="r">Train loss</th>
                <th className="r">Val loss</th>
                {data.lossNames.map((name) => (
                  <Fragment key={name}>
                    <th className="r">Train {name}</th>
                    <th className="r">Val {name}</th>
                  </Fragment>
                ))}
                <th className="r">Train {score ? label : "score"}</th>
                <th className="r">Val {score ? label : "score"}</th>
              </tr>
            </thead>
            <tbody>
              {data.epochs.map((e) => (
                <tr key={e.epoch}>
                  <td className="r">{e.epoch}</td>
                  <td className="r">{fixed(e.trainLoss, 4)}</td>
                  <td className="r">{fixed(e.valLoss, 4)}</td>
                  {data.lossNames.map((name) => (
                    <Fragment key={name}>
                      <td className="r">{fixed(e.trainLosses[name] ?? null, 4)}</td>
                      <td className="r">{fixed(e.valLosses[name] ?? null, 4)}</td>
                    </Fragment>
                  ))}
                  <td className="r">{show(e.trainScore)}</td>
                  <td className="r">{show(e.valScore)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
      <LmMoEPanels data={data} />
      <GenTrainingPanels jobId={job.id} data={data} />
      <M19TrainingPanels jobId={job.id} data={data} />
    </>
  );
}

function M19TrainingPanels({ jobId, data }: { jobId: string; data: TrainingData }) {
  if (!data.m19) return null;
  return <M19TrainingPanelsBody jobId={jobId} m={data.m19} />;
}

function M19TrainingPanelsBody({ jobId, m }: { jobId: string; m: NonNullable<TrainingData["m19"]> }) {
  const [stepIdx, setStepIdx] = useState<number | null>(null);
  const diskSamples = useQuery({
    queryKey: ["jobs", jobId, "m19-samples", m.sampleSteps.length],
    queryFn: () =>
      call(() => api.GET("/api/v1/jobs/{job_id}/samples", { params: { path: { job_id: jobId } } })),
  });
  const diskItems = diskSamples.data?.items ?? [];
  const allSteps = Array.from(new Set([...diskItems.map((s) => s.step)])).sort((a, b) => a - b);
  const activeStepIdx =
    stepIdx === null ? allSteps.length - 1 : Math.min(stepIdx, allSteps.length - 1);
  const activeStep = activeStepIdx >= 0 ? (allSteps[activeStepIdx] ?? null) : null;
  const pct = (v: number | null) => (v !== null ? `${(v * 100).toFixed(1)}%` : "—");
  const num4 = (v: number | null) => (v !== null ? v.toFixed(4) : "—");

  return (
    <div style={{ display: "grid", gap: "var(--sp-4)", marginTop: "var(--sp-4)" }} aria-label="Dense and multimodal training telemetry">
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
          gap: "var(--sp-3)",
        }}
      >
        {m.kind === "detection" ? (
          <>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Val mAP@50</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>{num4(m.valMap50)}</div>
            </div>
            {m.lossCls !== null ? (
              <>
                <div className="card" style={{ padding: "var(--sp-3)" }}>
                  <div className="sub">Focal cls loss</div>
                  <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>{num4(m.lossCls)}</div>
                </div>
                <div className="card" style={{ padding: "var(--sp-3)" }}>
                  <div className="sub">GIoU box loss</div>
                  <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>{num4(m.lossBox)}</div>
                </div>
                <div className="card" style={{ padding: "var(--sp-3)" }}>
                  <div className="sub">Centerness loss</div>
                  <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>{num4(m.lossCtr)}</div>
                </div>
              </>
            ) : (
              <>
                <div className="card" style={{ padding: "var(--sp-3)" }}>
                  <div className="sub">Heatmap loss</div>
                  <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>{num4(m.lossHeat)}</div>
                </div>
                <div className="card" style={{ padding: "var(--sp-3)" }}>
                  <div className="sub">Size (wh) loss</div>
                  <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>{num4(m.lossWh)}</div>
                </div>
                <div className="card" style={{ padding: "var(--sp-3)" }}>
                  <div className="sub">Offset loss</div>
                  <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>{num4(m.lossOff)}</div>
                </div>
              </>
            )}
          </>
        ) : m.kind === "segmentation" ? (
          <>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Val mIoU</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>{num4(m.valMiou)}</div>
            </div>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Cross-entropy loss</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>{num4(m.lossCe)}</div>
            </div>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Soft Dice loss</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>{num4(m.lossDice)}</div>
            </div>
          </>
        ) : m.kind === "multimodal_dual" ? (
          <>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">I2T R@1 / R@5</div>
              <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                {pct(m.valI2tR1)} / {pct(m.valI2tR5)}
              </div>
            </div>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">T2I R@1 / R@5</div>
              <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                {pct(m.valT2iR1)} / {pct(m.valT2iR5)}
              </div>
            </div>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Logit scale (1/τ)</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
                {m.temperature !== null ? m.temperature.toFixed(2) : "—"}
              </div>
            </div>
          </>
        ) : m.kind === "multimodal_hybrid" ? (
          <>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Val Text BPB ↓</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
                {m.valTextBpb !== null ? m.valTextBpb.toFixed(3) : "—"}
              </div>
              <div className="sub">forgetting guard</div>
            </div>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Train Text Loss</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
                {num4(m.lossText)}
              </div>
              <div className="sub">causal LM steps</div>
            </div>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Val Vision Loss ↓</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
                {num4(m.valVisionLoss)}
              </div>
              <div className="sub">prefix-masked CE</div>
            </div>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Mix Ratio</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
                {m.textMixRatio !== null ? m.textMixRatio.toFixed(2) : "—"}
              </div>
              <div className="sub">text / vision</div>
            </div>
          </>
        ) : (
          <div className="card" style={{ padding: "var(--sp-3)" }}>
            <div className="sub">Val caption perplexity</div>
            <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
              {m.valPerplexity !== null ? m.valPerplexity.toFixed(2) : "—"}
            </div>
          </div>
        )}
      </div>

      {activeStep !== null ? (
        <div className="card" style={{ padding: "var(--sp-4)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "var(--sp-2)", gap: "var(--sp-2)", flexWrap: "wrap" }}>
            <h3 style={{ margin: 0, fontSize: "var(--fs-14)" }}>
              {m.kind === "detection"
                ? "Validation box overlays"
                : m.kind === "segmentation"
                  ? "Validation mask triptychs"
                  : m.kind === "multimodal_dual"
                    ? "Validation retrieval previews"
                    : m.kind === "multimodal_hybrid"
                      ? "Dual-modality validation previews"
                      : "Validation caption previews"}{" "}
              ({allSteps.length} {allSteps.length === 1 ? "snapshot" : "snapshots"})
            </h3>
            <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
              <input
                type="range"
                aria-label="Validation preview step"
                min={0}
                max={Math.max(0, allSteps.length - 1)}
                step={1}
                value={activeStepIdx}
                onChange={(e) => { setStepIdx(Number(e.target.value)); }}
              />
              <span className="mono sub">step {activeStep}</span>
            </div>
          </div>
          <div
            style={{
              display: "flex",
              justifyContent: "flex-start",
              padding: "var(--sp-2)",
              borderRadius: "var(--r-md)",
              border: "var(--bw) solid var(--border)",
              background: "var(--surface-sunken)",
            }}
          >
            <img
              src={`/api/v1/jobs/${encodeURIComponent(jobId)}/samples/${String(activeStep)}/0.png`}
              alt={`Step ${String(activeStep)} validation visual preview`}
              style={{
                maxWidth: "100%",
                maxHeight: 320,
                width: "auto",
                height: "auto",
                objectFit: "contain",
                display: "block",
                borderRadius: "var(--r-sm)",
              }}
            />
          </div>
        </div>
      ) : null}
    </div>
  );
}

function GenTrainingPanels({ jobId, data }: { jobId: string; data: TrainingData }) {
  if (!data.gen) return null;
  return <GenTrainingPanelsBody jobId={jobId} g={data.gen} />;
}

function GenTrainingPanelsBody({ jobId, g }: { jobId: string; g: NonNullable<TrainingData["gen"]> }) {
  const [stepIdx, setStepIdx] = useState<number | null>(null);
  const diskSamples = useQuery({
    queryKey: ["jobs", jobId, "gen-samples", g.sampleSteps.length],
    queryFn: () =>
      call(() => api.GET("/api/v1/jobs/{job_id}/samples", { params: { path: { job_id: jobId } } })),
  });
  const isGan = g.lossG !== null || g.lossD !== null;
  const qEntries = Object.entries(g.quartiles);
  const maxQ = Math.max(0.001, ...qEntries.map(([, v]) => v));
  const diskItems = diskSamples.data?.items ?? [];
  const allSteps = Array.from(new Set([...g.sampleSteps, ...diskItems.map((s) => s.step)])).sort(
    (a, b) => a - b,
  );
  const activeStepIdx =
    stepIdx === null ? allSteps.length - 1 : Math.min(stepIdx, allSteps.length - 1);
  const activeStep = activeStepIdx >= 0 ? allSteps[activeStepIdx] ?? null : null;
  const activePrompts = diskItems.find((s) => s.step === activeStep)?.prompts ?? [];

  return (
    <div style={{ display: "grid", gap: "var(--sp-4)", marginTop: "var(--sp-4)" }}>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
          gap: "var(--sp-3)",
        }}
      >
        {isGan ? (
          <>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Generator loss</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
                {g.lossG !== null ? g.lossG.toFixed(4) : "—"}
              </div>
            </div>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">Discriminator loss</div>
              <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
                {g.lossD !== null ? g.lossD.toFixed(4) : "—"}
              </div>
            </div>
            <div className="card" style={{ padding: "var(--sp-3)" }}>
              <div className="sub">D(real) / D(fake)</div>
              <div className="mono" style={{ fontSize: "var(--fs-16)", fontWeight: 600 }}>
                {g.dReal !== null ? g.dReal.toFixed(2) : "—"} / {g.dFake !== null ? g.dFake.toFixed(2) : "—"}
              </div>
            </div>
            {g.gp !== null && g.gp > 0 ? (
              <div className="card" style={{ padding: "var(--sp-3)" }}>
                <div className="sub">Gradient penalty</div>
                <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
                  {g.gp.toFixed(4)}
                </div>
              </div>
            ) : null}
          </>
        ) : (
          <div className="card" style={{ padding: "var(--sp-3)" }}>
            <div className="sub">EMA validation MSE</div>
            <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
              {g.emaValLoss !== null ? g.emaValLoss.toFixed(4) : "—"}
            </div>
          </div>
        )}
      </div>

      {qEntries.length > 0 ? (
        <div className="card" style={{ padding: "var(--sp-4)" }}>
          <h3 style={{ margin: "0 0 var(--sp-2)", fontSize: "var(--fs-14)" }}>
            Validation MSE by timestep quartile
          </h3>
          <div style={{ display: "grid", gap: "var(--sp-1)" }}>
            {qEntries.map(([q, val]) => (
              <div
                key={q}
                style={{
                  display: "grid",
                  gridTemplateColumns: "48px 1fr 64px",
                  alignItems: "center",
                  gap: "var(--sp-2)",
                  fontSize: "var(--fs-12)",
                }}
              >
                <span className="mono">{q}</span>
                <div
                  style={{
                    height: 10,
                    background: "var(--surface-sunken)",
                    border: "var(--bw) solid var(--border)",
                    borderRadius: "var(--r-pill)",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: `${String(Math.min(100, (val / maxQ) * 100))}%`,
                      height: "100%",
                      background: "var(--accent)",
                    }}
                  />
                </div>
                <span className="mono">{val.toFixed(4)}</span>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {activeStep !== null ? (
        <div className="card" style={{ padding: "var(--sp-4)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "var(--sp-2)" }}>
            <h3 style={{ margin: 0, fontSize: "var(--fs-14)" }}>
              Fixed-seed sample grid ({allSteps.length} {allSteps.length === 1 ? "snapshot" : "snapshots"})
            </h3>
            <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
              <input
                type="range"
                aria-label="Generative sample step"
                min={0}
                max={Math.max(0, allSteps.length - 1)}
                step={1}
                value={activeStepIdx}
                onChange={(e) => { setStepIdx(Number(e.target.value)); }}
              />
              <span className="mono sub">step {activeStep}</span>
            </div>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: "var(--sp-2)" }}>
            {[0, 1, 2, 3].map((idx) => (
              <figure
                key={idx}
                style={{
                  margin: 0,
                  borderRadius: "var(--r-md)",
                  border: "var(--bw) solid var(--border)",
                  overflow: "hidden",
                  background: "var(--surface-sunken)",
                }}
              >
                <img
                  src={`/api/v1/jobs/${encodeURIComponent(jobId)}/samples/${String(activeStep)}/${String(idx)}.png`}
                  alt={`Step ${String(activeStep)} sample ${String(idx)}`}
                  style={{ width: "100%", display: "block" }}
                />
                {activePrompts[idx] ? (
                  <figcaption className="mono sub" style={{ padding: "4px 6px", fontSize: "var(--fs-11)" }}>
                    {activePrompts[idx]}
                  </figcaption>
                ) : null}
              </figure>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
}

function LmMoEPanels({ data }: { data: TrainingData }) {
  const [sampleIdx, setSampleIdx] = useState<number | null>(null);
  if (!data.lm && !data.router && data.samples.length === 0) return null;
  const activeIdx = sampleIdx === null ? data.samples.length - 1 : Math.min(sampleIdx, data.samples.length - 1);
  const currentSample = activeIdx >= 0 ? data.samples[activeIdx] : null;
  const uniformPct = data.router && data.router.loads.length > 0 ? 100 / data.router.loads.length : 25;
  const collapsed = data.router !== null && (data.router.deadExperts > 0 || data.router.entropy < 0.75);

  return (
    <div style={{ display: "grid", gap: "var(--sp-4)", marginTop: "var(--sp-4)" }}>
      {data.lm ? (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))",
            gap: "var(--sp-3)",
          }}
        >
          <div className="card" style={{ padding: "var(--sp-3)" }}>
            <div className="sub">Perplexity</div>
            <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
              {data.lm.perplexity !== null ? data.lm.perplexity.toFixed(2) : "—"}
            </div>
          </div>
          <div className="card" style={{ padding: "var(--sp-3)" }}>
            <div className="sub">Bits per byte (BPB)</div>
            <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
              {data.lm.bpb !== null ? data.lm.bpb.toFixed(3) : "—"}
            </div>
          </div>
          <div className="card" style={{ padding: "var(--sp-3)" }}>
            <div className="sub">Throughput</div>
            <div className="mono" style={{ fontSize: "var(--fs-20)", fontWeight: 600 }}>
              {data.lm.tokensPerS !== null ? `${Math.round(data.lm.tokensPerS).toLocaleString()} tok/s` : "—"}
            </div>
          </div>
        </div>
      ) : null}

      {data.router ? (
        <div className="card" style={{ padding: "var(--sp-4)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "var(--sp-2)" }}>
            <h3 style={{ margin: 0, fontSize: "var(--fs-14)" }}>
              MoE Router Health ({data.router.loads.length} experts)
            </h3>
            <span className="mono sub">
              entropy {data.router.entropy.toFixed(3)} · max {(data.router.maxLoad * 100).toFixed(1)}% ·{" "}
              {data.router.deadExperts} dead
            </span>
          </div>
          {collapsed ? (
            <div className="notice" role="status" style={{ marginBottom: "var(--sp-3)" }}>
              <Icon name="alert" />
              <span>
                <b>Expert imbalance detected:</b> {data.router.deadExperts} dead expert(s), max load{" "}
                {(data.router.maxLoad * 100).toFixed(1)}%. Consider raising <code>aux_loss_weight</code>.
              </span>
            </div>
          ) : null}
          <div style={{ display: "grid", gap: "var(--sp-1)" }}>
            {data.router.loads.map((load, idx) => {
              const pct = load * 100;
              const isDead = load < 0.01 / Math.max(1, data.router?.loads.length ?? 1);
              return (
                <div
                  key={idx}
                  style={{
                    display: "grid",
                    gridTemplateColumns: "72px 1fr 56px",
                    alignItems: "center",
                    gap: "var(--sp-2)",
                    fontSize: "var(--fs-12)",
                  }}
                >
                  <span className="mono">Expert {idx}</span>
                  <div
                    style={{
                      position: "relative",
                      height: 12,
                      background: "var(--surface-sunken)",
                      border: "var(--bw) solid var(--border)",
                      borderRadius: "var(--r-xs)",
                    }}
                  >
                    <div
                      style={{
                        height: "100%",
                        width: `${String(Math.max(1, Math.min(100, pct)))}%`,
                        background: isDead ? "var(--danger)" : pct > uniformPct * 2 ? "var(--warning)" : "var(--cat-1)",
                        borderRadius: "var(--r-xs)",
                      }}
                    />
                    <div
                      title={`Uniform target ${uniformPct.toFixed(1)}%`}
                      style={{
                        position: "absolute",
                        top: 0,
                        bottom: 0,
                        left: `${String(uniformPct)}%`,
                        borderLeft: "1.5px dashed var(--text-secondary)",
                      }}
                    />
                  </div>
                  <span className="mono" style={{ textAlign: "right" }}>
                    {pct.toFixed(1)}%
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      ) : null}

      {currentSample ? (
        <div className="card" style={{ padding: "var(--sp-4)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "var(--sp-2)", gap: "var(--sp-2)", flexWrap: "wrap" }}>
            <h3 style={{ margin: 0, fontSize: "var(--fs-14)" }}>Sample completions during training</h3>
            <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
              <label htmlFor="lm-sample-slider" className="sub">
                Step:
              </label>
              <input
                id="lm-sample-slider"
                type="range"
                min={0}
                max={Math.max(0, data.samples.length - 1)}
                step={1}
                value={activeIdx}
                onChange={(e) => {
                  setSampleIdx(Number(e.target.value));
                }}
              />
              <span className="mono sub">step {currentSample.step}</span>
            </div>
          </div>
          <pre
            className="mono"
            style={{
              margin: 0,
              padding: "var(--sp-3)",
              background: "var(--surface-sunken)",
              border: "var(--bw) solid var(--border)",
              borderRadius: "var(--r-md)",
              whiteSpace: "pre-wrap",
              fontSize: "var(--fs-12)",
            }}
          >
            {currentSample.text}
          </pre>
        </div>
      ) : null}
    </div>
  );
}

// ---------------------------------------------------------------- banners and benchmark

/** Frames B and C: replace the activity line while the job is paused or stalled. */
export function StateBanner({ job, data, now, gpuTemp, limits }: {
  job: Job;
  data: TrainingData;
  now: number;
  gpuTemp: number | null;
  limits: { pause: number | null; resume: number | null };
}) {
  const pause = data.pauses[data.pauses.length - 1] ?? null;
  const training = isTraining(job);
  if (job.state === "paused" && job.pause_reason === "thermal") {
    return (
      <div className="state-banner paused" role="status">
        <Icon name="pause" />
        <div>
          <h2>
            Paused for heat{pause?.temperature !== null && pause ? `: the GPU reached ${String(Math.round(pause.temperature))} °C` : ""}
            {limits.pause !== null ? ` (limit ${String(limits.pause)} °C)` : ""}
          </h2>
          <p>
            It resumes by itself below <b>{limits.resume !== null ? `${String(limits.resume)} °C` : "the limit"}</b>
            {gpuTemp !== null ? <>; it is <b>{Math.round(gpuTemp)} °C</b> now</> : null}. Nothing is lost: the run continues
            from {training ? "the checkpoint" : "its finished work"}.
          </p>
        </div>
      </div>
    );
  }
  if (job.state === "paused") {
    return (
      <div className="state-banner paused" role="status">
        <Icon name="pause" />
        <div>
          <h2>Paused by you{pause ? ` at ${clock(pause.at).slice(0, 5)}` : ""}</h2>
          <p>
            It waits for <b>Resume</b>.{" "}
            {training ? "The checkpoint is kept until the run is resumed or cancelled." : "Its finished work is kept; resuming continues from there."}
          </p>
        </div>
      </div>
    );
  }
  if (job.state === "stalled") {
    const stage = runningStage(job);
    const since = stage?.last_progress_at ? (now - new Date(stage.last_progress_at).getTime()) / 1000 : null;
    const beat = job.heartbeat_at ? (now - new Date(job.heartbeat_at).getTime()) / 1000 : null;
    return (
      <div className="state-banner stalled" role="status">
        <Icon name="hourglass" />
        <div>
          <h2>No progress{since !== null ? ` for ${duration(since)}` : ""}</h2>
          <p>
            The worker is alive{beat !== null ? ` (heartbeat ${String(Math.max(0, Math.round(beat)))} s ago)` : ""}.
            {stage?.activity ? <> Last activity: <b>{stage.activity}</b>.</> : null} It returns to Running by itself when progress resumes.
          </p>
        </div>
      </div>
    );
  }
  return null;
}

/** Frame E: while `device: auto` times the model on each device (RUN-1.9). */
export function BenchPanel({ bench }: { bench: Bench }) {
  const row = (label: string, ms: number | null, measuring: boolean) => (
    <>
      <b>{label}</b>
      <span className="progress" aria-hidden="true">
        <i style={{ "--p": ms !== null ? "100%" : measuring ? "50%" : "0%" } as CSSProperties} />
      </span>
      <span>{ms !== null ? <><b>{ms.toFixed(0)} ms</b>/step</> : measuring ? "measuring…" : "waiting"}</span>
    </>
  );
  return (
    <div className="bench" role="status" aria-label="Device benchmark">
      {row("GPU", bench.gpu, bench.gpu === null)}
      {row("CPU", bench.cpu, bench.gpu !== null && bench.cpu === null)}
    </div>
  );
}
