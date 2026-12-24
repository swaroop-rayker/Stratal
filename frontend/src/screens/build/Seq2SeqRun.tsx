// SCR-09 for a translation fine-tune (M15; M15-sheets_v1 frame D, G2 2026-12-11; TRANS-1.2,
// REG-1.3, UI-2.3, NFR-1). The model is fixed by the split's language pair (MarianMT for that
// direction, LoRA on every attention), so the page is Seq2SeqConfig's form, the split, and the
// estimate from POST /jobs/validate: steps, VRAM and the time at S-17's measured step. There is
// no *Where to train*: seq2seq runs are local only in M15. ?from=job_… prefills a run's settings.
// ?kind=scratch (EVAL-1.4, frame D's second half): the same page for a small Transformer from
// random weights, its size chosen in the Model card with the parameter count live.
import type { RJSFSchema } from "@rjsf/utils";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";

import { useDebounced } from "../../api/builder";
import { ApiError, api, call, type Job, type Schemas } from "../../api/client";
import { useStageSchema, useSystem, useVersion } from "../../api/queries";
import { SchemaForm } from "../../components/SchemaForm";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { bytes, count, duration } from "../../lib/format";
import { useActiveJobs } from "../../shell/JobIndicator";
import { useCrumbs } from "../../shell/hooks";
import { inputVersion, runningStage } from "../job/jobs";
import { text } from "../job/LoraView";
import { plain } from "./LoraRun";
import { TrainDrawer } from "./TrainDrawer";

type Values = Record<string, unknown>;
type Estimate = Schemas["Seq2SeqEstimateView"];

/** Seq2SeqConfig's fields in the form's order (frame D); the rest go in Advanced. */
export const SEQ_MAIN = ["rank", "alpha", "epochs", "learning_rate", "batch_size", "max_tokens", "seed"];
export const SEQ_ADVANCED = ["dropout", "warmup_steps", "validate_every_steps", "checkpoint_every_steps", "checkpoint_every_s"];
/** From scratch: the Model card's fields, then the Training card's (frame D). */
export const SCRATCH_MODEL = ["layers", "width", "heads", "epochs"];
export const SCRATCH_MAIN = ["learning_rate", "batch_size", "max_tokens", "seed"];
export const SCRATCH_ADVANCED = ["dropout", "label_smoothing", "warmup_steps", "validate_every_steps", "checkpoint_every_steps", "checkpoint_every_s"];
const CONTEXT_BYTES = 0.52 * 2 ** 30;
const GB = 2 ** 30;

/** A translation fine-tune: a train job with one ``seq2seq`` stage (ADR-0028 rule 15). */
export function isSeq2SeqJob(job: Pick<Job, "kind" | "stages">): boolean {
  return job.kind === "train" && job.stages.some((s) => s.name === "seq2seq");
}

function pick(schema: RJSFSchema, names: string[]): RJSFSchema {
  const properties = Object.fromEntries(names.flatMap((n) => {
    const prop = schema.properties?.[n];
    return prop && typeof prop === "object" ? [[n, plain(prop)]] : [];
  }));
  return { type: "object", properties };
}

/** The schema as one method's form: from scratch its own defaults, for the LoRA its own most
 * epochs, and no "(from scratch)" where nothing else is shown. */
function forMethod(schema: RJSFSchema, scratch: boolean): RJSFSchema {
  const extra = schema as { lora_max_epochs?: number; scratch_defaults?: Values };
  const properties: NonNullable<RJSFSchema["properties"]> = {};
  for (const [name, prop] of Object.entries(schema.properties ?? {})) {
    if (typeof prop !== "object") continue;
    const next: RJSFSchema = { ...prop };
    const own = extra.scratch_defaults?.[name];
    if (scratch && own !== undefined) next.default = own as string | number;
    if (scratch && name === "dropout") next.description = "The model’s dropout.";
    else if (next.description) next.description = next.description.replace(" (from scratch)", "");
    if (!scratch && name === "epochs" && extra.lora_max_epochs !== undefined) next.maximum = extra.lora_max_epochs;
    properties[name] = next;
  }
  return { ...schema, properties };
}

function defaults(schema: RJSFSchema, names: string[]): Values {
  const out: Values = {};
  for (const name of names) {
    const prop = schema.properties?.[name];
    const value: unknown = typeof prop === "object" ? prop.default : undefined;
    if (value !== undefined && value !== null) out[name] = value;
  }
  return out;
}

function summary(v: Values): string {
  const n = (k: string) => (typeof v[k] === "number" ? (v[k]).toLocaleString("en-US") : "—");
  const minutes = typeof v.checkpoint_every_s === "number" ? Math.round(v.checkpoint_every_s / 60) : 5;
  const smoothing = v.label_smoothing === undefined ? "" : ` · label smoothing ${n("label_smoothing")}`;
  return `dropout ${n("dropout")}${smoothing} · warm-up ${n("warmup_steps")} · validate every ${n("validate_every_steps")} steps · checkpoint every ${n("checkpoint_every_steps")} steps or ${String(minutes)} min`;
}

function errorsOf(error: unknown): Record<string, string> {
  const fields: Record<string, string> = {};
  if (error instanceof ApiError) {
    for (const e of error.problem.errors) {
      const at = e.loc[1];
      if (e.loc[0] === "seq2seq" && typeof at === "string") fields[at] = e.msg;
    }
  }
  return fields;
}

const params = (n: number): string => (n >= 100_000 ? `${(n / 1e6).toFixed(2)} M` : count(n));

const millions = (n: number): string => `${(n / 1e6).toFixed(1)} M`;

export function Seq2SeqRunScreen() {
  const navigate = useNavigate();
  const [search] = useSearchParams();
  const fromJob = search.get("from");
  const job = useQuery({
    queryKey: ["jobs", fromJob],
    queryFn: () => call(() => api.GET("/api/v1/jobs/{job_id}", { params: { path: { job_id: fromJob ?? "" } } })),
    enabled: fromJob !== null,
  });
  const version = search.get("version") ?? (job.data ? inputVersion(job.data) : null);
  const schema = useStageSchema("seq2seq", true);
  const versionInfo = useVersion(version ?? "", version !== null);
  const system = useSystem();
  const active = useActiveJobs();
  const [edits, setEdits] = useState<Values | null>(null);
  const [advanced, setAdvanced] = useState(false);
  const [changing, setChanging] = useState(false);
  const [serverErrors, setServerErrors] = useState<Record<string, string>>({});
  const [failure, setFailure] = useState<unknown>(null);
  const [starting, setStarting] = useState(false);

  const jobConfig = job.data?.stages.find((s) => s.name === "seq2seq")?.config;
  const scratch = search.get("kind") === "scratch" || (fromJob !== null && jobConfig?.method === "scratch");
  const main = scratch ? SCRATCH_MAIN : SEQ_MAIN;
  const more = scratch ? SCRATCH_ADVANCED : SEQ_ADVANCED;
  const title = scratch ? "New seq2seq from scratch" : "New translation fine-tune";
  useCrumbs([{ label: "Models", to: "/models" }, { label: title }]);

  const initial = useMemo(() => {
    if (!schema.data || (fromJob && !job.data)) return null;
    const names = scratch ? [...SCRATCH_MODEL, ...SCRATCH_MAIN, ...SCRATCH_ADVANCED] : [...SEQ_MAIN, ...SEQ_ADVANCED];
    const kept = Object.fromEntries(Object.entries(jobConfig ?? {}).filter(([k]) => names.includes(k)));
    const out: Values = { ...defaults(forMethod(schema.data, scratch), names), ...kept, method: scratch ? "scratch" : "lora" };
    // An out-of-memory run's restart: the setting its error suggested (as SCR-04's for a LoRA).
    for (const field of ["batch_size", "max_tokens"]) {
      const over = search.get(field);
      if (over !== null && Number.isFinite(Number(over))) out[field] = Number(over);
    }
    return out;
  }, [schema.data, fromJob, job.data, jobConfig, scratch, search]);
  const form = schema.data ? forMethod(schema.data, scratch) : null;
  const values = edits ?? initial;
  const body = useDebounced(values ? JSON.stringify(values) : null, 250);
  const estimate = useQuery({
    queryKey: ["seq2seq-estimate", version, body],
    queryFn: () =>
      call(() =>
        api.POST("/api/v1/jobs/validate", {
          body: { kind: "train", dataset_version: version ?? "", seq2seq: JSON.parse(body ?? "{}") as never },
        }),
      ),
    enabled: version !== null && body !== null,
    placeholderData: keepPreviousData,
    retry: false,
  });
  const found: Estimate | null = estimate.data?.seq2seq ?? null;
  const estimateErrors = errorsOf(estimate.error);
  const errors = { ...estimateErrors, ...serverErrors };
  // A refusal not about a field (the version, the base): the page says it instead of a form.
  const refusal = estimate.error instanceof ApiError && Object.keys(estimateErrors).length === 0 ? estimate.error.problem : null;
  const notPairs = versionInfo.data && (versionInfo.data.dtype !== "parallel_text" || versionInfo.data.stage !== "split");
  const gpuHolder = (active.data?.items ?? []).find((j) => j.state === "running" && runningStage(j)?.queue === "gpu");
  const holderStage = gpuHolder ? runningStage(gpuHolder) : null;

  async function start() {
    if (!version || !values) return;
    setStarting(true);
    setServerErrors({});
    setFailure(null);
    try {
      const created = await call(() => api.POST("/api/v1/jobs", { body: { kind: "train", dataset_version: version, seq2seq: values as never } }));
      void navigate(`/jobs/${created.id}`);
    } catch (error) {
      setStarting(false);
      const fields = errorsOf(error);
      setServerErrors(fields);
      if (Object.keys(fields).length === 0) setFailure(error);
      if (Object.keys(fields).some((f) => more.includes(f))) setAdvanced(true);
      window.setTimeout(() => document.querySelector<HTMLElement>(".scr09 .field.error input, .scr09 [aria-invalid=true]")?.focus(), 0);
    }
  }

  const canStart = !starting && values !== null && !notPairs && version !== null && found !== null && refusal === null;
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && canStart) {
        event.preventDefault();
        void start();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => { window.removeEventListener("keydown", onKey); };
  });

  const drawer = <TrainDrawer open={changing} onOpenChange={setChanging} version={version} />;

  if (schema.isError || (fromJob && job.isError)) {
    return (
      <div className="scr09">
        <ErrorState error={schema.error ?? job.error} title="The run setup could not be loaded" onRetry={() => { void schema.refetch(); void job.refetch(); }} />
      </div>
    );
  }
  if (!version || notPairs) {
    return (
      <div className="scr09">
        <div className="phead"><h1>{title}</h1></div>
        <div className="state">
          <Icon name="translate" />
          <b>{version ? "This version is not a split of parallel text." : "Choose a parallel-text split first."}</b>
          <p>{scratch ? "A translation model" : "A translation fine-tune"} trains on a split of sentence pairs (DATA-5.4).</p>
          <Button variant="primary" size="sm" onClick={() => { setChanging(true); }}>Choose…</Button>
        </div>
        {drawer}
      </div>
    );
  }

  const rank = typeof values?.rank === "number" ? values.rank : 16;
  const card = (system.data?.vram_total_mb ?? 6144) * 2 ** 20;
  const capFraction = system.data?.vram_cap_fraction ?? 0.85;
  const cap = card * capFraction;
  const total = found ? found.vram_estimate_mb * 2 ** 20 : 0;
  const lora = found ? found.trainable_parameters * 16 : 0; // weights, gradients and AdamW's two moments, fp32
  const model = found && !scratch ? Math.max(0, Math.min(0.3 * GB, total - lora - CONTEXT_BYTES)) : 0;
  const activations = Math.max(0, total - model - lora - CONTEXT_BYTES);
  const pct = (n: number) => `${String(Math.min(100, (100 * n) / card))}%`;
  const languages = versionInfo.data?.languages;

  return (
    <div className="scr09">
      <div className="phead">
        <h1>{title}</h1>
        <span className="sub">{scratch
          ? "A small translation Transformer from random weights, to compare with MarianMT on the same split; it is not offered in chat (EVAL-1.4)"
          : "A LoRA adapter for MarianMT, learnt from a parallel-text split; it registers an adapter version when it completes (TRANS-1.2, REG-1.3)"}</span>
      </div>
      {fromJob && job.data ? (
        <div className="callout info"><Icon name="info" /><span>Prefilled from <span className="mono">{fromJob}</span>: the same settings{["batch_size", "max_tokens"].some((f) => search.get(f)) ? ", with the one its out-of-memory error suggested" : ""}.</span></div>
      ) : null}
      {refusal ? (
        <div className="callout err" role="alert"><Icon name="alert" /><span><b>{refusal.detail}</b> {refusal.suggested_action}</span></div>
      ) : null}
      <div className="runcols">
        <div className="cards">
          <section className="card">
            <header>
              <h2>Model</h2><span className="req">{scratch ? "EVAL-1.4" : "TRANS-1.2"} · ADR-0028</span>
              {scratch
                ? <span className="kindtag" aria-label="Model kind: Seq2seq from scratch"><Icon name="cube" />Seq2seq from scratch</span>
                : <span className="kindtag" aria-label="Model kind: Translation LoRA"><Icon name="translate" />Translation LoRA</span>}
              <Button size="sm" variant="ghost" onClick={() => { setChanging(true); }}>Change…</Button>
            </header>
            {scratch ? (
              <div className="b">
                {form && values ? (
                  <div className="fgrid">
                    <SchemaForm schema={pick(form, SCRATCH_MODEL)} values={values} serverErrors={errors} onChange={(next) => { setEdits({ ...values, ...next }); }} />
                  </div>
                ) : <Skeleton width={480} height={80} />}
                <div className="facts" aria-live="polite">
                  <span><b>{found ? millions(found.trainable_parameters) : "—"} parameters</b>{found?.embedding_parameters ? `, ${millions(found.embedding_parameters)} of them the embedding` : ""}</span>
                  <span>Tokenizer: <span className="mono">{found?.base ?? "…"}</span>’s{found?.vocab ? `, ${count(found.vocab)} tokens` : ""}</span>
                  <span>tied embeddings · pre-norm · from random weights</span>
                </div>
              </div>
            ) : <div className="b">
              <div className="facts">
                <span><b>MarianMT {found?.base ?? "…"}</b> {found ? <Badge>{found.base_revision.slice(0, 7)}</Badge> : null}</span>
                <span>LoRA on every attention (self and cross)</span>
                <span>fp32 · AdamW</span>
                <span><b>{found ? params(found.trainable_parameters) : "—"}</b> trainable at rank {rank}</span>
              </div>
            </div>}
          </section>
          <section className="card">
            <header><h2>Data</h2><span className="req">{scratch ? "EVAL-1.4" : "TRANS-1.2"} · DATA-5.4</span></header>
            <div className="b">
              <div className="facts">
                <span className="mono" style={{ color: "var(--text-primary)" }}>{versionInfo.data?.dataset ?? "…"} · {version}</span>
                {languages ? <span className="m15-lang">{languages.source} → {languages.target}</span> : null}
                <span>train <b>{found ? count(found.train_rows) : "—"}</b></span>
                <span>validation <b>{found ? count(found.validation_rows) : "—"}</b>{found && found.validation_rows === 500 ? " (at most 500)" : ""}</span>
                <span>test <b>{found ? count(found.test_rows) : "—"}</b> (for the report)</span>
              </div>
            </div>
          </section>
          <section className="card">
            <header>
              <h2>Training</h2><span className="req">{scratch ? "EVAL-1.4" : "TRANS-1.2"} · UI-2.3</span><span className="spacer" />
              <span className="note">form from <span className="mono">GET /config/schemas/seq2seq</span></span>
            </header>
            <div className="b">
              {form && values ? (
                <>
                  <div className="fgrid">
                    <SchemaForm schema={pick(form, main)} values={values} serverErrors={errors} placeholders={{ seed: "drawn" }} onChange={(next) => { setEdits({ ...values, ...next }); }} />
                  </div>
                  <div className="lora-fold">
                    <Button size="sm" variant="ghost" aria-expanded={advanced} onClick={() => { setAdvanced((a) => !a); }}>
                      <Icon name={advanced ? "down" : "chevron"} />Advanced
                    </Button>
                    {advanced ? null : <span className="sum">{summary(values)}</span>}
                  </div>
                  {advanced ? (
                    <div className="fgrid">
                      <SchemaForm schema={pick(form, more)} values={values} serverErrors={errors} onChange={(next) => { setEdits({ ...values, ...next }); }} />
                    </div>
                  ) : null}
                </>
              ) : <Skeleton width={480} height={120} />}
            </div>
          </section>
        </div>
        <aside className="card check" aria-label="Estimate">
          <header><h2>Estimate</h2><span className="req">NFR-1 · {scratch ? "EVAL-1.4" : "TRANS-1.2"}</span></header>
          <div className="b">
            {estimate.isError && refusal === null && Object.keys(estimateErrors).length === 0 ? (
              <ErrorState error={estimate.error} title="The estimate could not be made" onRetry={() => void estimate.refetch()} />
            ) : found ? (
              <>
                <div className="vram" aria-busy={estimate.isFetching}>
                  <div className="vbar" aria-hidden="true">
                    <i className="fix" style={{ width: pct(model + lora) }} />
                    <i className="act" style={{ width: pct(activations) }} />
                    <i className="ctx" style={{ width: pct(CONTEXT_BYTES) }} />
                    <span className="cap" style={{ left: pct(cap) }} />
                  </div>
                  <div className="vscale"><span>0</span><span style={{ marginLeft: "auto", marginRight: "9%" }}>cap {bytes(cap)}</span><span>{bytes(card)}</span></div>
                </div>
                <div className="kv2">
                  {scratch ? (
                    <><span>Model and AdamW</span><span>{bytes(lora)}</span></>
                  ) : (
                    <>
                      <span>MarianMT, fp32</span><span>{bytes(model)}</span>
                      <span>LoRA and AdamW, {params(found.trainable_parameters)} trainable</span><span>{bytes(lora)}</span>
                    </>
                  )}
                  <span>Activations and logits × {text(values?.batch_size, "16")} × {text(values?.max_tokens, "128")}</span><span>{bytes(activations)}</span>
                  <span>CUDA context</span><span>{bytes(CONTEXT_BYTES)}</span>
                  <span className="tot">Total</span><span className="tot">{bytes(total)}</span>
                </div>
                {total <= cap ? (
                  <div className="callout ok" role="status"><Icon name="check" /><span>Fits under the cap.{scratch ? "" : " S-17 measured 2.5 GB allocated at batch 16."}</span></div>
                ) : (
                  <div className="callout warn" role="status"><Icon name="alert" /><span><b>Over the {bytes(cap)} cap by the estimate.</b> If it runs out of memory, it stops cleanly and suggests batch 8.</span></div>
                )}
                {gpuHolder ? (
                  <div className="callout info" role="status"><Icon name="info" /><span>The GPU is in use by <Link className="mono" to={`/jobs/${gpuHolder.id}`}>{gpuHolder.id}</Link> ({gpuHolder.kind}{holderStage?.step && holderStage.total ? `, step ${count(holderStage.step)} of ${count(holderStage.total)}` : ""}). This run <b>queues</b> and starts when it ends.</span></div>
                ) : null}
                <div className="plan">
                  Will run <b>{count(found.steps)} steps</b> ({text(values?.epochs, "1")} {values?.epochs === 1 ? "epoch" : "epochs"}) on the <b>GPU queue</b> at about <b>{found.step_seconds.toFixed(3)} s a step</b>: about <b>{duration(found.seconds)}</b>.{" "}
                  A translation report ({scratch ? "MarianMT, the split’s newest fine-tune if there is one, and this model" : "base against this adapter"} on the {count(Math.min(found.test_rows, 3000))} test pairs) is queued when it ends: about <b>{duration(found.report_seconds)}</b>.
                </div>
              </>
            ) : refusal ? (
              <span className="note">No estimate: the run cannot start on this version.</span>
            ) : (
              <span className="skeleton" style={{ width: 300, height: 120, display: "inline-block" }} />
            )}
            {failure ? <ErrorState error={failure} title="The run could not be started" /> : null}
            <Button variant="primary" disabled={!canStart} onClick={() => { void start(); }}>Start run<Icon name="play" /></Button>
            <span className="note">Opens the run’s live view (SCR-04). <kbd>Ctrl</kbd>+<kbd>Enter</kbd> starts it.</span>
          </div>
        </aside>
      </div>
      {drawer}
    </div>
  );
}
