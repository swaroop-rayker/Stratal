// SCR-09 for an image LoRA (M14; mockup M14-sheets_v1 frames B–D, G2 2026-12-04; IMG-1.2,
// UI-2.3, NFR-1). The model is fixed (SD 1.5 with a LoRA on its UNet's attention), so the page
// is the LoraConfig form, the split, where it trains, and the estimate from POST /jobs/validate:
// steps, the encode cache, the VRAM it reserves and the time at this laptop's measured step.
// ?from=job_… prefills a LoRA run's settings. *Kaggle/Colab bundle* (sheet frame C, IMG-1.4)
// exports the same settings as a bundle instead (POST /bundles); ?where=bundle opens it so.
import type { RJSFSchema } from "@rjsf/utils";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";

import { useDebounced } from "../../api/builder";
import { ApiError, api, call, type Job, type Schemas } from "../../api/client";
import { useRemoteRuns, waiting } from "../../api/bundles";
import { usePretrained } from "../../api/purge";
import { useStageSchema, useVersion } from "../../api/queries";
import { SchemaForm } from "../../components/SchemaForm";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { bytes, count, duration } from "../../lib/format";
import { useActiveJobs } from "../../shell/JobIndicator";
import { useCrumbs } from "../../shell/hooks";
import { inputVersion, runningStage } from "../job/jobs";
import { text } from "../job/LoraView";
import { CopyCommand, LORA_BASE, TrainDrawer } from "./TrainDrawer";

type Values = Record<string, unknown>;

/** A bundle's size and times, measured on the coco1k bundle and run (ADR-0027 As built). */
export const BUNDLE_BYTES_PER_IMAGE = 85_000;
export const BUNDLE_FIXED_BYTES = 1_300_000;
export const EXPORT_SECONDS_PER_IMAGE = 0.014;
/** A T4's step at batch 1: about the laptop's (S-15's guess for Kaggle and Colab). */
export const T4_STEP_SECONDS = 0.6;
type Estimate = Schemas["LoraEstimateView"];

/** LoraConfig's fields, in the form's order; the rest go in Advanced. ``base`` and ``size``
 * are fixed and shown as facts (SCREENS.md v8 §3e). */
export const MAIN_FIELDS = ["rank", "alpha", "epochs", "learning_rate", "schedule", "batch_size", "accumulate", "seed"];
export const ADVANCED_FIELDS = ["warmup_steps", "weight_decay", "checkpoint_every_s", "checkpoint_every_steps", "validate_every_steps", "sample_every_steps"];

/** A LoRA run: a train job with an ``encode`` and a ``lora`` stage (ADR-0026 rule 10). */
export function isLoraJob(job: Pick<Job, "kind" | "stages">): boolean {
  return job.kind === "train" && job.stages.some((s) => s.name === "lora");
}

/** A nullable field (`int | None`, an anyOf with null) as its plain type: empty means null,
 * which the server fills (the seed is drawn and stored, ADR-0026 rule 12). */
export function plain(prop: RJSFSchema): RJSFSchema {
  const options = (prop.anyOf ?? []) as RJSFSchema[];
  const kept = options.filter((o) => o.type !== "null");
  if (kept.length !== 1 || kept.length === options.length) return prop;
  const rest: RJSFSchema = { ...prop };
  delete rest.anyOf;
  delete rest.default;
  return { ...rest, ...kept[0] };
}

function pick(schema: RJSFSchema, names: string[]): RJSFSchema {
  const properties = Object.fromEntries(names.flatMap((n) => {
    const prop = schema.properties?.[n];
    return prop && typeof prop === "object" ? [[n, plain(prop)]] : [];
  }));
  return { type: "object", properties };
}

/** The defaults of the schema's editable fields. */
export function loraDefaults(schema: RJSFSchema): Values {
  const out: Values = {};
  for (const name of [...MAIN_FIELDS, ...ADVANCED_FIELDS]) {
    const prop = schema.properties?.[name];
    const value = typeof prop === "object" ? prop.default : undefined;
    if (value !== undefined && value !== null) out[name] = value;
  }
  return out;
}

/** The Advanced fold's one line while it is closed. */
export function advancedSummary(v: Values): string {
  const n = (k: string) => (typeof v[k] === "number" ? (v[k]).toLocaleString("en-US") : "—");
  return `warm-up ${n("warmup_steps")} · weight decay ${n("weight_decay")} · checkpoint every ${n("checkpoint_every_s")} s or ${n("checkpoint_every_steps")} steps · validate every ${n("validate_every_steps")} · samples every ${n("sample_every_steps")}`;
}

function errorsOf(error: unknown): Record<string, string> {
  const fields: Record<string, string> = {};
  if (error instanceof ApiError) {
    for (const e of error.problem.errors) {
      const at = e.loc[1];
      if (e.loc[0] === "lora" && typeof at === "string") fields[at] = e.msg;
    }
  }
  return fields;
}

function params(n: number): string {
  return n >= 100_000 ? `${(n / 1e6).toFixed(2)} M` : count(n);
}

export function LoraRunScreen() {
  const navigate = useNavigate();
  const [search] = useSearchParams();
  const fromJob = search.get("from");
  const job = useQuery({
    queryKey: ["jobs", fromJob],
    queryFn: () => call(() => api.GET("/api/v1/jobs/{job_id}", { params: { path: { job_id: fromJob ?? "" } } })),
    enabled: fromJob !== null,
  });
  const version = search.get("version") ?? (job.data ? inputVersion(job.data) : null);
  const schema = useStageSchema("lora", true);
  const versionInfo = useVersion(version ?? "", version !== null);
  const pretrained = usePretrained();
  const active = useActiveJobs();
  const sd = pretrained.data?.items.find((m) => m.name === LORA_BASE) ?? null;
  const [edits, setEdits] = useState<Values | null>(null);
  const [advanced, setAdvanced] = useState(false);
  const [changing, setChanging] = useState(false);
  const [serverErrors, setServerErrors] = useState<Record<string, string>>({});
  const [failure, setFailure] = useState<unknown>(null);
  const [starting, setStarting] = useState(false);

  useCrumbs([{ label: "Models", to: "/models" }, { label: "New LoRA run" }]);

  const initial = useMemo(() => {
    if (!schema.data || (fromJob && !job.data)) return null;
    const config = (job.data?.stages.find((s) => s.name === "lora")?.config ?? {});
    const kept = Object.fromEntries(Object.entries(config).filter(([k]) => MAIN_FIELDS.includes(k) || ADVANCED_FIELDS.includes(k)));
    const out: Values = { ...loraDefaults(schema.data), ...kept };
    // An out-of-memory run's restart: the one setting its error suggested (SCR-04 frame D).
    for (const field of ["batch_size", "rank"]) {
      const over = search.get(field);
      if (over !== null && Number.isFinite(Number(over))) out[field] = Number(over);
    }
    return out;
  }, [schema.data, fromJob, job.data, search]);
  const override = ["batch_size", "rank"].find((f) => search.get(f) !== null) ?? null;
  const was = override ? (job.data?.stages.find((s) => s.name === "lora")?.config)?.[override] : undefined;
  const values = edits ?? initial;
  const body = useDebounced(values ? JSON.stringify(values) : null, 250);
  const estimate = useQuery({
    queryKey: ["lora-estimate", version, body],
    queryFn: () =>
      call(() =>
        api.POST("/api/v1/jobs/validate", {
          body: { kind: "train", dataset_version: version ?? "", lora: JSON.parse(body ?? "{}") as never },
        }),
      ),
    enabled: version !== null && body !== null && sd?.pulled === true,
    placeholderData: keepPreviousData,
    retry: false,
  });
  const found: Estimate | null = estimate.data?.lora ?? null;
  const estimateErrors = errorsOf(estimate.error);
  const errors = { ...estimateErrors, ...serverErrors };
  const notCaptioned = versionInfo.data && (versionInfo.data.dtype !== "image_caption" || versionInfo.data.stage !== "split");
  const sdMissing = pretrained.isSuccess && sd?.pulled !== true;
  const gpuHolder = (active.data?.items ?? []).find((j) => j.state === "running" && runningStage(j)?.queue === "gpu");
  const holderStage = gpuHolder ? runningStage(gpuHolder) : null;
  const [whereChoice, setWhere] = useState<"here" | "bundle" | null>(null);
  const where = whereChoice ?? (search.get("where") === "bundle" ? "bundle" : "here");
  const remote = useRemoteRuns(null, where === "bundle");
  const open = waiting(remote.data?.items ?? []);
  const dropping = open.find((r) => r.importing?.source === "drop_folder") ?? null;
  // Sizes and times measured on the coco1k bundle (rr_e8173bfc2db4): 85 KB and 14 ms an image.
  const rows = found ? found.train_rows + found.validation_rows : null;
  const bundleBytes = rows !== null ? rows * BUNDLE_BYTES_PER_IMAGE + BUNDLE_FIXED_BYTES : null;

  async function start() {
    if (!version || !values) return;
    setStarting(true);
    setServerErrors({});
    setFailure(null);
    try {
      const created = where === "bundle"
        ? await call(() => api.POST("/api/v1/bundles", { body: { dataset_version: version, lora: values as never } }))
        : await call(() => api.POST("/api/v1/jobs", { body: { kind: "train", dataset_version: version, lora: values as never } }));
      void navigate(`/jobs/${created.id}`);
    } catch (error) {
      setStarting(false);
      const fields = errorsOf(error);
      setServerErrors(fields);
      if (Object.keys(fields).length === 0) setFailure(error);
      if (fields.rank === undefined && Object.keys(fields).some((f) => ADVANCED_FIELDS.includes(f))) setAdvanced(true);
      window.setTimeout(() => document.querySelector<HTMLElement>(".scr09 .field.error input, .scr09 [aria-invalid=true]")?.focus(), 0);
    }
  }

  const canStart = !starting && values !== null && (where === "bundle" || !sdMissing) && !notCaptioned && version !== null;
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

  const drawer = (
    <TrainDrawer
      open={changing}
      onOpenChange={setChanging}
      version={version}
      change={{
        current: "lora",
        leftBehind: null,
        onPick: (kind) => {
          if (kind === "network") void navigate(`/models/build?version=${version ?? ""}`);
          else if (kind === "classical") void navigate(`/runs/new?version=${version ?? ""}&kind=classical`);
        },
      }}
    />
  );

  if (schema.isError || (fromJob && job.isError)) {
    return (
      <div className="scr09">
        <ErrorState error={schema.error ?? job.error} title="The run setup could not be loaded" onRetry={() => { void schema.refetch(); void job.refetch(); }} />
      </div>
    );
  }
  if (!version) {
    return (
      <div className="scr09">
        <div className="phead"><h1>New LoRA run</h1></div>
        <div className="state"><Icon name="image" /><b>Choose a captioned split first.</b><p>An image LoRA trains on a split of image–caption pairs.</p><Button variant="primary" size="sm" onClick={() => { setChanging(true); }}>Choose…</Button></div>
        {drawer}
      </div>
    );
  }
  if (notCaptioned) {
    const info = versionInfo.data;
    return (
      <div className="scr09">
        <div className="phead"><h1>New LoRA run</h1></div>
        <div className="state">
          <Icon name="image" />
          <b>{info.dtype === "image_caption" ? `This is a ${info.stage} version, not a split.` : "This version has no captions."}</b>
          <p>{info.dtype === "image_caption" ? `Train on a split of ${info.dataset}.` : `Run the label stage on ${info.dataset}, then split again.`}</p>
          <span style={{ display: "flex", gap: "var(--sp-2)" }}>
            <Button variant="primary" size="sm" onClick={() => { setChanging(true); }}>Choose…</Button>
            <Link className="btn sm" to={`/datasets/${info.dataset}`}>Open {info.dataset}</Link>
          </span>
        </div>
        {drawer}
      </div>
    );
  }

  const rank = typeof values?.rank === "number" ? values.rank : 8;
  const trainable = found?.trainable_parameters ?? null;
  const fixedSchema = schema.data;
  const pct = (n: number) => (found ? `${String(Math.min(100, (100 * n) / found.vram.card_bytes))}%` : "0%");

  return (
    <div className="scr09">
      <div className="phead">
        <h1>New LoRA run</h1>
        <span className="sub">An adapter for Stable Diffusion 1.5, learnt from a split’s captions; it registers an adapter version when it completes (IMG-1.2, REG-1.3)</span>
      </div>
      {fromJob && job.data ? (
        <div className="callout info"><Icon name="info" /><span>Prefilled from <span className="mono">{fromJob}</span>{override ? <>, which ran out of GPU memory: <b>{override}</b> is set to <b>{search.get(override)}</b> (it was {text(was, "?")}), everything else as in that run.</> : <>: the same settings.</>}</span></div>
      ) : null}
      <div className="runcols">
        <div className="cards">
          <section className="card">
            <header>
              <h2>Model</h2><span className="req">IMG-1.2 · ADR-0026</span>
              <span className="kindtag" aria-label="Model kind: Image LoRA"><Icon name="wand" />Image LoRA</span>
              <Button size="sm" variant="ghost" onClick={() => { setChanging(true); }}>Change…</Button>
            </header>
            <div className="b">
              <div className="facts">
                <span><b>Stable Diffusion 1.5</b> {sd ? <Badge>{sd.revision.slice(0, 7)}</Badge> : null}</span>
                <span><b>512</b> px</span>
                <span>UNet attention</span>
                <span>fp16 · gradient checkpointing · 8-bit AdamW</span>
                <span><b>{trainable === null ? "—" : params(trainable)}</b> trainable at rank {rank}</span>
              </div>
              {sdMissing && sd ? (
                <>
                  <div className="callout err" role="alert"><Icon name="alert" /><span><b>Stable Diffusion 1.5 is not downloaded.</b> Pull it ({bytes(sd.catalog_bytes)}), then reload this page.</span></div>
                  <CopyCommand command={sd.pull_command} />
                </>
              ) : null}
            </div>
          </section>
          <section className="card">
            <header><h2>Data</h2><span className="req">IMG-1.2</span></header>
            <div className="b">
              <div className="facts">
                <span className="mono" style={{ color: "var(--text-primary)" }}>{versionInfo.data?.dataset ?? "…"} · {version}</span>
                <span>train <b>{found ? count(found.train_rows) : "—"}</b></span>
                <span>validation <b>{found ? count(found.validation_rows) : "—"}</b> test rows, fixed</span>
                <span>captions from the label stage</span>
              </div>
            </div>
          </section>
          <section className="card">
            <header>
              <h2>Training</h2><span className="req">IMG-1.2 · UI-2.3</span><span className="spacer" />
              <span className="note">form from <span className="mono">GET /config/schemas/lora</span></span>
            </header>
            <div className="b">
              {fixedSchema && values ? (
                <>
                  <div className="fgrid">
                    <SchemaForm
                      schema={pick(fixedSchema, MAIN_FIELDS)}
                      values={values}
                      serverErrors={errors}
                      placeholders={{ seed: "drawn" }}
                      onChange={(next) => { setEdits({ ...values, ...next }); }}
                    />
                  </div>
                  <div className="lora-fold">
                    <Button size="sm" variant="ghost" aria-expanded={advanced} onClick={() => { setAdvanced((a) => !a); }}>
                      <Icon name={advanced ? "down" : "chevron"} />Advanced
                    </Button>
                    {advanced ? null : <span className="sum">{advancedSummary(values)}</span>}
                  </div>
                  {advanced ? (
                    <div className="fgrid">
                      <SchemaForm schema={pick(fixedSchema, ADVANCED_FIELDS)} values={values} serverErrors={errors} onChange={(next) => { setEdits({ ...values, ...next }); }} />
                    </div>
                  ) : null}
                </>
              ) : <Skeleton width={480} height={120} />}
            </div>
          </section>
          <section className="card">
            <header>
              <h2>Where to train</h2><span className="req">IMG-1.4 · ADR-0027</span><span className="spacer" />
              <span className="group-btns" role="group" aria-label="Where to train">
                <button type="button" className="btn sm" aria-pressed={where === "here"} onClick={() => { setWhere("here"); }}>This laptop</button>
                <button type="button" className="btn sm" aria-pressed={where === "bundle"} onClick={() => { setWhere("bundle"); }}>Kaggle/Colab bundle</button>
              </span>
            </header>
            <div className="b">
              {where === "here" ? (
                <span>Trains here on the <b>GPU queue</b>, one GPU job at a time. A sleep pauses it; it resumes from its last checkpoint.</span>
              ) : (
                <div className="lora-where">
                  <span>Exports one zip to train on a free <b>Kaggle or Colab GPU</b> (a T4), with a Colab notebook that runs every step. Nothing trains on this laptop.</span>
                  <div className="kv2">
                    <span>Images, {rows !== null ? `${count(found?.train_rows)} train and ${count(found?.validation_rows)} validation` : "train and validation"}, 512 px JPEG</span><span>{rows !== null ? `about ${bytes(rows * BUNDLE_BYTES_PER_IMAGE)}` : "—"}</span>
                    <span>Captions, the training code, README, licences</span><span>about {bytes(BUNDLE_FIXED_BYTES)}</span>
                    <span>Stable Diffusion 1.5</span><span>not in it</span>
                  </div>
                  <span>SD 1.5 is not in the zip: <span className="mono">run.py</span> downloads it there at <span className="mono">{sd ? sd.revision.slice(0, 7) : "its pinned revision"}</span> and checks every file’s hash.</span>
                  <div className="callout info"><Icon name="info" /><span>Bring the result back through <b className="mono">{remote.data?.drop_folder ?? ".\\imports"}</b> or <b>Import LoRA…</b></span></div>
                  {open.length ? (
                    <span>
                      <Link className="lora-link" to={`/models?import=${open[0]?.id ?? "1"}`}>{open.length} {open.length === 1 ? "bundle" : "bundles"} exported, waiting for {open.length === 1 ? "its" : "their"} result</Link>
                      {dropping ? (
                        <>; one is being imported from the drop folder (<span className="mono">{dropping.id}</span>, <Link className="lora-link mono" to={`/jobs/${dropping.importing?.job_id ?? ""}`}>{dropping.importing?.job_id}</Link>)</>
                      ) : (
                        <> ({open.map((r) => r.id).slice(0, 2).join(", ")}{open.length > 2 ? "…" : ""})</>
                      )}
                    </span>
                  ) : null}
                </div>
              )}
            </div>
          </section>
        </div>
        {where === "bundle" ? (
        <aside className="card check" aria-label="Bundle">
          <header><h2>Bundle</h2><span className="req">IMG-1.4</span></header>
          <div className="b">
            <div className="kv2">
              <span>Size</span><span>{bundleBytes !== null ? `about ${bytes(bundleBytes)}` : "—"}</span>
              <span>Export here, CPU queue</span><span>{rows !== null ? `about ${duration(Math.max(5, rows * EXPORT_SECONDS_PER_IMAGE))}` : "—"}</span>
              <span>Training on a T4</span><span>{found ? `about ${duration(found.steps * T4_STEP_SECONDS * Number(values?.batch_size ?? 1))}` : "—"}</span>
            </div>
            <div className="plan">No VRAM check here: it trains on the remote GPU. <span className="mono">run.py</span> refuses to start where 8-bit AdamW cannot run, and says to pick a T4.</div>
            {failure ? <ErrorState error={failure} title="The bundle could not be exported" /> : null}
            <Button variant="primary" disabled={!canStart} onClick={() => { void start(); }}><Icon name="package" />Export bundle</Button>
            <span className="note">Opens the export job (SCR-04). <kbd>Ctrl</kbd>+<kbd>Enter</kbd> starts it.</span>
          </div>
        </aside>
        ) : (
        <aside className="card check" aria-label="Estimate">
          <header><h2>Estimate</h2><span className="req">NFR-1 · IMG-1.2</span></header>
          <div className="b">
            {estimate.isError && Object.keys(estimateErrors).length === 0 ? (
              <ErrorState error={estimate.error} title="The estimate could not be made" onRetry={() => void estimate.refetch()} />
            ) : found ? (
              <>
                <div className="vram" aria-busy={estimate.isFetching}>
                  <div className="vbar" aria-hidden="true">
                    <i className="fix" style={{ width: pct(found.vram.unet_bytes + found.vram.lora_bytes) }} />
                    <i className="act" style={{ width: pct(found.vram.rest_bytes) }} />
                    <span className="cap" style={{ left: pct(found.vram.cap_bytes) }} />
                  </div>
                  <div className="vscale"><span>0</span><span style={{ marginLeft: "auto", marginRight: "9%" }}>cap {bytes(found.vram.cap_bytes)}</span><span>{bytes(found.vram.card_bytes)}</span></div>
                </div>
                <div className="kv2">
                  <span>SD 1.5 UNet, fp16</span><span>{bytes(found.vram.unet_bytes)}</span>
                  <span>LoRA and 8-bit AdamW, {params(found.trainable_parameters)} trainable</span><span>{bytes(found.vram.lora_bytes)}</span>
                  <span>Activations, the sample step, CUDA context</span><span>{bytes(found.vram.rest_bytes)}</span>
                  <span className="tot">Total</span><span className="tot">{bytes(found.vram.total_bytes)}</span>
                </div>
                {found.vram.fits ? (
                  <div className="callout ok" role="status"><Icon name="check" /><span>Fits under the cap.</span></div>
                ) : (
                  <div className="callout warn" role="status"><Icon name="alert" /><span><b>Over the {bytes(found.vram.cap_bytes)} cap by the estimate.</b> If it does run out of memory, it stops cleanly and suggests a smaller batch, then a smaller rank.</span></div>
                )}
                {gpuHolder ? (
                  <div className="callout info" role="status"><Icon name="info" /><span>The GPU is in use by <Link className="mono" to={`/jobs/${gpuHolder.id}`}>{gpuHolder.id}</Link> ({gpuHolder.kind}{holderStage?.step && holderStage.total ? `, step ${count(holderStage.step)} of ${count(holderStage.total)}` : ""}). This run <b>queues</b> and starts when it ends, as any training.</span></div>
                ) : null}
                <div className="plan">
                  Will run <b>{count(found.steps)} steps</b> ({text(values?.epochs, "1")} {values?.epochs === 1 ? "epoch" : "epochs"}) on the <b>GPU queue</b> at about <b>{found.step_seconds.toFixed(2)} s a step</b>: about <b>{duration(found.seconds)}</b>.{" "}
                  Encoding: {found.cache_hit ? <><b>cached already</b> ({bytes(found.cache_bytes)}, reused).</> : <>about <b>{duration(found.encode_seconds)}</b> first ({count(found.train_rows + found.validation_rows)} images), then reused.</>}{" "}
                  Checkpoints every {count(values?.checkpoint_every_steps as number)} steps and every {String(Math.round(Number(values?.checkpoint_every_s ?? 300) / 60))} min.
                </div>
              </>
            ) : sdMissing ? (
              <span className="note">No estimate until SD 1.5 is downloaded.</span>
            ) : (
              <span className="skeleton" style={{ width: 300, height: 120, display: "inline-block" }} />
            )}
            {failure ? <ErrorState error={failure} title="The run could not be started" /> : null}
            <Button variant="primary" disabled={!canStart} onClick={() => { void start(); }}>Start run<Icon name="play" /></Button>
            <span className="note">Opens the run’s live view (SCR-04). <kbd>Ctrl</kbd>+<kbd>Enter</kbd> starts it.</span>
          </div>
        </aside>
        )}
      </div>
      {drawer}
    </div>
  );
}
