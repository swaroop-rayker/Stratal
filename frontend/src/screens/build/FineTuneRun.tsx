// SCR-09 for a fine-tune of any pulled base (SCREENS v11; mockup M15-finetune_v1 frames B–E,
// G2 2026-12-23; ADR-0028 Addendum C, ADR-0014 Addendum C, ADR-0026 Addendum A; RUN-1.10.AC4,
// TRANS-1.2, LLM-5.1, IMG-1.2, UI-2.3, NFR-1). One page, three numbered steps:
//   1. the model, its method (LoRA or QLoRA, a refused one greyed with its reason; moved here
//      from step 3 at the owner's request, 2026-12-23) and where to start in its lineage (the
//      downloaded base, or an adapter trained here), from GET /fine-tune/bases;
//   2. the dataset split it learns from, those that do not fit saying why;
//   3. every setting, generated from the shape's schema, each changed one with its way back to
//      the default.
// The estimate is POST /jobs/validate's; the run starts with POST /jobs (or POST /bundles for
// an image LoRA trained on Kaggle or Colab). ?version= fills step 2, ?model= and ?from= step 1.
// ADR-0028 Addendum D: NLLB-200 is a LoRA base for any pair of its languages (D1-D6), and
// "Trained here" lists the models trained from their own weights (D7): the seq2seq model from
// scratch continues here; a builder network goes to its own fine-tune page (RUN-1.10).
import type { RJSFSchema } from "@rjsf/utils";
import { keepPreviousData, useQueries, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";

import { useDebounced } from "../../api/builder";
import { ApiError, api, call, type Schemas } from "../../api/client";
import { useDatasets, useStageSchema, useSystem } from "../../api/queries";
import {
  type BundleFamily,
  useDataPacks,
  useRemoteEstimate,
  useRemoteProfiles,
} from "../../api/remoteCompute";
import { show } from "../../components/SchemaForm";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { bytes, count, duration, gb } from "../../lib/format";
import { langName } from "../../lib/languages";
import { useCrumbs } from "../../shell/hooks";
import { plain } from "./LoraRun";
import { CopyCommand, FINETUNE_DATA } from "./TrainDrawer";

type Base = Schemas["BaseView"] & {
  role?: string | null;
  source_kind?: string;
  model_type?: string | null;
  default_targets?: string[];
  modules_to_save?: string[];
};
type Adapter = Schemas["AdapterView"];
type AdapterEstimate = {
  base: string;
  base_revision: string;
  role: string;
  family: string;
  target_modules: string[];
  modules_to_save: string[];
  train_rows: number;
  eval_rows: number;
  num_labels: number;
  trainable_parameters: number;
  adapter_bytes: number;
  base_mb: number;
  activations_mb: number;
  vram_estimate_mb: number;
  cap_mb: number;
  fits: boolean;
  suggestions: string[];
  steps: number;
  updates: number;
};
type Validation = Schemas["TrainValidation"] & { adapter?: AdapterEstimate | null };
type Version = Schemas["Version"];
type Shape = "seq2seq" | "lora" | "qlora" | "scratch" | "adapter";
type Values = Record<string, unknown>;

/** Each shape's settings, grouped as the mockup groups them (frames C and D). */
export const SECTIONS: Record<Shape, [string, string[]][]> = {
  seq2seq: [
    ["Adapter", ["rank", "alpha", "dropout", "target_modules"]],
    ["Training", ["epochs", "learning_rate", "batch_size", "accumulate", "max_tokens", "label_smoothing"]],
    ["Schedule and optimizer", ["schedule", "warmup_steps", "weight_decay", "grad_clip"]],
    ["Run", ["seed", "validate_every_steps", "checkpoint_every_steps", "checkpoint_every_s"]],
  ],
  qlora: [
    ["Quantisation", ["quant_type", "double_quant", "compute_dtype"]],
    ["Adapter", ["rank", "alpha", "dropout", "target_modules"]],
    ["Training", ["epochs", "learning_rate", "accumulate", "max_tokens", "token_budget", "weight_decay"]],
    ["Schedule and run", ["schedule", "warmup_steps", "seed", "checkpoint_every_s"]],
  ],
  scratch: [
    ["Model", ["layers", "width", "heads"]],
    ["Training", ["epochs", "learning_rate", "batch_size", "accumulate", "max_tokens", "label_smoothing", "dropout"]],
    ["Schedule and optimizer", ["schedule", "warmup_steps", "weight_decay", "grad_clip"]],
    ["Run", ["seed", "validate_every_steps", "checkpoint_every_steps", "checkpoint_every_s"]],
  ],
  lora: [
    ["Adapter", ["rank", "alpha", "target_modules"]],
    ["Training", ["epochs", "learning_rate", "batch_size", "accumulate", "weight_decay"]],
    ["Schedule and optimizer", ["schedule", "warmup_steps"]],
    ["Run", ["seed", "validate_every_steps", "sample_every_steps", "checkpoint_every_steps", "checkpoint_every_s"]],
  ],
  adapter: [
    ["Adapter", ["rank", "alpha", "dropout"]],
    ["Training", ["epochs", "learning_rate", "batch_size", "accumulate", "max_tokens", "precision", "grad_checkpointing", "text_column"]],
    ["Schedule and optimizer", ["schedule", "warmup_steps", "weight_decay", "grad_clip"]],
    ["Run", ["seed", "checkpoint_every_s"]],
  ],
};

/** The settings a continued adapter keeps (ADR-0028 C3, ADR-0014 Q4): shown, not changed. */
export const LOCKED: Record<Shape, string[]> = {
  seq2seq: ["rank", "alpha", "target_modules"],
  lora: ["rank", "alpha", "target_modules"],
  qlora: ["rank", "alpha", "target_modules", "quant_type", "double_quant", "compute_dtype"],
  scratch: ["layers", "width", "heads"],
  adapter: ["rank", "alpha", "target_modules"],
};

const FACTS: Record<Shape, string> = {
  seq2seq: "fp32 · AdamW · the base's tokenizer",
  qlora: "frozen base in 4-bit · LoRA in fp32 · 8-bit AdamW · gradient checkpointing",
  lora: "UNet frozen in fp16 · gradient checkpointing · 8-bit AdamW · nothing on the text encoder",
  scratch: "fp32 · AdamW · MarianMT's tokenizer · starts from the chosen version's weights",
  adapter: "frozen pretrained base · PEFT LoRA + trainable task head (modules_to_save) · EVAL-1.5 base vs adapter report",
};
const NLLB_FACTS = "frozen base in bf16 · LoRA in fp32 · bf16 autocast · AdamW · NLLB's tokenizer, the pair's codes";
const SCHEMA_OF: Record<Shape, string> = { seq2seq: "seq2seq", lora: "lora", qlora: "qlora", scratch: "seq2seq", adapter: "adapter" };
const GROUP_TITLE: Record<string, string> = {
  translation: "Translation",
  language: "Language model",
  encoders: "Text encoders",
  vision: "Vision encoders",
  images: "Images",
  trained: "Trained here",
};
const METHOD_NAME: Record<Schemas["MethodView"]["method"], string> = { lora: "LoRA", qlora: "QLoRA", full: "Full fine-tune", continue: "Continue training" };
const METHOD_WHAT: Record<Schemas["MethodView"]["method"], string> = {
  lora: "Trains small matrices beside the frozen weights, kept in their own precision.",
  qlora: "Loads the frozen base in 4-bit, so a model this size fits the card.",
  full: "Trains every weight from the chosen version, on the network page.",
  continue: "Trains every weight on, from the chosen version; its structure stays.",
};
const NO_DIRECTION: [string, string][] = [];

function fields(shape: Shape): string[] {
  return SECTIONS[shape].flatMap(([, names]) => names);
}

/** A field's default, its nullable form flattened (the seed is drawn when left empty). */
function defaultOf(prop: RJSFSchema | undefined): unknown {
  return prop ? plain(prop).default : undefined;
}

/** A field's schema as this model takes it: the family's own default, and NLLB's batch limit
 * (ADR-0028 Addendum D3), so the helper and "reset to" say what the server will use. */
export function propFor(schema: RJSFSchema, name: string, shape: Shape, family?: string): RJSFSchema | undefined {
  const prop = ((schema.properties ?? {}) as Record<string, RJSFSchema>)[name];
  if (!prop) return undefined;
  const extra = schema as { scratch_defaults?: Values; nllb_defaults?: Values };
  const own = shape === "scratch" ? extra.scratch_defaults : family === "nllb" ? extra.nllb_defaults : undefined;
  const out: RJSFSchema = own && name in own ? { ...plain(prop), default: own[name] as RJSFSchema["default"] } : prop;
  if (family === "nllb" && name === "batch_size") {
    return { ...plain(out), maximum: 4, description: "Pairs per step; at most 4 for NLLB (S-17b: 8 ran out of memory)." };
  }
  return out;
}

/** The form's starting values: every shown field's default, a family's own first (the
 * schema's ``scratch_defaults`` and ``nllb_defaults``, ADR-0028 Addendum D3). */
export function defaultsOf(schema: RJSFSchema, shape: Shape, family?: string): Values {
  const props = (schema.properties ?? {}) as Record<string, RJSFSchema>;
  const extra = schema as { scratch_defaults?: Values; nllb_defaults?: Values };
  const own = shape === "scratch" ? extra.scratch_defaults : family === "nllb" ? extra.nllb_defaults : undefined;
  const out: Values = {};
  for (const name of fields(shape)) {
    const value = own && name in own ? own[name] : defaultOf(props[name]);
    if (value !== undefined && value !== null) out[name] = value;
  }
  return out;
}

function same(a: unknown, b: unknown): boolean {
  if (Array.isArray(a) && Array.isArray(b)) {
    const key = (list: unknown[]) => list.map((x) => show(x)).sort().join();
    return key(a as unknown[]) === key(b as unknown[]);
  }
  return a === b;
}

/** What POST /jobs takes (C1): the settings, the seed only when given, a continued adapter's
 * locked settings left to the server, which fills them from the adapter (C3). */
export function requestOf(shape: Shape, values: Values, from: string | null, family?: string, baseName?: string | null): Values {
  const out: Values = {};
  for (const [name, value] of Object.entries(values)) {
    if (value === null || value === "" || (from && LOCKED[shape].includes(name))) continue;
    out[name] = value;
  }
  if (shape === "seq2seq") out.method = "lora";
  if (shape === "seq2seq" && family === "nllb") out.family = "nllb";
  if (shape === "scratch") out.method = "scratch";
  if ((shape === "adapter" || shape === "qlora") && baseName) out.base = baseName;
  if (from) out.init_from = from;
  return out;
}

/** The request key of POST /jobs a shape is sent under. */
function keyOf(shape: Shape): string {
  return shape === "scratch" ? "seq2seq" : shape;
}

function errorsOf(error: unknown, shape: string): Record<string, string> {
  const found: Record<string, string> = {};
  if (error instanceof ApiError) {
    for (const e of error.problem.errors) {
      if (e.loc[0] === shape && typeof e.loc[1] === "string") found[e.loc[1]] = e.msg;
    }
  }
  return found;
}

function params(n: number): string {
  return n >= 100_000 ? `${(n / 1e6).toFixed(2)} M` : count(n);
}

function splitRows(v: Pick<Version, "counts">): { train: number; val: number; test: number } {
  const split = (v.counts as { split?: { splits?: Record<string, { rows?: number }> } } | undefined)?.split?.splits ?? {};
  return { train: split.train?.rows ?? 0, val: split.val?.rows ?? 0, test: split.test?.rows ?? 0 };
}

function adapterLine(a: Adapter): string {
  const parts = [a.rank !== null ? `rank ${String(a.rank)}` : null, a.epochs !== null ? `${String(a.epochs)} ${a.epochs === 1 ? "epoch" : "epochs"}` : null, a.created_at.slice(0, 10)];
  return parts.filter(Boolean).join(" · ");
}

function metricText(a: Adapter): string {
  if (a.value === null) return "";
  return `${a.metric === "held_out_loss" ? "held-out" : "val loss"} ${a.value.toFixed(2)}`;
}

function typeName(prop: RJSFSchema): string {
  if (prop.enum) return "enum";
  if (prop.type === "integer") return "int";
  if (prop.type === "number") return "float";
  if (prop.type === "boolean") return "bool";
  if (prop.type === "array") return "list";
  return "value";
}

function helperOf(prop: RJSFSchema): string {
  const parts: string[] = [];
  if (prop.minimum !== undefined && prop.maximum !== undefined) parts.push(`${String(prop.minimum)}–${count(prop.maximum)}`);
  else if (prop.maximum !== undefined) parts.push(`at most ${String(prop.maximum)}`);
  if (prop.default !== undefined && prop.default !== null) parts.push(`default ${Array.isArray(prop.default) ? prop.default.join(", ") : show(prop.default)}`);
  if (prop.description) parts.push(prop.description);
  return parts.join(" · ");
}

/** One setting, generated from its schema (UI-2.3): a number, a choice, a switch, or a set of
 * target modules; a changed one says how to go back (C7), a locked one where it comes from. */
function Field({ name, prop, value, error, lockedBy, onChange }: {
  name: string;
  prop: RJSFSchema;
  value: unknown;
  error: string | undefined;
  lockedBy: string | null;
  onChange: (value: unknown) => void;
}) {
  const p = plain(prop);
  const id = `ft-${name}`;
  const fallback = p.default;
  const changed = !lockedBy && fallback !== undefined && fallback !== null && value !== undefined && !same(value, fallback);
  const items = p.items as RJSFSchema | undefined;
  const choices = (items?.enum ?? []) as string[];
  let control;
  if (p.type === "array" && choices.length) {
    const chosen = Array.isArray(value) ? (value as string[]) : [];
    control = (
      <div className="ft-checks" role="group" aria-labelledby={`${id}-label`}>
        {choices.map((c) => (
          <label key={c}>
            <input type="checkbox" checked={chosen.includes(c)} disabled={lockedBy !== null}
              onChange={(e) => { onChange(e.target.checked ? [...chosen, c] : chosen.filter((x) => x !== c)); }} />
            {c.replace(/_/g, " ")}
          </label>
        ))}
      </div>
    );
  } else if (p.enum) {
    control = (
      <select id={id} className="select mono" value={show(value ?? "")} disabled={lockedBy !== null}
        onChange={(e) => { const raw = e.target.value; const hit = (p.enum ?? []).find((o) => show(o) === raw); onChange(hit ?? raw); }}>
        {(p.enum ?? []).map((o) => <option key={show(o)} value={show(o)}>{show(o)}</option>)}
      </select>
    );
  } else if (p.type === "boolean") {
    control = (
      <select id={id} className="select mono" value={value ? "on" : "off"} disabled={lockedBy !== null} onChange={(e) => { onChange(e.target.value === "on"); }}>
        <option value="on">on</option><option value="off">off</option>
      </select>
    );
  } else {
    control = (
      <input id={id} className="input mono" inputMode="decimal" value={value === undefined || value === null ? "" : show(value)}
        placeholder={name === "seed" ? "drawn" : undefined} disabled={lockedBy !== null} aria-invalid={error ? true : undefined}
        onChange={(e) => { const raw = e.target.value.trim(); onChange(raw === "" ? null : Number.isFinite(Number(raw)) ? Number(raw) : raw); }} />
    );
  }
  return (
    <div className="field">
      <label htmlFor={p.type === "array" ? undefined : id} id={`${id}-label`}>
        <span className="mono">{name}</span><span className="type">{typeName(p)}</span>
        {changed ? <button type="button" className="ft-chg" onClick={() => { onChange(fallback); }}>reset to {Array.isArray(fallback) ? fallback.join(", ") : show(fallback)}</button> : null}
        {lockedBy ? <span className="ft-locked">kept from {lockedBy}</span> : null}
      </label>
      {control}
      <small style={error ? { color: "var(--danger)" } : undefined}>{error ?? helperOf(p)}</small>
    </div>
  );
}

function StepMark({ n, done }: { n: number; done: boolean }) {
  return done ? <span className="ft-step done" aria-label={`Step ${String(n)} done`}><Icon name="check" /></span> : <span className="ft-step" aria-hidden="true">{n}</span>;
}

/** Why a base cannot learn from the chosen split, or null when it can. */
function misfit(base: Base, version: Version | null): string | null {
  if (!version || base.family === "network") return null;
  const encoderTabular = base.role === "encoder_base" && version.dtype === "tabular";
  if (!encoderTabular && version.dtype !== base.data) {
    return `Learns from ${FINETUNE_DATA[base.data] ?? base.data}; this split is ${FINETUNE_DATA[version.dtype ?? ""] ?? version.dtype ?? "another type"}.`;
  }
  const langs = version.languages;
  if (base.directions.length && langs && !base.directions.some(([s, t]) => s === langs.source && t === langs.target)) {
    return `Translates ${base.directions.map(([s, t]) => `${s} → ${t}`).join(", ")}; this split is ${langs.source} → ${langs.target}.`;
  }
  const unknown = base.languages.length && langs ? [langs.source, langs.target].filter((c) => !base.languages.includes(c)) : [];
  if (unknown.length) return `${base.display} does not know ${unknown.map(langName).join(" or ")}.`;
  return null;
}

export function FineTuneRunScreen() {
  const navigate = useNavigate();
  const [search] = useSearchParams();
  useCrumbs([{ label: "Models", to: "/models" }, { label: "New fine-tune" }]);
  const bases = useQuery({ queryKey: ["fine-tune-bases"], queryFn: () => call(() => api.GET("/api/v1/fine-tune/bases")) });
  const datasets = useDatasets();
  const system = useSystem();

  const [picked, setBaseName] = useState<string | null>(search.get("model"));
  const [from, setFrom] = useState<string | null>(search.get("from"));
  const [modelDone, setModelDone] = useState(search.get("model") !== null);
  const [versionId, setVersionId] = useState<string | null>(search.get("version"));
  const [dataDone, setDataDone] = useState(search.get("version") !== null);
  const [method, setMethod] = useState<Schemas["MethodView"]["method"] | null>(null);
  const [edits, setEdits] = useState<Values | null>(null);
  const [where, setWhere] = useState<"here" | "bundle">(
    search.get("where") === "bundle" ? "bundle" : "here",
  );
  const [targetProfile, setTargetProfile] = useState("t4_16gb");
  const [dataPackId, setDataPackId] = useState("");
  const [weightsPackId, setWeightsPackId] = useState("");
  const [failure, setFailure] = useState<unknown>(null);
  const [starting, setStarting] = useState(false);

  const items: Base[] = bases.data?.items ?? [];
  const slugs = (datasets.data?.items ?? []).map((d) => d.slug);
  const versionLists = useQueries({
    queries: slugs.map((slug) => ({
      queryKey: ["versions", slug],
      queryFn: () => call(() => api.GET("/api/v1/datasets/{slug}/versions", { params: { path: { slug } } })),
    })),
  });
  const splits = useMemo(
    () =>
      versionLists
        .flatMap((q) => q.data?.items ?? [])
        .filter(
          (v) =>
            (v.stage === "split" || (v.stage === "tokenize" && v.dtype === "labelled_text")) &&
            v.dtype !== null &&
            (v.dtype in FINETUNE_DATA || v.dtype === "tabular"),
        ),
    [versionLists],
  );
  const version = splits.find((v) => v.version_id === versionId) ?? null;
  const versionsLoading = datasets.isPending || versionLists.some((q) => q.isPending);

  // With ?version= and no model chosen yet, the first base that fits it (frame A leads here).
  const fitting = version ? items.find((b) => misfit(b, version) === null && b.methods.some((m) => m.allowed)) ?? null : null;
  const baseName = picked ?? fitting?.name ?? null;
  const base = items.find((b) => b.name === baseName) ?? null;

  const allowedMethods = base?.methods.filter((m) => m.allowed) ?? [];
  const chosen = base?.methods.find((m) => m.method === method && m.allowed) ?? allowedMethods[0] ?? null;
  // A network is fine-tuned on its own page (D7), so it never reaches step 3 here.
  const rawShape = chosen?.shape as (Shape | "network" | null | undefined);
  const shape: Shape | null = rawShape && rawShape !== "network" ? rawShape : null;
  const schema = useStageSchema(shape ? SCHEMA_OF[shape] : "seq2seq", shape !== null);
  const adapterInfo = useQuery({
    queryKey: ["model-versions", from],
    queryFn: () => call(() => api.GET("/api/v1/model-versions/{version_id}", { params: { path: { version_id: from ?? "" } } })),
    enabled: from !== null,
  });
  const form: RJSFSchema | null = shape && schema.data ? schema.data : null;
  const props = (form?.properties ?? {}) as Record<string, RJSFSchema>;
  const family = base?.family;
  const initial = form && shape ? defaultsOf(form, shape, family) : null;
  const config: Values = adapterInfo.data?.config ?? {};
  const lockedValues: Values = from && shape ? Object.fromEntries(LOCKED[shape].map((k) => [k, config[k] ?? defaultOf(props[k])])) : {};
  const values = initial ? { ...initial, ...(edits ?? {}), ...lockedValues } : null;

  const ready = modelDone && dataDone && base !== null && version !== null && shape !== null && values !== null && misfit(base, version) === null;
  const body = ready ? requestOf(shape, values, from, family, base.name) : null;
  const debounced = useDebounced(body, 300);
  const remoteFamily: BundleFamily =
    shape === "lora"
      ? "image_lora"
      : shape === "qlora"
        ? "qlora"
        : shape === "seq2seq"
          ? "seq2seq_adapter"
          : shape === "adapter"
            ? base?.role === "vision_base"
              ? "vision_adapter"
              : "encoder_adapter"
            : "builder";
  const remoteProfiles = useRemoteProfiles(where === "bundle");
  const dataPacks = useDataPacks(
    version ? { kind: "data", dataset_version_id: version.version_id } : undefined,
    where === "bundle" && version !== null,
  );
  const weightsPacks = useDataPacks({ kind: "weights" }, where === "bundle");
  const remoteEstimate = useRemoteEstimate(
    ready && where === "bundle" && debounced !== null
      ? {
          family: remoteFamily,
          kind: "train",
          target_profile: targetProfile,
          config: debounced,
          model_version_id: from,
          base: base.name,
          dataset_version: version.version_id,
        }
      : null,
    ready && where === "bundle" && debounced !== null,
  );
  const estimate = useQuery({
    queryKey: ["fine-tune-validate", shape, version?.version_id, debounced],
    queryFn: () => call(() => api.POST("/api/v1/jobs/validate", { body: { kind: "train", dataset_version: version?.version_id ?? "", [keyOf(shape ?? "seq2seq")]: debounced } as never })),
    enabled: ready && debounced !== null && where === "here",
    placeholderData: keepPreviousData,
    retry: false,
  });
  const key = keyOf(shape ?? "seq2seq");
  const serverErrors = { ...errorsOf(estimate.error, key), ...errorsOf(failure, key) };
  const refusal = estimate.error instanceof ApiError && Object.keys(errorsOf(estimate.error, key)).length === 0 ? estimate.error.problem : null;

  function pickMethod(m: Schemas["MethodView"]["method"]) {
    setMethod(m);
    if (base?.group !== "trained") setFrom(null); // an adapter continues only by its own method
    setEdits(null);
  }

  function pickBase(name: string) {
    setBaseName(name);
    const own = items.find((b) => b.name === name);
    // D7: a model trained here has no downloaded base; it starts from its newest version.
    setFrom(own?.group === "trained" ? own.lineages[0]?.versions[0]?.version_id ?? null : null);
    setMethod(null);
    setEdits(null);
  }

  function useModel() {
    if (base?.family === "network" && from) {
      void navigate(`/runs/new?init_from=${from}`); // RUN-1.10's page, its own checks (D7)
      return;
    }
    setModelDone(true);
  }

  async function start() {
    if (!body || !version || !shape) return;
    setStarting(true);
    setFailure(null);
    try {
      let made: unknown;
      if (where === "bundle") {
        if (shape === "lora" && !dataPackId && !weightsPackId && targetProfile === "t4_16gb") {
          made = await call(() =>
            api.POST("/api/v1/bundles", { body: { dataset_version: version.version_id, lora: body } as never }),
          );
        } else {
          made = await call(() =>
            api.POST("/api/v1/bundles", {
              body: {
                dataset_version: version.version_id,
                kind: "train",
                family: remoteFamily,
                target_profile: targetProfile,
                config: body,
                model_version_id: from,
                data_pack_id: dataPackId || null,
                weights_pack_id: weightsPackId || null,
                base: base?.name ?? null,
              } as never,
            }),
          );
        }
      } else {
        made = await call(() =>
          api.POST("/api/v1/jobs", {
            body: { kind: "train", dataset_version: version.version_id, [keyOf(shape)]: body } as never,
          }),
        );
      }
      void navigate(`/jobs/${(made as { id: string }).id}`);
    } catch (error) {
      setFailure(error);
    } finally {
      setStarting(false);
    }
  }

  if (bases.isError) {
    return (
      <div className="scr09">
        <div className="phead"><h1>New fine-tune</h1></div>
        <section className="card"><header><StepMark n={1} done={false} /><h2>Model</h2></header>
          <div className="b"><ErrorState error={bases.error} title="The models could not be loaded" onRetry={() => void bases.refetch()} /></div>
        </section>
      </div>
    );
  }

  // ------------------------------------------------------------------ step 1: the model
  const groups = (["translation", "language", "encoders", "vision", "images", "trained"] as const)
    .map((g) => [g, items.filter((b) => (b.group as string) === g)] as const)
    .filter(([, list]) => list.length);
  const lineages = base ? base.lineages.filter((l) => base.group === "trained" || chosen === null || l.method === chosen.method) : [];
  const methodCards = base ? (
    <>
    <div className="ft-grp" id="ft-method-title">Method</div>
    <fieldset className="ft-methods kinds ft-method-pick" aria-labelledby="ft-method-title">
      {base.methods.map((m) => (
        <label key={m.method} className="kc" aria-disabled={!m.allowed || undefined}>
          <input type="radio" name="ft-method" checked={chosen?.method === m.method} disabled={!m.allowed}
            onChange={() => { pickMethod(m.method); }} />
          <b>{METHOD_NAME[m.method]}{m.allowed ? null : <Badge>not offered</Badge>}</b>
          {m.allowed
            ? <span className="what">{METHOD_WHAT[m.method]}</span>
            : <span className="why"><Icon name="info" /><span>{m.reason}</span></span>}
        </label>
      ))}
    </fieldset>
    </>
  ) : null;
  const modelCard = (
    <section className="card" aria-label="Step 1: the model">
      <header>
        <StepMark n={1} done={modelDone && base !== null} /><h2>Model</h2><span className="req">REG-1.3 · RUN-1.10</span><span className="spacer" />
        {modelDone && base ? <Button size="sm" variant="ghost" onClick={() => { setModelDone(false); }}>Change</Button> : null}
      </header>
      <div className="b">
        {bases.isPending ? (
          <div aria-busy="true" style={{ display: "flex", flexDirection: "column", gap: "var(--sp-2)" }}><Skeleton width={320} /><Skeleton width={420} /><Skeleton width={240} /></div>
        ) : modelDone && base ? (
          <div className="ft-sum">
            <b>{base.display}</b>
            {base.group === "trained" ? null : <span className="mono">{base.name}</span>}
            {chosen ? <span>{METHOD_NAME[chosen.method]}</span> : null}
            <span>{from ? <>continues <span className="mono">{from}</span></> : "starts from the downloaded base"}</span>
          </div>
        ) : (
          <>
            <div className="ft-choose">
              <div role="listbox" aria-label="Models">
                {groups.map(([g, list]) => (
                  <div key={g}>
                    <div className="ft-grp">{GROUP_TITLE[g]}</div>
                    {list.map((b) => {
                      const why = misfit(b, version) ?? (b.methods.some((m) => m.allowed || m.reason?.startsWith("Download")) ? null : b.methods[0]?.reason ?? null);
                      const adapters = b.lineages.reduce((n, l) => n + l.versions.length, 0);
                      const trained = b.group === "trained";
                      return (
                        <button key={b.name} type="button" role="option" className="ft-m" aria-selected={b.name === baseName} aria-disabled={why !== null || undefined}
                          onClick={() => { if (why === null) pickBase(b.name); }}>
                          {b.display}
                          <small>{why ?? (trained
                            ? `${b.family === "network" ? "builder network" : "seq2seq from scratch"}${b.task ? ` · ${b.task}` : ""} · ${String(adapters)} ${adapters === 1 ? "version" : "versions"}`
                            : `${bytes(b.weights_bytes)} · ${adapters === 0 ? "no adapters" : `${String(adapters)} ${adapters === 1 ? "adapter" : "adapters"}`}${b.pulled ? "" : " · not downloaded"}`)}</small>
                        </button>
                      );
                    })}
                  </div>
                ))}
              </div>
              <div>
                {base ? (
                  <>
                    {methodCards}
                    <div className="ft-grp">Start from · {base.display} and its lineage</div>
                    {base.note ? (
                      <div className="ft-line" style={{ display: "block" }}>
                        <div className="callout warn"><Icon name="info" /><span>{base.note}</span></div>
                      </div>
                    ) : null}
                    {!base.pulled ? (
                      <div className="ft-line" style={{ display: "block" }}>
                        <div className="callout info"><Icon name="info" /><span><b>{base.display} is not downloaded</b> ({bytes(base.weights_bytes)}). Run:</span></div>
                        <CopyCommand command={base.pull_command} />
                      </div>
                    ) : null}
                    {base.group === "trained" ? null : (
                      <label className={from === null ? "ft-line on" : "ft-line"}>
                        <input type="radio" name="ft-from" checked={from === null} onChange={() => { setFrom(null); setEdits(null); }} />
                        <span><b>The downloaded base</b><br /><span className="mono">{base.name}</span> · a new adapter in its lineage</span>
                        <span className="num" />
                      </label>
                    )}
                    {lineages.map((lineage) => (
                      <div key={lineage.lineage_id}>
                        <span className="kid-name">{lineage.name}</span>
                        {lineage.versions.map((a) => (
                          <label key={a.version_id} className={from === a.version_id ? "ft-line kid on" : "ft-line kid"}>
                            <input type="radio" name="ft-from" checked={from === a.version_id} onChange={() => { setFrom(a.version_id); setMethod(lineage.method); setEdits(null); }} />
                            <span><b className="mono">{a.version_id}</b> <Badge>{base.group === "trained" ? "model" : "adapter"}</Badge><br />{adapterLine(a)} · {base.family === "network" ? "fine-tune it on the network page" : base.group === "trained" ? "continue training this model" : "continue training this adapter"}</span>
                            <span className="num">{metricText(a)}</span>
                          </label>
                        ))}
                      </div>
                    ))}
                    {lineages.length ? (
                      <div className="ft-line" style={{ display: "flex", gap: "var(--sp-2)", color: "var(--text-muted)" }}>
                        <Icon name="info" /><span>{base.family === "network"
                          ? "A builder network fine-tunes on its own page: freezing layers, resetting the head, its checks (RUN-1.10)."
                          : base.family === "scratch"
                            ? "Continuing keeps the model’s layers, width and heads, and the new version joins its lineage with it as parent."
                            : "Continuing keeps the adapter’s rank and layers, and the new version joins its lineage with it as parent."}</span>
                      </div>
                    ) : null}
                  </>
                ) : <div className="ft-grp">Choose a model on the left.</div>}
              </div>
            </div>
            <div style={{ display: "flex" }}>
              <span className="spacer" />
              <Button variant="primary" disabled={!base || !base.pulled || chosen === null || (base.group === "trained" && !from)} onClick={useModel}>{base?.family === "network" ? "Fine-tune on the network page" : "Use this model"}<Icon name="chevron" /></Button>
            </div>
          </>
        )}
      </div>
    </section>
  );

  // ------------------------------------------------------------------ step 2: the dataset
  const langs = (v: Version) => (v.languages ? `pairs ${v.languages.source} → ${v.languages.target}` : FINETUNE_DATA[v.dtype ?? ""] ?? v.dtype);
  const offered = base
    ? splits.filter((v) => v.dtype === base.data || ((base.group as string) === "encoders" && v.dtype === "tabular"))
    : [];
  const directions = base?.directions.length ? (base.directions as [string, string][]) : NO_DIRECTION;
  const dataCard = !modelDone || !base ? (
    <section className="card collapsed"><header><StepMark n={2} done={false} /><h2>Dataset</h2></header></section>
  ) : (
    <section className="card" aria-label="Step 2: the dataset">
      <header>
        <StepMark n={2} done={dataDone && version !== null} /><h2>Dataset</h2><span className="req">DATA-5.4 · RUN-1.10</span><span className="spacer" />
        {dataDone && version ? <Button size="sm" variant="ghost" onClick={() => { setDataDone(false); }}>Change</Button> : null}
      </header>
      <div className="b">
        {versionsLoading ? <Skeleton width={420} height={60} /> : offered.length === 0 ? (
          <>
            <div className="callout info"><Icon name="info" /><span><b>No split for this model yet.</b> {base.display} learns from {FINETUNE_DATA[base.data] ?? base.data}{directions.length ? ` (${directions.map(([s, t]) => `${langName(s)} → ${langName(t)}`).join(", ")})` : ""}. Ingest one, then split it.</span></div>
            <div><Button size="sm" onClick={() => { void navigate("/datasets"); }}>Open Datasets</Button></div>
          </>
        ) : dataDone && version ? (
          <div className="ft-sum">
            <b>{version.dataset}</b><span className="mono">{version.version_id}</span><span>{langs(version)}</span>
            <span>train <b>{count(splitRows(version).train)}</b></span><span>test <b>{count(splitRows(version).test)}</b></span>
          </div>
        ) : (
          <table className="ft-t">
            <thead><tr><th>Dataset split</th><th>Type</th><th>Train</th><th>Validation</th><th>Test</th><th /></tr></thead>
            <tbody>
              {offered.map((v) => {
                const rows = splitRows(v);
                const why = misfit(base, v) ?? (rows.train === 0 ? "it has no train rows" : null);
                const on = v.version_id === versionId;
                return (
                  <tr key={v.version_id} className={on ? "on" : undefined} tabIndex={why ? -1 : 0} aria-disabled={why ? true : undefined} aria-selected={on}
                    onClick={() => { if (!why) { setVersionId(v.version_id); setDataDone(true); } }}
                    onKeyDown={(e) => { if (!why && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); setVersionId(v.version_id); setDataDone(true); } }}>
                    <td><b>{v.dataset}</b> · <span className="mono">{v.version_id}</span></td>
                    <td>{langs(v)}</td>
                    <td className="mono">{count(rows.train)}</td><td className="mono">{count(rows.val)}</td><td className="mono">{count(rows.test)}</td>
                    <td>{why ?? (on ? "selected" : "")}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );

  // ------------------------------------------------------------------ step 3: method and settings
  const settingsCard = !modelDone || !dataDone || !base || !version ? (
    <section className="card collapsed"><header><StepMark n={3} done={false} /><h2>Settings</h2></header></section>
  ) : (
    <section className="card" aria-label="Step 3: settings">
      <header>
        <StepMark n={3} done={false} /><h2>Settings{chosen ? ` · ${METHOD_NAME[chosen.method]}` : ""}</h2><span className="req">UI-2.3 · ADR-0028 C</span><span className="spacer" />
        <Button size="sm" variant="ghost" disabled={edits === null} onClick={() => { setEdits(null); }}>Reset to defaults</Button>
      </header>
      <div className="b">
        {shape ? (
          <div className="facts">
            <span>{family === "nllb" ? NLLB_FACTS : FACTS[shape]}</span>
            {shape === "scratch" ? (
              <Link
                className="btn sm ghost"
                to={`/models/build?mode=templates&template=encdec${versionId ? `&version=${encodeURIComponent(versionId)}` : ""}`}
              >
                Edit the structure…
              </Link>
            ) : null}
          </div>
        ) : null}
        {schema.isError ? <ErrorState error={schema.error} title="The settings could not be loaded" onRetry={() => void schema.refetch()} /> : !values || !shape ? <Skeleton width={480} height={160} /> : (
          SECTIONS[shape].map(([title, names]) => (
            <div key={title}>
              <div className="ft-h">{title}</div>
              <div className="ft-g">
                {names.map((n) => {
                  const prop = form ? propFor(form, n, shape, family) : undefined;
                  return prop ? (
                    <Field key={n} name={n} prop={prop} value={values[n]} error={serverErrors[n]}
                      lockedBy={from && LOCKED[shape].includes(n) ? from : null}
                      onChange={(value) => { setEdits({ ...(edits ?? {}), [n]: value }); }} />
                  ) : null;
                })}
              </div>
            </div>
          ))
        )}
        <div className="field">
          <label htmlFor="ft-where">Where to train</label>
          <select id="ft-where" className="select" value={where} onChange={(e) => { setWhere(e.target.value as "here" | "bundle"); }}>
            <option value="here">This laptop (6 GB)</option>
            <option value="bundle">Kaggle or Colab bundle</option>
          </select>
          <small>
            A bundle exports byte-identical stage code for a free T4/L4/A100 GPU with --resume checkpointing and comes back through Import (RUN-1.14).
          </small>
        </div>
        {where === "bundle" ? (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: "var(--sp-3)" }}>
            <div className="field">
              <label htmlFor="ft-remote-profile">Remote GPU profile</label>
              <select
                id="ft-remote-profile"
                className="select"
                value={targetProfile}
                onChange={(e) => { setTargetProfile(e.target.value); }}
              >
                {(remoteProfiles.data?.items ?? [
                  { id: "t4_16gb", display: "Kaggle / Colab T4 (16 GB)", safe_cap_mb: 13056, recommended_precision: "fp16" },
                  { id: "p100_16gb", display: "Kaggle P100 (16 GB)", safe_cap_mb: 13926, recommended_precision: "fp16" },
                  { id: "l4_24gb", display: "Colab L4 (24 GB)", safe_cap_mb: 20400, recommended_precision: "bf16" },
                  { id: "a100_40gb", display: "Colab A100 (40 GB)", safe_cap_mb: 34816, recommended_precision: "bf16" },
                ]).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.display} · cap {gb(p.safe_cap_mb)} GB ({p.recommended_precision})
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="ft-data-pack">Data transfer (DATA-1.6)</label>
              <select
                id="ft-data-pack"
                className="select"
                value={dataPackId}
                onChange={(e) => { setDataPackId(e.target.value); }}
              >
                <option value="">Inline in bundle zip (≤ 250 MB)</option>
                {(dataPacks.data?.items ?? [])
                  .filter((p) => p.downloadable)
                  .map((p) => (
                    <option key={p.id} value={p.id}>
                      Reuse Data Pack {p.id} ({bytes(p.pack_bytes)} · verified)
                    </option>
                  ))}
              </select>
            </div>
            {(weightsPacks.data?.items ?? []).some((p) => p.downloadable) ? (
              <div className="field">
                <label htmlFor="ft-weights-pack">Weights Pack (optional)</label>
                <select
                  id="ft-weights-pack"
                  className="select"
                  value={weightsPackId}
                  onChange={(e) => { setWeightsPackId(e.target.value); }}
                >
                  <option value="">None (Hub base or inline ≤ 500 MB)</option>
                  {(weightsPacks.data?.items ?? [])
                    .filter((p) => p.downloadable)
                    .map((p) => (
                      <option key={p.id} value={p.id}>
                        Reuse Weights Pack {p.id} ({bytes(p.pack_bytes)})
                      </option>
                    ))}
                </select>
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    </section>
  );

  // ------------------------------------------------------------------ the estimate
  const found: Validation | undefined = estimate.data;
  const card = (system.data?.vram_total_mb ?? 6144) * 2 ** 20;
  const capFraction = system.data?.vram_cap_fraction ?? 0.85;
  let total = 0, cap = card * capFraction, steps = 0, seconds = 0, trainable = 0, stepSeconds = 0;
  let suggestions: string[] = [];
  if (found?.seq2seq) { total = found.seq2seq.vram_estimate_mb * 2 ** 20; steps = found.seq2seq.steps; seconds = found.seq2seq.seconds; trainable = found.seq2seq.trainable_parameters; stepSeconds = found.seq2seq.step_seconds; }
  if (found?.qlora) { total = found.qlora.vram_estimate_mb * 2 ** 20; cap = found.qlora.cap_mb * 2 ** 20; steps = found.qlora.steps; seconds = found.qlora.seconds; trainable = found.qlora.trainable_parameters; stepSeconds = found.qlora.step_seconds; }
  if (found?.lora) { total = found.lora.vram.total_bytes; cap = found.lora.vram.cap_bytes; steps = found.lora.steps; seconds = found.lora.seconds; trainable = found.lora.trainable_parameters; stepSeconds = found.lora.step_seconds; }
  if (found?.adapter) {
    total = found.adapter.vram_estimate_mb * 2 ** 20;
    cap = found.adapter.cap_mb * 2 ** 20;
    steps = found.adapter.steps;
    seconds = Math.max(10, found.adapter.steps * 0.15);
    trainable = found.adapter.trainable_parameters;
    stepSeconds = 0.15;
    suggestions = found.adapter.suggestions;
  }
  const remEst = where === "bundle" ? remoteEstimate.data : undefined;
  const fits = where === "bundle" ? Boolean(remEst?.fits_remote) : (found !== undefined && total <= cap);
  const pct = (n: number) => `${String(Math.min(100, (100 * n) / card))}%`;
  const canStart = where === "bundle"
    ? ready && fits && !remoteEstimate.isFetching && !starting
    : ready && fits && !estimate.isFetching && Object.keys(serverErrors).length === 0 && refusal === null && !starting;
  const estimateCard = (
    <aside className="card check" aria-label="Estimate">
      <header>
        <h2>{where === "bundle" ? "Remote GPU estimate" : "Estimate"}</h2>
        <span className="req">{where === "bundle" ? "RUN-1.14" : "NFR-1"}</span>
      </header>
      <div className="b">
        {!ready ? (
          <span className="note">The memory and time appear once a model and a dataset are chosen.</span>
        ) : where === "bundle" ? (
          remoteEstimate.isError ? (
            <ErrorState error={remoteEstimate.error} title="Remote estimate failed" onRetry={() => void remoteEstimate.refetch()} />
          ) : remEst ? (
            <>
              <div className="vram" aria-busy={remoteEstimate.isFetching}>
                <div className="vbar" aria-hidden="true">
                  <i
                    className="fix"
                    style={{ width: `${String(Math.min(100, (100 * remEst.vram_mb) / Math.max(1, remEst.safe_cap_mb / 0.85)))}%` }}
                  />
                  <span className="cap" style={{ left: "85%" }} />
                </div>
                <div className="vscale">
                  <span>0</span>
                  <span style={{ marginLeft: "auto", marginRight: "6%" }}>cap {gb(remEst.safe_cap_mb)} GB</span>
                  <span>{gb(remEst.safe_cap_mb / 0.85)} GB</span>
                </div>
              </div>
              <div className="kv2">
                <span>Target GPU</span><span>{remEst.profile_display}</span>
                <span>Runtime precision</span><span className="mono">{remEst.runtime_precision}</span>
                <span className="tot">Est. peak VRAM</span><span className="tot">{gb(remEst.vram_mb)} GB</span>
              </div>
              {remEst.fits_remote ? (
                <div className="callout ok" role="status">
                  <Icon name="check" />
                  <span>
                    <b>Fits {remEst.profile_display} ({gb(Math.max(0, remEst.headroom_mb))} GB headroom).</b>{" "}
                    {remEst.precision_note ?? "Local 6 GB cap bypassed safely; byte-identical code with --resume checkpoints."}
                  </span>
                </div>
              ) : (
                <div className="callout err" role="alert">
                  <Icon name="alert" />
                  <span>
                    <b>{remEst.incompatibility_reason ?? `Over ${remEst.profile_display} safe cap (${gb(remEst.safe_cap_mb)} GB).`}</b>{" "}
                    {remEst.suggestions.join(" · ")}
                  </span>
                </div>
              )}
            </>
          ) : (
            <span className="skeleton" style={{ width: 300, height: 120, display: "inline-block" }} />
          )
        ) : refusal ? (
          <div className="callout err" role="alert"><Icon name="alert" /><span><b>{refusal.detail}</b> {refusal.suggested_action}</span></div>
        ) : estimate.isError && Object.keys(serverErrors).length === 0 ? (
          <ErrorState error={estimate.error} title="The estimate could not be made" onRetry={() => void estimate.refetch()} />
        ) : found ? (
          <>
            <div className="vram" aria-busy={estimate.isFetching}>
              <div className="vbar" aria-hidden="true"><i className="fix" style={{ width: pct(total) }} /><span className="cap" style={{ left: pct(cap) }} /></div>
              <div className="vscale"><span>0</span><span style={{ marginLeft: "auto", marginRight: "6%" }}>cap {bytes(cap)}</span><span>{bytes(card)}</span></div>
            </div>
            <div className="kv2">
              <span>Trainable parameters</span><span>{params(trainable)}</span>
              <span>{shape === "scratch" ? "Model, about" : "Adapter, about"}</span><span>{bytes(trainable * 4)}</span>
              <span className="tot">Peak on the card</span><span className="tot">{bytes(total)}</span>
            </div>
            {fits
              ? <div className="callout ok" role="status"><Icon name="check" /><span>Fits under the cap.</span></div>
              : <div className="callout err" role="alert"><Icon name="alert" /><span><b>Over the {bytes(cap)} cap.</b> {suggestions.length > 0 ? suggestions.join(" · ") : "Lower the rank, the tokens a step or the batch."}</span></div>}
            <div className="plan">
              Will run <b>{count(steps)} steps</b> on the <b>GPU queue</b> at about <b>{stepSeconds.toFixed(2)} s a step</b>: about <b>{duration(seconds)}</b>.
              {found.parent_version_id ? <> It continues <span className="mono">{found.parent_version_id}</span>.</> : null}
            </div>
          </>
        ) : (
          <span className="skeleton" style={{ width: 300, height: 120, display: "inline-block" }} />
        )}
        {failure && Object.keys(errorsOf(failure, key)).length === 0 ? <ErrorState error={failure} title="The run could not be started" /> : null}
        <Button variant="primary" disabled={!canStart} onClick={() => { void start(); }}>{where === "bundle" ? "Export bundle" : "Start run"}<Icon name="play" /></Button>
        <span className="note">
          {where === "bundle"
            ? "Opens the export job (SCR-04) with bundle & Colab notebook downloads."
            : "Opens the job’s live view (SCR-04)."}
        </span>
      </div>
    </aside>
  );

  return (
    <div className="scr09">
      <div className="phead"><h1>New fine-tune</h1><span className="sub">Choose a model and version, a dataset, then the settings; it registers an adapter version when it completes</span></div>
      <div className="runcols">
        <div className="cards">{modelCard}{dataCard}{settingsCard}</div>
        {estimateCard}
      </div>
    </div>
  );
}
