// SCR-09 (M9, mockup SCR-09_v1; study part M10, SCR-09hpo_v1): set up one training run, or a
// study of many, and start it (BUILD-1.2, BUILD-1.3, RUN-1.9, UI-2.3, ML-1.1, ML-1.4,
// HPO-1.1). The model is a network (the builder's draft for ?version=, or with ?from=job_…
// that run's model and settings, ?batch_size= overriding) or a classical estimator, chosen
// before this page (?kind=, SCREENS.md v3; the Train a model drawer when absent). ?study=
// prefills the best configuration of a study (HPO-1.5). ?init_from=mv_… fine-tunes a trained
// version (RUN-1.10, mockup SCR-09v2_v1 frames E and F): its model and settings, its split by
// default, the checks from POST /jobs/validate. The VRAM check warns and never blocks
// (decision 6); for a study it takes the worst case in the space.
import type { RJSFSchema } from "@rjsf/utils";
import { useQuery } from "@tanstack/react-query";
import { type CSSProperties, type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router";

import { type Optimizer, useDebounced, useSpecSchema, useTemplates, useValidate } from "../../api/builder";
import { ApiError, api, call } from "../../api/client";
import { useDatasets, useStageSchema, useSystem, useVersion, useVersions } from "../../api/queries";
import { useSettings, useVersionDetail } from "../../api/registry";
import { useDataPacks, useRemoteEstimate, useRemoteProfiles } from "../../api/remoteCompute";
import { fieldName, type Marker, useStudy } from "../../api/studies";
import { type FieldDecor, SchemaForm } from "../../components/SchemaForm";
import { EmptyState, ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { bytes, count, gb } from "../../lib/format";
import { emptyGraph, type Graph, loadDraft } from "../../lib/graph";
import { loadDraftV2 } from "../../lib/graph_v2";
import { useCrumbs } from "../../shell/hooks";
import { inputVersion } from "../job/jobs";
import { layerTypes } from "./layers";
import { AddParameter, type LayerField, StudyCard, type StudyLimits, type SpaceRow, TuneButton, TuneEditor, tuneHelper } from "./StudyParts";
import {
  type BuilderLoraValue,
  type ClassicalContinuationInfo,
  FreezeCard,
  StartFromCard,
  useCandidates,
  useTrainValidate,
} from "./FineTune";
import { isLoraJob, LoraRunScreen } from "./LoraRun";
import { FineTuneRunScreen } from "./FineTuneRun";
import { isSeq2SeqJob, Seq2SeqRunScreen } from "./Seq2SeqRun";
import { TrainDrawer, trainable } from "./TrainDrawer";
import { isTunable, largest, NETWORK_TUNABLE, paths, spaceErrors, specProblem, startSpec, toMarker, TRIAL_START_S, type TuneSpec } from "./study";
import { vramCheck } from "./vram";

type Values = Record<string, unknown>;
type Device = "auto" | "gpu" | "cpu";
type Mode = "network" | "classical";
type Task = "classification" | "regression";
const REFERENCE_TEMPLATE: Record<string, string> = { mlp: "MLP", small_cnn: "Small CNN" };
const HIDDEN = new Set([
  "model",
  "device",
  "loader_workers",
  "algorithm_version",
  "init_from",
  "reset_head",
  "freeze",
  "lora",
  "secondary_dataset_version",
  "text_mix_ratio",
  "hybrid_mode",
]);

/** The objectives a study may optimise, by model kind and task (stratal.hpo.config.OBJECTIVES). */
export const OBJECTIVES: Record<Mode, Record<Task, Record<string, "maximize" | "minimize">>> = {
  network: {
    classification: { val_accuracy: "maximize", val_loss: "minimize" },
    regression: { val_rmse: "minimize", val_loss: "minimize" },
  },
  classical: {
    classification: { cv_accuracy: "maximize", cv_macro_f1: "maximize" },
    regression: { cv_r2: "maximize", cv_rmse: "minimize" },
  },
};

/** The train schema without the fields this page handles itself; momentum only for SGD.
 * Nullable fields (anyOf with null) are unwrapped just like estimator params so rjsf renders
 * a plain optional input instead of an anyOf selector. */
export function trainForm(schema: RJSFSchema, optimizer: unknown): RJSFSchema {
  const unwrapped = paramsForm(schema);
  const properties = Object.fromEntries(
    Object.entries(unwrapped.properties ?? {}).filter(
      ([name]) => !HIDDEN.has(name) && (name !== "momentum" || optimizer === "sgd"),
    ),
  );
  return { type: "object", properties };
}

/** An estimator's parameters as a form: a nullable field becomes its non-null type. */
export function paramsForm(schema: RJSFSchema | undefined): RJSFSchema {
  const properties: Record<string, RJSFSchema> = {};
  for (const [name, prop] of Object.entries((schema?.properties ?? {}) as Record<string, RJSFSchema>)) {
    const options = (prop.anyOf ?? []) as RJSFSchema[];
    const real = options.filter((o) => o.type !== "null");
    if (options.length && real.length === 1) {
      const rest: RJSFSchema = { ...prop };
      delete rest.anyOf;
      properties[name] = { ...rest, ...real[0], default: undefined };
    } else properties[name] = prop;
  }
  return { type: "object", properties };
}

/** A field's value as text; "?" for anything that is not a number or a string. */
function text(value: unknown): string {
  return typeof value === "number" || typeof value === "string" ? String(value) : "?";
}

function optimizerOf(values: Values): Optimizer {
  if (values.optimizer !== "sgd") return "adam";
  return typeof values.momentum === "number" && values.momentum > 0 ? "sgd_momentum" : "sgd";
}

function trainRows(counts: Record<string, unknown> | undefined): number | null {
  const split = counts?.split as { splits?: Record<string, { rows?: number }> } | undefined;
  return split?.splits?.train?.rows ?? null;
}

function splitRows(counts: Record<string, unknown> | undefined): Record<string, number> {
  const split = counts?.split as { splits?: Record<string, { rows?: number }> } | undefined;
  return Object.fromEntries(Object.entries(split?.splits ?? {}).map(([k, v]) => [k, v.rows ?? 0]));
}

/** The graph with each tuned layer field at its largest value: the VRAM check's worst case. */
export function worstGraph(graph: Graph, tuned: Record<string, TuneSpec>): Graph {
  const nodes = graph.nodes.map((n) => {
    const rawLayer = (n as { layer?: Graph["nodes"][number]["layer"] | null }).layer;
    if (!rawLayer) return n;
    let layer = rawLayer;
    for (const [path, spec] of Object.entries(tuned)) {
      const prefix = paths.layer(n.id, "");
      if (!path.startsWith(prefix)) continue;
      const top = largest(spec);
      if (top !== null) layer = { ...layer, [path.slice(prefix.length)]: top };
    }
    return layer === n.layer ? n : { ...n, layer };
  });
  return nodes.some((n, i) => n !== graph.nodes[i]) ? { ...graph, nodes } : graph;
}

/** ``tuned`` without one field. */
function without(tuned: Record<string, TuneSpec>, path: string): Record<string, TuneSpec> {
  return Object.fromEntries(Object.entries(tuned).filter(([p]) => p !== path));
}

type Estimators = Record<string, { title: string; tasks: string[]; schema: RJSFSchema }>;

/** One estimator in SCR-09's list, with why it cannot be chosen here (null when it can). */
interface EstimatorOption { name: string; title: string; reason: string | null }
interface EstimatorChoices { fits: EstimatorOption[]; anyTable: EstimatorOption[]; elsewhere: EstimatorOption[] }

/** SCR-09's estimator list (addendum SCR-09v2-estimators_v1, approved 2026-11-22; ML-1.1,
 * DATA-5.5): every estimator, sorted into those for the split's task, those that ignore the
 * target, and those for the other task, which stay listed, disabled with their reason, rather
 * than hidden. With a study on, the ones that ignore the target are disabled too: a study scores
 * each fold against the target. Within a group the schema's order is kept. */
function estimatorChoices(estimators: Estimators, task: Task, studyOn: boolean): EstimatorChoices {
  const choices: EstimatorChoices = { fits: [], anyTable: [], elsewhere: [] };
  for (const [name, e] of Object.entries(estimators)) {
    const supervised = e.tasks.filter((t) => t === "classification" || t === "regression");
    if (supervised.length === 0) choices.anyTable.push({ name, title: e.title, reason: studyOn ? "not in a study" : null });
    else if (supervised.includes(task)) choices.fits.push({ name, title: e.title, reason: null });
    else choices.elsewhere.push({ name, title: e.title, reason: `${supervised.join(" or ")} only` });
  }
  return choices;
}

function estimatorGroups(choices: EstimatorChoices, task: Task): { label: string; options: EstimatorOption[] }[] {
  return [
    { label: `For ${task}`, options: choices.fits },
    { label: "Any table · ignores the target", options: choices.anyTable },
    { label: "Not for this split", options: choices.elsewhere },
  ].filter((g) => g.options.length > 0);
}

/** Names in mono, joined as "a", "a and b" or "a, b and c". */
function namesOf(names: string[], last: "and" | "or"): ReactNode[] {
  return names.flatMap((n, i) => [
    i === 0 ? "" : i === names.length - 1 ? ` ${last} ` : ", ",
    <span key={n} className="mono">{n}</span>,
  ]);
}

/** The line under the estimator select: what this split, or a study, rules out, and why. */
function RuledOut({ id, choices, task, dataset }: { id: string; choices: EstimatorChoices; task: Task; dataset: string | undefined }) {
  const noStudy = choices.anyTable.filter((o) => o.reason !== null).map((o) => o.name);
  const elsewhere = choices.elsewhere.map((o) => o.name);
  if (elsewhere.length === 0 && noStudy.length === 0) return null;
  const target = `${dataset ? `${dataset}'s` : "this split's"} target`;
  const one = elsewhere.length === 1;
  const linear = choices.fits.map((o) => o.name).filter((n) => n === "linear" || n === "ridge" || n === "lasso");
  return (
    <div className="est-out" id={id}>
      <Icon name="info" />
      <span>
        {elsewhere.length > 0 ? (
          <>
            Not for this split: {namesOf(elsewhere, "and")}, {task === "regression"
              ? <>which {one ? "is a classifier" : "are classifiers"}; {target} is a number.</>
              : <>which {one ? "predicts" : "predict"} a number; {target} is a class.</>}
            {task === "regression" && elsewhere.includes("logistic_regression") && linear.length > 0 ? <> For a linear model, use {namesOf(linear, "or")}.</> : null}
          </>
        ) : null}
        {elsewhere.length > 0 && noStudy.length > 0 ? " " : null}
        {noStudy.length > 0 ? <>Not in a study: {namesOf(noStudy, "and")}, which {noStudy.length === 1 ? "ignores" : "ignore"} the target a study scores against.</> : null}
      </span>
    </div>
  );
}

/** SCR-09: an image LoRA's setup for ?kind=lora or a LoRA job (M14), else a network's or a
 * classical model's. */
export function RunScreen() {
  const [params] = useSearchParams();
  const kind = params.get("kind");
  const fromJob = params.get("from");
  const job = useQuery({
    queryKey: ["jobs", fromJob],
    queryFn: () => call(() => api.GET("/api/v1/jobs/{job_id}", { params: { path: { job_id: fromJob ?? "" } } })),
    enabled: fromJob !== null && kind !== "finetune",
  });
  // Keyed by kind: changing between the fine-tune and the model from scratch starts a fresh form.
  if (kind === "finetune") return <FineTuneRunScreen />;
  if (kind === "seq2seq" || kind === "scratch" || (job.data && isSeq2SeqJob(job.data))) return <Seq2SeqRunScreen key={kind ?? "from"} />;
  if (params.get("kind") === "lora" || (job.data && isLoraJob(job.data))) return <LoraRunScreen />;
  if (fromJob && job.isPending) return <div className="scr09" aria-busy="true"><Skeleton width={320} height={22} /></div>;
  return <ModelRunScreen />;
}

function ModelRunScreen() {
  const navigate = useNavigate();
  const [params, setSearchParams] = useSearchParams();
  const fromJob = params.get("from");
  const fromStudy = params.get("study");
  const job = useQuery({
    queryKey: ["jobs", fromJob],
    queryFn: () => call(() => api.GET("/api/v1/jobs/{job_id}", { params: { path: { job_id: fromJob ?? "" } } })),
    enabled: fromJob !== null,
  });
  const study = useStudy(fromStudy ?? "");
  const bestConfig = useQuery({
    queryKey: ["studies", fromStudy, "best-config"],
    queryFn: () => call(() => api.GET("/api/v1/studies/{study_id}/best-config", { params: { path: { study_id: fromStudy ?? "" } } })) as Promise<{ config?: Values; classical?: { model: { estimator: string; params?: Values }; seed?: number } }>,
    enabled: fromStudy !== null,
  });
  const trainStage =
    job.data?.stages.find((s) => s.name === "train" || s.name === "train_classical") ??
    job.data?.stages[0];
  const classicalSeed = bestConfig.data?.classical ?? (job.data?.kind === "train" && trainStage?.name === "train_classical" ? (trainStage.config as { model: { estimator: string; params?: Values }; seed?: number }) : null);
  // Fine-tuning (RUN-1.10): ?init_from= names the parent; a run or study that fine-tuned keeps
  // its parent, head reset and freeze list.
  const initParam = params.get("init_from");
  const fromParent = useVersionDetail(initParam);
  const parentConfig: Values | null = fromParent.data?.config ?? null;
  const jobConfig: Values | null = bestConfig.data?.config ?? (classicalSeed ? null : (trainStage?.config ?? (initParam ? parentConfig : null)));
  const inherited = !initParam && typeof jobConfig?.init_from === "string" ? jobConfig.init_from : null;
  const inheritedParent = useVersionDetail(inherited);
  const parentId = initParam ?? inherited;
  const parent = (initParam ? fromParent.data : inheritedParent.data) ?? null;
  const [fineTuneEdit, setFineTune] = useState<boolean | null>(null);
  const fineTune = fineTuneEdit ?? parentId !== null;
  const [resetEdit, setReset] = useState<boolean | null>(null);
  const resetHead = resetEdit ?? (!initParam && jobConfig?.reset_head === true);
  const [freezeEdit, setFreeze] = useState<string[] | null>(null);
  const freeze = freezeEdit ?? (!initParam && Array.isArray(jobConfig?.freeze) ? (jobConfig.freeze as string[]) : []);
  const version = params.get("version") ?? (job.data ? inputVersion(job.data) : null) ?? study.data?.dataset_version ?? (initParam ? fromParent.data?.dataset_version_id ?? null : null) ?? null;
  const overrideBatch = params.get("batch_size");

  const schema = useStageSchema("train", true);
  const settings = useSettings();
  const system = useSystem();
  const versionInfo = useVersion(version ?? "", version !== null);
  const templates = useTemplates(null);
  const specSchema = useSpecSchema();
  const estimators = useQuery({
    queryKey: ["ml", "estimators"],
    queryFn: () => call(() => api.GET("/api/v1/ml/estimators/schema")) as Promise<Estimators>,
  });

  // The model: a reference model from the job, else the graph in the config, else the draft.
  const reference = typeof (jobConfig?.model as { name?: string } | undefined)?.name === "string" && (jobConfig?.model as { name: string }).name !== "graph"
    ? (jobConfig?.model as { name: string }).name
    : null;
  const graph: Graph | null = useMemo(() => {
    const fromConfig = (jobConfig?.model as { graph?: Graph } | undefined)?.graph;
    if (fromConfig) return fromConfig;
    if (reference) {
      const template = templates.data?.find((t) => t.name === REFERENCE_TEMPLATE[reference]);
      return template ? (template.spec as unknown as Graph) : null;
    }
    return version ? (loadDraft(version) ?? (loadDraftV2(version) as unknown as Graph | null)) : null;
  }, [jobConfig, reference, templates.data, version]);
  // The model kind arrives chosen (SCREENS.md v3): ?kind=, or the kind of the job or study it
  // starts from. Without one, the Train a model drawer opens (step 2 with a version).
  const kindParam = params.get("kind");
  const implicitKind: Mode | null = fromJob
    ? (job.data ? (classicalSeed ? "classical" : "network") : null)
    : fromStudy
      ? (bestConfig.data ? (bestConfig.data.classical ? "classical" : "network") : null)
      : initParam ? "network" : null;
  const kind: Mode | null = kindParam === "network" || kindParam === "classical" ? kindParam : implicitKind;
  const mode: Mode = kind ?? "network";
  const [choosing, setChoosing] = useState(kind === null && fromJob === null && fromStudy === null && initParam === null);
  const chooseButton = useRef<HTMLButtonElement>(null);
  function setMode(next: Mode | "lora" | "seq2seq" | "scratch") {
    const nextParams = new URLSearchParams(params);
    nextParams.set("kind", next);
    setSearchParams(nextParams, { replace: true });
  }
  // A classical run never passes through the builder (mockup SCR-09v2_v1, frame D).
  useCrumbs(
    mode === "classical"
      ? [{ label: "Models", to: "/models" }, { label: "New run" }]
      : initParam && fromParent.data
        ? [{ label: "Models", to: "/models" }, { label: fromParent.data.lineage_name, to: `/models/${fromParent.data.lineage_id}` }, { label: "Fine-tune" }]
        : [{ label: "Models", to: "/models" }, { label: "Build", to: "/models/build" }, { label: "New run" }],
  );

  // Initial training values: the schema's defaults, SCR-14's checkpoint interval, then the
  // job's or study's settings and ?batch_size=. State holds only the edits.
  const initial = useMemo(() => {
    if (!schema.data || (fromJob && !job.data) || (fromStudy && !bestConfig.data && !bestConfig.isError) || (initParam && !fromParent.data && !fromParent.isError)) return null;
    const defaults: Values = {};
    for (const [name, prop] of Object.entries((schema.data as RJSFSchema).properties ?? {})) {
      const value = typeof prop === "object" ? prop.default : undefined;
      if (!HIDDEN.has(name) && value !== undefined && value !== null) defaults[name] = value;
    }
    const training = settings.data?.sections.find((s) => s.name === "training")?.values as { checkpoint_interval_min?: number } | undefined;
    if (training?.checkpoint_interval_min) defaults.checkpoint_every_s = 60 * training.checkpoint_interval_min;
    const tplId = (graph as { template?: { id?: string } | null } | null)?.template?.id;
    if (tplId === "dit" || tplId === "unet") {
      defaults.batch_size = 16;
      defaults.learning_rate = 1e-4;
      defaults.precision = "bf16";
    } else if (tplId === "gan") {
      defaults.batch_size = 64;
      defaults.learning_rate = 2e-4;
    }
    const fromConfig = Object.fromEntries(Object.entries(jobConfig ?? {}).filter(([k]) => !HIDDEN.has(k)));
    const next = { ...defaults, ...fromConfig };
    const was: Record<string, unknown> = {};
    if (overrideBatch) {
      was.batch_size = next.batch_size;
      next.batch_size = Number(overrideBatch);
    }
    return { values: next, was };
  }, [schema.data, settings.data, graph, jobConfig, fromJob, job.data, fromStudy, bestConfig.data, bestConfig.isError, overrideBatch, initParam, fromParent.data, fromParent.isError]);
  const [edits, setValues] = useState<Values | null>(null);
  const values = edits ?? initial?.values ?? null;
  const [deviceChoice, setDevice] = useState<Device | null>(null);
  const device: Device = deviceChoice ?? (jobConfig?.device as Device | undefined) ?? "auto";
  const [changedEdit, setChanged] = useState<Record<string, unknown> | null>(null);
  const changed = changedEdit ?? initial?.was ?? {};
  const [serverErrors, setServerErrors] = useState<Record<string, string>>({});
  const [failure, setFailure] = useState<unknown>(null);
  const [starting, setStarting] = useState(false);

  // Classical: the estimator and its parameters, plus optional ML-1.6 continuation parent.
  const [estimatorChoice, setEstimator] = useState<string | null>(null);
  const [paramEdits, setParams] = useState<Values | null>(null);
  const [classicalSeedValue, setClassicalSeed] = useState<number | null>(null);
  const [classicalInitFrom, setClassicalInitFrom] = useState<string | null>(null);
  // Builder LoRA (M20, RUN-1.13): opt-in adapter deltas for builder networks > 1 M params.
  const [builderLora, setBuilderLora] = useState<BuilderLoraValue | null>(null);

  // Hybrid VLM (M19b, RUN-1.22): optional secondary text/knowledge split for image_caption.
  const isHybridTemplate =
    (graph as { template?: { id?: string; params?: Record<string, unknown> } | null } | null)
      ?.template?.id === "multimodal" &&
    (graph as { template?: { params?: Record<string, unknown> } | null } | null)?.template?.params
      ?.variant === "hybrid";
  const [hybridSecDataset, setHybridSecDataset] = useState<string>("");
  const [hybridSecVersionEdit, setHybridSecVersion] = useState<string | null>(null);
  const hybridSecVersion =
    hybridSecVersionEdit ??
    (typeof jobConfig?.secondary_dataset_version === "string"
      ? jobConfig.secondary_dataset_version
      : "");
  const [hybridModeEdit, setHybridMode] = useState<"scratch" | "pretrained" | null>(null);
  const hybridMode: "scratch" | "pretrained" =
    hybridModeEdit ??
    (jobConfig?.hybrid_mode === "pretrained" ? "pretrained" : "scratch");
  const [hybridMixEdit, setHybridMix] = useState<number | null>(null);
  const hybridMixRatio =
    hybridMixEdit ??
    (typeof jobConfig?.text_mix_ratio === "number" ? jobConfig.text_mix_ratio : 0.5);
  const showHybridCard = mode === "network" && versionInfo.data?.dtype === "image_caption";
  const hybridEnabled = showHybridCard && (isHybridTemplate || hybridSecVersion !== "" || hybridMode === "pretrained");

  // The study: tuned fields by marker path, the limits, and whether it is on.
  const [tuned, setTuned] = useState<Record<string, TuneSpec>>({});
  const [studyOn, setStudyOn] = useState(false);
  const [limits, setLimits] = useState<StudyLimits | null>(null);
  const [spaceProblems, setSpaceProblems] = useState<Map<string, string>>(new Map());
  const [adding, setAdding] = useState(false);
  // M21 (RUN-1.14, DATA-1.6): run locally or export a format-2 bundle for Kaggle/Colab.
  const [where, setWhere] = useState<"here" | "bundle">(
    params.get("where") === "bundle" ? "bundle" : "here",
  );
  const [targetProfile, setTargetProfile] = useState("t4_16gb");
  const [dataPackId, setDataPackId] = useState("");
  const [weightsPackId, setWeightsPackId] = useState("");

  const optimizer = optimizerOf(values ?? {});
  const validation = useValidate(version, graph ?? emptyGraph(), optimizer);
  const report = validation.data?.report ?? null;
  const ends = validation.data?.dataset ?? null;
  const task: Task = ends && ends.classes.length === 0 && ends.output_size === 1 ? "regression" : "classification";
  const objectives = OBJECTIVES[mode][task];
  const limitsNow: StudyLimits = limits ?? { n_trials: 20, minutes: 60, objective: Object.keys(objectives)[0] ?? "", pruning: true, seed: 0, cv_folds: 5 };
  const objective = limitsNow.objective in objectives ? limitsNow.objective : (Object.keys(objectives)[0] ?? "");

  // Every estimator is listed; those this split or a study cannot use are disabled with their
  // reason (addendum SCR-09v2-estimators_v1). One that ignores the target never starts a study,
  // so turning a study on cannot take the selected estimator out from under the form (E-017).
  const estChoices = estimatorChoices(estimators.data ?? {}, task, studyOn);
  const firstOpen = [...estChoices.fits, ...estChoices.anyTable].find((o) => o.reason === null)?.name ?? null;
  const estimator = estimatorChoice ?? classicalSeed?.model.estimator ?? (estimators.data?.random_forest ? "random_forest" : firstOpen);
  const ignoresTarget = mode === "classical" && estChoices.anyTable.some((o) => o.name === estimator);
  const ruledOut = estChoices.elsewhere.length > 0 || estChoices.anyTable.some((o) => o.reason !== null);
  const estimatorSchema = estimator ? estimators.data?.[estimator]?.schema : undefined;
  const paramValues: Values = paramEdits ?? (classicalSeed && classicalSeed.model.estimator === estimator ? (classicalSeed.model.params ?? {}) : {});

  // The worst case for the VRAM check: the widest layers and the largest batch in the space.
  const graphTuned = Object.keys(tuned).some((p) => p.startsWith("/config/model/"));
  const worst = useMemo(() => (graph && studyOn && graphTuned ? worstGraph(graph, tuned) : graph ?? emptyGraph()), [graph, studyOn, graphTuned, tuned]);
  const worstValidation = useValidate(studyOn && graphTuned ? version : null, worst, optimizer);
  const worstReport = studyOn && graphTuned ? worstValidation.data?.report ?? null : report;
  const batchSpec = studyOn ? tuned[paths.train("batch_size")] : undefined;
  const batch = typeof values?.batch_size === "number" ? values.batch_size : 128;
  const worstBatch = batchSpec ? largest(batchSpec) ?? batch : batch;
  const model = reference ? { name: reference } : { name: "graph", graph };
  const fineTuneFields = fineTune && parentId
    ? {
        init_from: parentId,
        reset_head: resetHead,
        ...(builderLora ? { lora: builderLora } : { freeze }),
      }
    : {};
  const ftValidation = useTrainValidate(
    mode === "network" && fineTune && parentId && version && values && (graph || reference) && parent?.weights_status === "present"
      ? { kind: "train", dataset_version: version, config: { ...values, model, device, ...fineTuneFields } }
      : null,
  );
  const ft = fineTune && parentId ? ftValidation.data ?? null : null;
  const ftBlocked = fineTune && (!parent || parent.weights_status !== "present" || !ft || ft.checks.some((c) => !c.ok) || ft.freeze_problems.length > 0);
  const candidates = useCandidates(model, mode === "network" && fineTune && (graph !== null || reference !== null));
  const classicalModelSpec = estimator ? { kind: "sklearn", estimator } : null;
  const classicalCandidates = useCandidates(classicalModelSpec, mode === "classical" && estimator !== null);
  const classicalValidation = useTrainValidate(
    mode === "classical" && classicalInitFrom && estimator && version
      ? {
          kind: "train",
          dataset_version: version,
          classical: {
            model: { kind: "sklearn", estimator, params: paramValues },
            seed: classicalSeedValue ?? classicalSeed?.seed ?? 0,
            init_from: classicalInitFrom,
          },
        }
      : null,
  );
  const classicalInfo = ((classicalValidation.data as { classical?: ClassicalContinuationInfo } | undefined)?.classical) ?? null;
  const parentInfo = useVersion(parent?.dataset_version_id ?? "", fineTune && Boolean(parent?.dataset_version_id));
  const datasets = useDatasets();
  const [ftDataset, setFtDataset] = useState<string | null>(null);
  const splitDataset = ftDataset ?? versionInfo.data?.dataset ?? parentInfo.data?.dataset;
  const datasetVersions = useVersions(fineTune ? splitDataset : undefined);
  const hybridDatasets = (datasets.data?.items ?? []).filter(
    (d) => d.modality === "text corpus" || d.modality === "instruction pairs",
  );
  const activeHybridDataset = hybridSecDataset || hybridDatasets[0]?.slug || "";
  const hybridVersions = useVersions(showHybridCard && activeHybridDataset ? activeHybridDataset : undefined);
  const hybridEligibleVersions = (hybridVersions.data?.items ?? []).filter(
    (v) =>
      (v.dtype === "text_corpus" && (v.stage === "train_tokenizer" || v.stage === "split")) ||
      (v.dtype === "instruction_pairs" && v.stage === "split"),
  );
  const parentModality = datasets.data?.items.find((d) => d.slug === parentInfo.data?.dataset)?.modality;
  const headText = report?.head ? `output, linear ${String(report.head.in_features)} → ${String(report.head.out_features)}` : reference ? "the last linear layer" : "the output layer";
  const memory = fineTune && ft?.memory ? ft.memory : worstReport?.memory;
  const check = memory && system.data?.vram_total_mb ? vramCheck(memory.total_bytes, memory.activation_bytes_per_sample, worstBatch, system.data.vram_total_mb) : null;
  const choices = batchSpec?.scale === "choices" ? (batchSpec.choices ?? []).filter((c): c is number => typeof c === "number").sort((a, b) => b - a) : [];
  const nextBatch = choices[1];
  const nextCheck = nextBatch !== undefined && memory && system.data?.vram_total_mb ? vramCheck(memory.total_bytes, memory.activation_bytes_per_sample, nextBatch, system.data.vram_total_mb) : null;
  const rows = trainRows(versionInfo.data?.counts);
  const steps = rows === null ? null : Math.ceil(rows / batch);
  const remoteActive = mode === "network" && !studyOn && where === "bundle";
  const debouncedValues = useDebounced(values, 250);
  const remoteProfiles = useRemoteProfiles(remoteActive);
  const dataPacks = useDataPacks(
    { kind: "data", dataset_version_id: version ?? undefined },
    remoteActive && version !== null,
  );
  const weightsPacks = useDataPacks(
    { kind: "weights", model_version_id: fineTune && parentId ? parentId : undefined },
    remoteActive && fineTune && parentId !== null,
  );
  const remoteEstimate = useRemoteEstimate(
    remoteActive && version && debouncedValues
      ? {
          family: "builder",
          kind: "train",
          target_profile: targetProfile,
          dataset_version: version,
          model_version_id: fineTune && parentId ? parentId : null,
          config: { ...debouncedValues, model, ...fineTuneFields },
        }
      : null,
    remoteActive && version !== null && debouncedValues !== null,
  );

  // Search space rows, in the order fields were tuned.
  const trainSchema = (schema.data?.properties ?? {}) as Record<string, RJSFSchema>;
  const layerFields: LayerField[] = useMemo(() => {
    if (!graph || !specSchema.data) return [];
    const types = new Map(layerTypes(specSchema.data.layer).map((t) => [t.type, t]));
    return graph.nodes.flatMap((n) => {
      const layer = (n as { layer?: Graph["nodes"][number]["layer"] | null }).layer;
      if (!layer) return [];
      const type = types.get(layer.type);
      if (!type) return [];
      return Object.entries((type.form.properties ?? {}) as Record<string, RJSFSchema>)
        .filter(([name, s]) => !type.inferred.includes(name) && isTunable(s) && s.type !== "boolean")
        .map(([field, s]) => ({ node: n.id, layer: layer.type, field, value: layer[field] ?? s.default, schema: s }));
    });
  }, [graph, specSchema.data]);
  const schemaOf = (path: string): RJSFSchema | undefined => {
    if (path.startsWith("/classical/model/params/")) return paramsForm(estimatorSchema).properties?.[path.split("/").pop() ?? ""] as RJSFSchema | undefined;
    const layer = layerFields.find((f) => paths.layer(f.node, f.field) === path);
    if (layer) return layer.schema;
    return trainSchema[path.split("/").pop() ?? ""];
  };
  const prefix = mode === "classical" ? "/classical/" : "/config/";
  const space: SpaceRow[] = Object.entries(tuned)
    .filter(([p]) => p.startsWith(prefix))
    .flatMap(([path, spec]) => {
      const s = schemaOf(path);
      return s ? [{ path, schema: s, spec, inline: path.startsWith("/config/model/") }] : [];
    });
  const markers: Marker[] = space.map((r) => toMarker(r.path, r.schema, r.spec));

  function toggle(path: string, s: RJSFSchema, value: unknown) {
    setSpaceProblems(new Map());
    if (tuned[path]) {
      setTuned(without(tuned, path));
      return;
    }
    setTuned({ ...tuned, [path]: startSpec(s, value) });
    setStudyOn(true);
  }

  function decor(pathOf: (name: string) => string, tunable: (name: string) => boolean, current: Values): FieldDecor {
    return {
      label: (name, s) => (studyOn || tunable(name) ? (tunable(name) && isTunable(s) ? <TuneButton name={name} on={Boolean(tuned[pathOf(name)])} onToggle={() => { toggle(pathOf(name), s, current[name]); }} /> : null) : null),
      replace: (name, s) => {
        const spec = tuned[pathOf(name)];
        return spec ? <TuneEditor name={name} schema={s} spec={spec} onChange={(next) => { setTuned({ ...tuned, [pathOf(name)]: next }); }} /> : null;
      },
      helper: (name, s) => {
        const spec = tuned[pathOf(name)];
        if (spec) return tuneHelper(s, spec, spaceProblems.get(pathOf(name)));
        if (fineTune && !studyOn && name === "learning_rate") return "Fine-tuning often uses a smaller rate, e.g. 10× lower.";
        if (fineTune && !studyOn && name === "optimizer") return "Starts fresh: the parent's state is not loaded.";
        return studyOn && tunable(name) ? null : studyOn ? "The same for every trial." : null;
      },
      className: (name) => (tuned[pathOf(name)] ? "tuned" : null),
      key: JSON.stringify([studyOn, tuned, [...spaceProblems], fineTune]),
    };
  }

  async function start() {
    if (!version) return;
    if (studyOn && space.some((r) => specProblem(r.schema, r.spec) !== null)) {
      // Frame C: the button stays enabled; a refused marker is shown where it is, and focus
      // moves to the first one.
      document.querySelector<HTMLElement>(".scr09 .field.tuned:has(small .bad) input, .scr09 tr.bad input, .scr09 tr.bad button")?.focus();
      return;
    }
    setStarting(true);
    setServerErrors({});
    setSpaceProblems(new Map());
    setFailure(null);
    const cleanValues = Object.fromEntries(
      Object.entries(values ?? {}).filter(([, v]) => v !== undefined && v !== ""),
    );
    const hybridFields = hybridEnabled
      ? {
          ...(hybridSecVersion ? { secondary_dataset_version: hybridSecVersion } : {}),
          text_mix_ratio: hybridMixRatio,
          hybrid_mode: hybridMode,
        }
      : {};
    if (remoteActive) {
      try {
        const created = (await call(() =>
          api.POST("/api/v1/bundles", {
            body: {
              dataset_version: version,
              kind: "train",
              family: "builder",
              target_profile: targetProfile,
              config: { ...cleanValues, model, ...fineTuneFields, ...hybridFields },
              ...(fineTune && parentId ? { model_version_id: parentId } : {}),
              ...(dataPackId ? { data_pack_id: dataPackId } : {}),
              ...(weightsPackId ? { weights_pack_id: weightsPackId } : {}),
            } as never,
          }),
        )) as { id: string };
        void navigate(`/jobs/${created.id}`);
      } catch (error) {
        setStarting(false);
        setFailure(error);
      }
      return;
    }
    const base = mode === "classical"
      ? {
          classical: {
            model: { kind: "sklearn", estimator, params: paramValues },
            seed: classicalSeedValue ?? classicalSeed?.seed ?? 0,
            ...(classicalInitFrom ? { init_from: classicalInitFrom } : {}),
          },
        }
      : { config: { ...cleanValues, model, device, ...fineTuneFields, ...hybridFields } };
    const body = studyOn && markers.length
      ? { kind: "hpo_study", dataset_version: version, ...base, space: markers, objective, n_trials: limitsNow.n_trials, timeout_s: Math.round(limitsNow.minutes * 60), pruning: limitsNow.pruning, seed: limitsNow.seed, ...(mode === "classical" ? { cv_folds: limitsNow.cv_folds } : {}) }
      : { kind: "train", dataset_version: version, ...base };
    try {
      const created = (await call(() => api.POST("/api/v1/jobs", { body: body as never }))) as { id: string; stages?: { config?: { study_id?: string } }[] };
      const studyId = created.stages?.[0]?.config?.study_id;
      void navigate(studyId ? `/studies/${studyId}` : `/jobs/${created.id}`);
    } catch (error) {
      setStarting(false);
      if (error instanceof ApiError) {
        const fields: Record<string, string> = {};
        for (const e of error.problem.errors) {
          const cfgIdx = e.loc.findIndex((seg) => seg === "config" || seg === "classical");
          const at = cfgIdx >= 0 ? e.loc[cfgIdx + 1] : e.loc[1];
          if (cfgIdx >= 0 && typeof at === "string" && at !== "model") fields[at] = e.msg;
        }
        const rowErrors = spaceErrors(error.problem.errors);
        setSpaceProblems(new Map([...rowErrors].flatMap(([i, msg]) => (markers[i] ? [[markers[i].path, msg] as [string, string]] : []))));
        setServerErrors(fields);
        if (Object.keys(fields).length === 0 && rowErrors.size === 0) setFailure(error);
        document.querySelector<HTMLElement>(".scr09 .bad, .scr09 [aria-invalid=true]")?.focus();
      } else setFailure(error);
    }
  }

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) void start();
    };
    window.addEventListener("keydown", onKey);
    return () => { window.removeEventListener("keydown", onKey); };
  });

  // Opened by Change… (or with no kind): what choosing Classical would leave behind.
  const leftBehind = mode === "network" && (graph || reference)
    ? (fromJob ? { what: fromJob, draft: false } : fromStudy ? { what: fromStudy, draft: false } : { what: "the builder", draft: true })
    : null;
  const drawer = (
    <TrainDrawer
      open={choosing}
      onOpenChange={setChoosing}
      version={version}
      change={{ current: kind, leftBehind, onPick: (k) => { if (k !== "finetune") setMode(k); } }}
      returnFocus={() => chooseButton.current}
    />
  );

  const loadingFrom = (fromJob !== null && job.isLoading) || (fromStudy !== null && bestConfig.isLoading) || (initParam !== null && fromParent.isLoading);
  if (!loadingFrom && (kind === null || (mode === "network" && !graph && !reference))) {
    return (
      <div className="scr09">
        <div className="phead"><h1>New training run</h1></div>
        <EmptyState icon="branch" title="Choose what to train first."
          action={
            <span style={{ display: "flex", gap: "var(--sp-2)" }}>
              <Button ref={chooseButton} variant="primary" size="sm" onClick={() => { setChoosing(true); }}>Choose…</Button>
              {kind === "network" ? <Button size="sm" onClick={() => { void navigate(`/models/build${version ? `?version=${version}` : ""}`); }}>Open the builder</Button> : null}
            </span>
          }>
          Pick a split and the kind of model it allows.
        </EmptyState>
        {drawer}
      </div>
    );
  }
  if (schema.isError || job.isError || bestConfig.isError || fromParent.isError) {
    return <div className="scr09"><ErrorState error={schema.error ?? job.error ?? bestConfig.error ?? fromParent.error} title="The run setup could not be loaded" onRetry={() => { void schema.refetch(); void job.refetch(); void bestConfig.refetch(); void fromParent.refetch(); }} /></div>;
  }

  const counts = splitRows(versionInfo.data?.counts);
  const problems = mode === "network" ? report?.problems ?? [] : [];
  const pct = (n: number): CSSProperties => ({ width: check ? `${String(Math.min(100, (100 * n) / check.card))}%` : "0%" });
  const isStudy = studyOn && markers.length > 0;
  const epochs = typeof values?.epochs === "number" ? values.epochs : null;
  const startWord = isStudy ? "Start study" : "Start run";

  // The chosen kind as a tag, with Change… back to the drawer's step 2 (v1's switch is gone).
  const modeSwitch = (
    <>
      <span className="kindtag" aria-label={`Model kind: ${mode === "classical" ? "Classical" : "Network"}`}><Icon name={mode === "classical" ? "sliders" : "branch"} />{mode === "classical" ? "Classical" : "Network"}</span>
      <Button ref={chooseButton} size="sm" variant="ghost" onClick={() => { setChoosing(true); }}>Change…</Button>
    </>
  );

  return (
    <div className="scr09">
      <div className="phead"><h1>{isStudy ? "New study" : "New training run"}</h1>{fineTune && parentId ? <Badge>fine-tuning {parentId}</Badge> : null}<span className="sub">{isStudy ? "Many runs of one model, each with tuned fields drawn by TPE; the best is registered and tested once (HPO-1.4)" : "One run of a model on a split; it registers a version when it completes (REG-1.1)"}</span></div>
      {fromJob && job.data ? (
        <div className="callout info">
          <Icon name="info" />
          <span>
            Prefilled from <span className="mono">{fromJob}</span>
            {overrideBatch ? <>, which ran out of GPU memory at batch {text(changed.batch_size)}: <b>batch_size</b> is set to <b>{overrideBatch}</b>, everything else as in that run.</> : <>: the same model and settings.</>}
          </span>
        </div>
      ) : null}
      {fromStudy && study.data ? (
        <div className="callout info"><Icon name="info" /><span>Prefilled with the best configuration of <span className="mono">{fromStudy}</span>{study.data.best ? <> (trial {String(study.data.best.trial)}, {study.data.objective} {study.data.best.value?.toFixed(3) ?? "–"})</> : null}.</span></div>
      ) : null}
      <div className="runcols">
        <div className="cards">
          <section className="card">
            <header><h2>Model</h2><span className="req">{mode === "classical" ? "ML-1.1 · ML-1.4" : "BUILD-1.5"}</span>{modeSwitch}<span className="spacer" />
              {mode === "network" && !reference && !fineTune ? <Button size="sm" variant="ghost" onClick={() => { void navigate(`/models/build?version=${version ?? ""}`); }}><Icon name="branch" />Edit in builder</Button> : null}</header>
            <div className="b">
              {mode === "network" ? (
                <>
                  <div className="facts">
                    <span><b>{reference ?? graph?.label ?? "—"}</b> {fineTune && parentId ? <Badge>the parent's architecture</Badge> : reference ? <Badge>reference model</Badge> : <Badge>from the builder</Badge>}</span>
                    {report?.family ? <span>{report.family}</span> : null}
                    <span><b>{count(report?.total_parameters)}</b> parameters</span>
                    {report?.memory ? <span><b>{bytes(report.memory.total_bytes)}</b> with {optimizer === "adam" ? "Adam" : "SGD"}</span> : null}
                    {validation.data ? (problems.length === 0 ? <span className="pill completed"><Icon name="check" />No problems</span> : <span className="pill failed"><Icon name="alert" />{String(problems.length)} problems</span>) : <Skeleton width={90} />}
                  </div>
                  {fineTune && parentId ? <span>The layers are fixed by the parent's weights; only the head can be reset (Start from).</span> : null}
                  {problems.length ? (
                    <div className="callout err" role="alert">
                      <Icon name="alert" />
                      <span><span className="mono">{problems[0]?.code}</span> · {problems[0]?.message}</span>
                    </div>
                  ) : null}
                </>
              ) : (
                <>
                  <div className="facts">
                    <label className="sr-only" htmlFor="estimator">Estimator</label>
                    <select id="estimator" className="select mono est-select" value={estimator ?? ""} aria-describedby={ruledOut ? "estimator-ruled-out" : undefined} onChange={(e) => { setEstimator(e.target.value); setParams({}); setTuned(Object.fromEntries(Object.entries(tuned).filter(([p]) => !p.startsWith("/classical/")))); }}>
                      {estimatorGroups(estChoices, task).map((g) => (
                        <optgroup key={g.label} label={g.label}>
                          {g.options.map((o) => <option key={o.name} value={o.name} disabled={o.reason !== null}>{`${o.name} · ${o.title}${o.reason ? ` — ${o.reason}` : ""}`}</option>)}
                        </optgroup>
                      ))}
                    </select>
                    <span>{estimator ? estimators.data?.[estimator]?.title : null}, after imputing, scaling and one-hot encoding fitted on the train split (ML-1.3).</span>
                  </div>
                  {ruledOut ? <RuledOut id="estimator-ruled-out" choices={estChoices} task={task} dataset={versionInfo.data?.dataset} /> : null}
                  {estimatorSchema ? (
                    <div className="fgrid">
                      <SchemaForm
                        schema={paramsForm(estimatorSchema)}
                        values={paramValues}
                        serverErrors={serverErrors}
                        onChange={(next) => { setParams({ ...paramValues, ...next }); }}
                        decor={decor(paths.param, () => !ignoresTarget, paramValues)}
                      />
                    </div>
                  ) : <Skeleton width={480} height={40} />}
                  <div className="field small">
                    <label htmlFor="classical-seed"><span className="mono">random_state</span><span className="type">int</span></label>
                    <input id="classical-seed" className="input mono" inputMode="numeric" value={String(classicalSeedValue ?? classicalSeed?.seed ?? 0)} onChange={(e) => { setClassicalSeed(Number(e.target.value) || 0); }} />
                    <small>{isStudy ? "The same for every trial." : "Where the estimator takes one."}</small>
                  </div>
                </>
              )}
            </div>
          </section>
          <section className="card">
            <header><h2>Data</h2><span className="req">BUILD-1.3</span></header>
            <div className="b">
              <div className="facts">
                {fineTune && parentId && mode === "network" ? (
                  <>
                    <label className="sr-only" htmlFor="ft-dataset">Dataset</label>
                    <select id="ft-dataset" className="select mono" value={splitDataset ?? ""} onChange={(e) => { setFtDataset(e.target.value); }}>
                      {(datasets.data?.items ?? []).filter((d) => !parentModality || d.modality === parentModality).map((d) => <option key={d.slug} value={d.slug}>{d.slug}</option>)}
                    </select>
                    <label className="sr-only" htmlFor="ft-version">Version</label>
                    <select id="ft-version" className="select mono" value={version ?? ""} onChange={(e) => { const next = new URLSearchParams(params); next.set("version", e.target.value); setSearchParams(next, { replace: true }); }}>
                      {version && !(datasetVersions.data?.items ?? []).some((v) => v.version_id === version) ? <option value={version}>{version}</option> : null}
                      {(datasetVersions.data?.items ?? []).filter((v) => trainable(v) && (!parentInfo.data?.dtype || v.dtype === parentInfo.data.dtype)).map((v) => <option key={v.version_id} value={v.version_id}>{v.version_id} · {v.stage}</option>)}
                    </select>
                  </>
                ) : <span className="mono" style={{ color: "var(--text-primary)" }}>{versionInfo.data?.dataset ?? "—"} · {version ?? "—"}</span>}
                {Object.entries(counts).map(([k, v]) => <span key={k}>{k} <b>{count(v)}</b></span>)}
                {ends ? <Badge tone="info">{task}</Badge> : null}
                {ends?.input_text ? <span>{task === "classification" ? `${String(ends.output_size ?? "?")} classes · ` : ""}{ends.input_text}</span> : null}
              </div>
              {fineTune && parentId && parentInfo.data?.dtype ? <span style={{ color: "var(--text-muted)" }}>Splits of {parentInfo.data.dtype.replace("_", " ")} only, the parent's type.</span> : null}
            </div>
          </section>
          {showHybridCard ? (
            <section className="card" aria-label="Hybrid VLM (Text + Image)">
              <header>
                <h2>Hybrid VLM (Text + Image)</h2>
                <span className="req">RUN-1.22</span>
                <Badge tone="info">{isHybridTemplate ? "Hybrid template" : "Optional"}</Badge>
              </header>
              <div className="b" style={{ display: "grid", gap: "var(--sp-3)" }}>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "var(--sp-2)" }}>
                  <label style={{ display: "grid", gap: "var(--sp-1)" }}>
                    <span className="sub">Secondary text/knowledge dataset</span>
                    <select
                      aria-label="Secondary text dataset"
                      className="select mono"
                      value={activeHybridDataset}
                      onChange={(e) => { setHybridSecDataset(e.target.value); setHybridSecVersion(""); }}
                    >
                      {hybridDatasets.length === 0 ? (
                        <option value="">No text_corpus or instruction_pairs datasets</option>
                      ) : (
                        hybridDatasets.map((d) => (
                          <option key={d.slug} value={d.slug}>{d.slug} ({d.modality})</option>
                        ))
                      )}
                    </select>
                  </label>
                  <label style={{ display: "grid", gap: "var(--sp-1)" }}>
                    <span className="sub">Secondary split (train_tokenizer or instruction_pairs)</span>
                    <select
                      aria-label="Secondary text split"
                      className="select mono"
                      value={hybridSecVersion}
                      onChange={(e) => { setHybridSecVersion(e.target.value); }}
                    >
                      <option value="">
                        {isHybridTemplate ? "Captions only (standalone hybrid)" : "None (standard image-only multimodal)"}
                      </option>
                      {hybridEligibleVersions.map((v) => (
                        <option key={v.version_id} value={v.version_id}>
                          {v.version_id} · {v.stage} ({v.dtype})
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                {hybridEnabled ? (
                  <>
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "var(--sp-2)" }}>
                      <label style={{ display: "grid", gap: "var(--sp-1)" }}>
                        <span className="sub">Hybrid VLM mode</span>
                        <select
                          aria-label="Hybrid VLM mode"
                          className="select"
                          value={hybridMode}
                          onChange={(e) => {
                            setHybridMode(e.target.value === "pretrained" ? "pretrained" : "scratch");
                          }}
                        >
                          <option value="scratch">Mode A — From-scratch Hybrid VLM (ViT + MLP + Decoder)</option>
                          <option value="pretrained">Mode B — Pretrained CLIP-B/32 + Qwen3-1.7B QLoRA</option>
                        </select>
                      </label>
                      <label style={{ display: "grid", gap: "var(--sp-1)" }}>
                        <span className="sub">
                          Text mix ratio: <strong className="mono">{Math.round(hybridMixRatio * 100)}%</strong> text /{" "}
                          <strong className="mono">{Math.round((1 - hybridMixRatio) * 100)}%</strong> vision
                        </span>
                        <input
                          type="range"
                          aria-label="Text mix ratio"
                          min={0}
                          max={0.9}
                          step={0.05}
                          value={hybridMixRatio}
                          onChange={(e) => { setHybridMix(Number(e.target.value)); }}
                        />
                      </label>
                    </div>
                    <div className="callout info">
                      <Icon name="info" />
                      <span>
                        Forgetting guard active: validates <b>val_text_bpb</b> and <b>val_vision_loss</b> every epoch
                        {hybridSecVersion ? <> using <span className="mono">{hybridSecVersion}</span></> : null}.
                      </span>
                    </div>
                  </>
                ) : null}
              </div>
            </section>
          ) : null}
          {mode === "network" ? (
            <section className="card">
              <header><h2>Training</h2><span className="req">BUILD-1.2 · UI-2.3{studyOn ? " · HPO-1.1" : ""}</span><span className="spacer" />{studyOn ? <span className="note">{String(space.filter((r) => !r.inline).length)} fields tuned</span> : initParam && fromParent.data?.job_id ? <span className="note">prefilled from the parent's run, <span className="mono">{fromParent.data.job_id}</span></span> : <span className="note">form from <span className="mono">GET /config/schemas/train</span></span>}</header>
              <div className="b">
                {schema.data && values ? (
                  <div className="fgrid">
                    <SchemaForm
                      schema={trainForm(schema.data, values.optimizer)}
                      values={values}
                      serverErrors={serverErrors}
                      onChange={(next) => { setValues({ ...values, ...next }); }}
                      decor={decor(paths.train, (name) => NETWORK_TUNABLE.has(name), values)}
                    />
                  </div>
                ) : (
                  <Skeleton width={480} height={40} />
                )}
                {Object.keys(changed).length ? (
                  <span className="note">
                    <Badge tone="info">changed</Badge> batch_size was {text(changed.batch_size)} in <span className="mono">{fromJob}</span>{" "}
                    <Button size="sm" variant="ghost" onClick={() => { setValues({ ...values, batch_size: changed.batch_size }); setChanged({}); }}><Icon name="refresh" />Back to {text(changed.batch_size)}</Button>
                  </span>
                ) : null}
              </div>
            </section>
          ) : null}
          {mode === "network" ? (
            <>
              <StartFromCard
                fineTune={fineTune}
                onMode={(on) => { setFineTune(on); if (!on) setBuilderLora(null); }}
                parent={fineTune ? parent : null}
                candidates={candidates.items}
                candidatesLoading={candidates.loading}
                onPick={(id) => { const next = new URLSearchParams(params); next.set("init_from", id); next.delete("from"); next.delete("study"); setSearchParams(next, { replace: true }); setValues(null); setFineTune(true); setReset(null); setFreeze(null); setBuilderLora(null); }}
                resetHead={resetHead}
                onReset={(on) => { setReset(on); if (on) setFreeze(freeze.filter((f) => f !== "head")); }}
                validation={ft}
                validating={ftValidation.isFetching}
                headText={headText}
                isStudy={isStudy}
                classical={false}
                serverError={serverErrors.init_from}
                version={version}
                builderLora={builderLora}
                onBuilderLora={(next) => { setBuilderLora(next); if (next) setFreeze([]); }}
                totalParams={report?.total_parameters ?? 0}
              />
              {fineTune && !builderLora && parent && parent.weights_status === "present" ? (
                <FreezeCard report={report} graph={graph} freeze={freeze} onChange={setFreeze} resetHead={resetHead} problems={ft?.freeze_problems ?? []} reference={reference} />
              ) : null}
              {!studyOn ? (
                <section className="card" aria-label="Where to train">
                  <header>
                    <h2>Where to train</h2>
                    <span className="req">RUN-1.14 · DATA-1.6</span>
                  </header>
                  <div className="b" style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
                    <div style={{ display: "flex", gap: "var(--sp-3)", alignItems: "center", flexWrap: "wrap" }}>
                      <span className="group-btns" role="group" aria-label="Where to train">
                        <Button size="sm" aria-pressed={where === "here"} onClick={() => { setWhere("here"); }}>
                          Here on this laptop
                        </Button>
                        <Button size="sm" aria-pressed={where === "bundle"} onClick={() => { setWhere("bundle"); }}>
                          Remote bundle (Kaggle / Colab)
                        </Button>
                      </span>
                      <span className="note2">
                        {where === "bundle"
                          ? "Exports a self-contained format-2 bundle + Colab notebook with Stratal's byte-identical runner code."
                          : "Trains locally on this laptop's CPU or GPU worker."}
                      </span>
                    </div>
                    {where === "bundle" ? (
                      <>
                        <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: "var(--sp-3)" }}>
                          <div className="field">
                            <label htmlFor="run-rem-profile">Remote GPU profile</label>
                            <select
                              id="run-rem-profile"
                              className="select"
                              value={targetProfile}
                              onChange={(e) => { setTargetProfile(e.target.value); }}
                            >
                              {(remoteProfiles.data?.items ?? [
                                { id: "t4_16gb", display: "Kaggle / Colab T4 (16 GB)", safe_cap_mb: 13056, recommended_precision: "fp16" },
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
                            <label htmlFor="run-rem-datapack">Data transfer</label>
                            <select
                              id="run-rem-datapack"
                              className="select"
                              value={dataPackId}
                              onChange={(e) => { setDataPackId(e.target.value); }}
                            >
                              <option value="">Inline in bundle (all-in-one zip)</option>
                              {(dataPacks.data?.items ?? []).map((p) => (
                                <option key={p.id} value={p.id}>
                                  Data Pack {p.id} ({bytes(p.pack_bytes)})
                                </option>
                              ))}
                            </select>
                          </div>
                        </div>
                        {(weightsPacks.data?.items ?? []).length > 0 ? (
                          <div className="field">
                            <label htmlFor="run-rem-weightspack">Weights pack (optional)</label>
                            <select
                              id="run-rem-weightspack"
                              className="select"
                              value={weightsPackId}
                              onChange={(e) => { setWeightsPackId(e.target.value); }}
                            >
                              <option value="">Inline parent weights in bundle</option>
                              {(weightsPacks.data?.items ?? []).map((p) => (
                                <option key={p.id} value={p.id}>
                                  Weights Pack {p.id} ({bytes(p.pack_bytes)})
                                </option>
                              ))}
                            </select>
                          </div>
                        ) : null}
                      </>
                    ) : null}
                  </div>
                </section>
              ) : null}
              {!remoteActive ? (
                <section className="card">
                  <header><h2>Device</h2><span className="req">RUN-1.9</span></header>
                  <div className="b">
                    <div style={{ display: "flex", gap: "var(--sp-3)", alignItems: "center" }}>
                      <span className="group-btns" role="group" aria-label="Device">
                        {(["auto", "gpu", "cpu"] as const).map((d) => (
                          <Button key={d} size="sm" aria-pressed={device === d} onClick={() => { setDevice(d); }}>{d === "auto" ? "Auto" : d.toUpperCase()}</Button>
                        ))}
                      </span>
                      <span>{device === "auto" ? "Under 1 M parameters, Auto times 20 steps on each device and trains on the faster; larger models use the GPU." : device === "gpu" ? "Trains on the GPU queue." : "Trains on the CPU worker."}</span>
                    </div>
                  </div>
                </section>
              ) : null}
            </>
          ) : (
            <StartFromCard
              fineTune={false}
              onMode={() => { /* handled by classicalInitFrom */ }}
              parent={null}
              candidates={classicalCandidates.items}
              candidatesLoading={classicalCandidates.loading}
              onPick={() => { /* handled by classicalInitFrom */ }}
              resetHead={false}
              onReset={() => { /* not used */ }}
              validation={null}
              validating={classicalValidation.isFetching}
              headText=""
              isStudy={isStudy}
              classical
              serverError={serverErrors.init_from}
              version={version}
              classicalInitFrom={classicalInitFrom}
              onClassicalInitFrom={setClassicalInitFrom}
              classicalInfo={classicalInfo}
            />
          )}
          {studyOn ? (
            <StudyCard
              classical={mode === "classical"}
              rows={space}
              errors={spaceProblems}
              limits={{ ...limitsNow, objective }}
              objectives={objectives}
              onLimits={setLimits}
              onRow={(path, spec) => { setTuned({ ...tuned, [path]: spec }); }}
              onRemove={(path) => { setTuned(without(tuned, path)); document.querySelector<HTMLElement>(`[aria-label="Tune ${fieldName(path)}"]`)?.focus(); }}
              onAdd={mode === "network" && graph && !reference ? () => { setAdding(true); } : null}
              addable={layerFields.length > 0}
              onOff={() => { setStudyOn(false); setTuned({}); }}
              fixedStart={fineTune && parentId ? `${parentId}${resetHead ? " · head reset" : ""}${freeze.length ? ` · ${String(freeze.length)} layers frozen` : ""}` : null}
            />
          ) : (
            <section className="card collapsed">
              <header><Icon name="sliders" /><h2>Tune with a study</h2><span className="req">HPO-1.1</span><span className="spacer" />
                {ignoresTarget ? <span className="est-why" id="study-why">A study scores each fold against the target, and <span className="mono">{estimator}</span> ignores it. Choose a supervised estimator to tune.</span> : null}
                <Button
                  size="sm"
                  aria-disabled={ignoresTarget || undefined}
                  className={ignoresTarget ? "is-disabled" : undefined}
                  aria-describedby={ignoresTarget ? "study-why" : undefined}
                  onClick={() => { if (!ignoresTarget) setStudyOn(true); }}
                >Turn on</Button></header>
            </section>
          )}
          {adding ? (
            <AddParameter
              fields={layerFields.filter((f) => !tuned[paths.layer(f.node, f.field)])}
              onClose={() => { setAdding(false); }}
              onPick={(f) => { setTuned({ ...tuned, [paths.layer(f.node, f.field)]: startSpec(f.schema, f.value) }); setAdding(false); }}
            />
          ) : null}
        </div>
        <aside className="card check" aria-label={mode === "network" ? "VRAM check" : "Where it runs"}>
          {mode === "network" ? (
            <>
              <header>
                <h2>{remoteActive ? "Remote VRAM check" : "VRAM check"}</h2>
                <span className="req">{remoteActive ? "RUN-1.14" : "NFR-1"}</span>
                {fineTune && ft ? <Badge>trainable only</Badge> : null}
                {isStudy ? <span className="note">worst case in the space</span> : null}
              </header>
              <div className="b">
                {remoteActive ? (
                  remoteEstimate.data ? (
                    (() => {
                      const est = remoteEstimate.data;
                      const prof = (remoteProfiles.data?.items ?? []).find((p) => p.id === est.profile_id);
                      const cardMb = prof?.total_vram_mb ?? Math.round(est.safe_cap_mb / 0.85);
                      return (
                        <>
                          <div className="vram">
                            <div className="vbar" aria-hidden="true">
                              <i
                                className="fix"
                                style={{
                                  width: `${String(Math.min(100, (100 * est.vram_mb) / Math.max(1, cardMb)))}%`,
                                }}
                              />
                              <span
                                className="cap"
                                style={{
                                  left: `${String((100 * est.safe_cap_mb) / Math.max(1, cardMb))}%`,
                                }}
                              />
                            </div>
                            <div className="vscale">
                              <span>0</span>
                              <span style={{ marginLeft: "auto", marginRight: "9%" }}>
                                cap {gb(est.safe_cap_mb)} GB
                              </span>
                              <span>{gb(cardMb)} GB</span>
                            </div>
                          </div>
                          <div className="kv2">
                            <span>Target GPU</span><span>{est.profile_display}</span>
                            <span>Precision</span><span className="mono">{est.runtime_precision}</span>
                            <span className="tot">Estimated peak</span>
                            <span className="tot">{gb(est.vram_mb)} GB</span>
                          </div>
                          {est.fits_remote ? (
                            <div className="callout ok" role="status">
                              <Icon name="check" />
                              <span>
                                Fits {est.profile_display} ({gb(est.vram_mb)} GB / {gb(est.safe_cap_mb)} GB cap).
                              </span>
                            </div>
                          ) : (
                            <div className="callout err" role="alert">
                              <Icon name="alert" />
                              <span>
                                <b>Exceeds {est.profile_display} safe cap ({gb(est.safe_cap_mb)} GB).</b>{" "}
                                {est.incompatibility_reason ?? est.suggestions.join(" · ")}
                              </span>
                            </div>
                          )}
                        </>
                      );
                    })()
                  ) : remoteEstimate.isError ? (
                    <ErrorState error={remoteEstimate.error} title="Remote VRAM estimate failed" />
                  ) : (
                    <Skeleton width={300} height={60} />
                  )
                ) : check ? (
                  <>
                    <div className="vram">
                      <div className="vbar" aria-hidden="true">
                        <i className="fix" style={pct(check.fixed)} />
                        <i className="act" style={pct(check.activations)} />
                        <i className="ctx" style={pct(check.context)} />
                        <span className="cap" style={{ left: `${String((100 * check.cap) / check.card)}%` }} />
                      </div>
                      <div className="vscale"><span>0</span><span style={{ marginLeft: "auto", marginRight: "9%" }}>cap {bytes(check.cap)}</span><span>{bytes(check.card)}</span></div>
                    </div>
                    <div className="kv2">
                      {fineTune && ft?.memory ? (
                        <>
                          <span>Weights, all layers</span><span>{bytes(ft.memory.weights_bytes)}</span>
                          <span>Gradients and {optimizer === "adam" ? "Adam" : "SGD"}, {count(ft.trainable_parameters)} trainable</span><span>{bytes(ft.memory.gradients_bytes + ft.memory.optimizer_bytes)}</span>
                        </>
                      ) : <><span>Weights, gradients, optimizer</span><span>{bytes(check.fixed)}</span></>}
                      <span>Activations × {String(worstBatch)}{batchSpec ? " (largest batch)" : " (estimate)"}</span><span>{bytes(check.activations)}</span>
                      <span>CUDA context</span><span>{bytes(check.context)}</span>
                      <span className="tot">{isStudy ? "Worst case" : "Total"}</span><span className="tot">{bytes(check.total)}</span>
                      {nextCheck && nextBatch !== undefined ? (<><span>Next largest, batch {String(nextBatch)}</span><span>{bytes(nextCheck.total)}</span></>) : null}
                    </div>
                    {check.fits ? (
                      <div className="callout ok" role="status"><Icon name="check" /><span>{isStudy ? "Every configuration in the space fits under the cap." : "Fits under the cap."}</span></div>
                    ) : isStudy ? (
                      <>
                        <div className="callout warn" role="status">
                          <Icon name="alert" />
                          <span><b>{batchSpec ? `Batch ${String(worstBatch)}` : "The widest configuration"} is over the {bytes(check.cap)} cap by the estimate.</b> Trials that draw it fail as <span className="mono">over_vram</span> without training, and count towards the {String(limitsNow.n_trials)}.{nextCheck?.fits ? " Every other value fits." : ""}</span>
                        </div>
                        {batchSpec?.scale === "choices" && choices.length > 2 ? (
                          <Button size="sm" variant="primary" onClick={() => { setTuned({ ...tuned, [paths.train("batch_size")]: { ...batchSpec, choices: (batchSpec.choices ?? []).filter((c) => c !== worstBatch) } }); }}>Drop {String(worstBatch)} from batch_size</Button>
                        ) : null}
                      </>
                    ) : (
                      <>
                        <div className="callout warn" role="status">
                          <Icon name="alert" />
                          <span><b>Over the {bytes(check.cap)} cap by the estimate.</b>{check.suggested ? ` Batch ${String(check.suggested)} fits.` : " Even a batch of 1 does not."} The estimate is rough; if the run does run out of memory, it stops cleanly and suggests a batch (RUN-1.5).</span>
                        </div>
                        {check.suggested ? (
                          <Button size="sm" variant="primary" onClick={() => { setChanged({ batch_size: batch }); setValues({ ...(values ?? {}), batch_size: check.suggested }); }}>Use batch {String(check.suggested)}</Button>
                        ) : null}
                      </>
                    )}
                  </>
                ) : (
                  <Skeleton width={300} height={60} />
                )}
                <div className="plan">
                  {remoteActive ? (
                    <>
                      Exports a self-contained format-2 bundle + Colab notebook for{" "}
                      <b>{remoteEstimate.data?.profile_display ?? targetProfile}</b>.
                      {dataPackId ? <> Reuses Data Pack <span className="mono">{dataPackId}</span>.</> : " Includes the split inline."}
                      {" "}Run on Kaggle/Colab, then import via <b>Models → Import…</b> (REG-1.8).
                    </>
                  ) : isStudy ? (
                    <>Up to <b>{String(limitsNow.n_trials)} trials</b> or <b>{String(limitsNow.minutes)} min</b>, whichever comes first. Each trial is its own job on the <b>{device === "cpu" ? "CPU" : "GPU"} queue</b>, one at a time, {text(epochs)} epochs each{steps ? ` of ${count(steps)} steps` : ""}, plus about {String(TRIAL_START_S)} s to start (S-09). Only the best trial is registered; the test split is used once, on it, at the end.</>
                  ) : fineTune && parent ? (
                    <>
                      Starts from <b className="mono">{parent.id}</b>'s weights{resetHead ? ", head reset" : ""}{freeze.length ? `, ${String(freeze.length)} layers frozen` : ""}.<br />
                      <b>Epoch 0:</b> one validation pass before step 1.{" "}
                      {!resetHead && parent.dataset_version_id === version && typeof (parent.metrics as { val_loss?: number } | null)?.val_loss === "number"
                        ? <>On this split it should equal the parent's val loss, <b>{(parent.metrics as { val_loss: number }).val_loss.toFixed(3)}</b> (RUN-1.10.AC1).</>
                        : resetHead ? "The head is new, so there is no parent's value to compare." : "Another split, so there is no parent's value to compare."}
                      <br />Then <b>{text(values?.epochs)} epochs</b>{steps ? <> of <b>{count(steps)} steps</b></> : null} on the <b>{device === "cpu" ? "CPU" : "GPU"} queue</b>, a checkpoint every epoch and every {String(Math.round(Number(values?.checkpoint_every_s ?? 300) / 60))} min.
                    </>
                  ) : (
                    <>Will run <b>{text(values?.epochs)} epochs</b>{steps ? <> of <b>{count(steps)} steps</b></> : null} on the <b>{device === "cpu" ? "CPU" : "GPU"} queue</b>, checkpointing every epoch and every {String(Math.round(Number(values?.checkpoint_every_s ?? 300) / 60))} min.</>
                  )}
                </div>
                {failure ? <ErrorState error={failure} title={remoteActive ? "The remote bundle could not be exported" : `The ${isStudy ? "study" : "run"} could not be started`} /> : null}
                {fineTune && ftBlocked && parent ? <span className="note">Start is disabled until every check passes.</span> : null}
                <Button
                  variant="primary"
                  disabled={
                    starting ||
                    problems.length > 0 ||
                    values === null ||
                    !version ||
                    ftBlocked ||
                    (remoteActive && remoteEstimate.data !== undefined && !remoteEstimate.data.fits_remote)
                  }
                  onClick={() => { void start(); }}
                >
                  {remoteActive ? (
                    <>
                      Export bundle
                      <Icon name="download" />
                    </>
                  ) : (
                    <>
                      {check && !check.fits && !isStudy ? "Start anyway" : startWord}
                      <Icon name="play" />
                    </>
                  )}
                </Button>
                <span className="note">
                  {remoteActive
                    ? "Opens the export job (SCR-04) with bundle & Colab notebook downloads."
                    : <>Opens {isStudy ? "the study (SCR-10)" : "the run's live view (SCR-04)"}. <kbd>Ctrl</kbd>+<kbd>Enter</kbd> starts it.</>}
                </span>
              </div>
            </>
          ) : (
            <>
              <header><h2>Where it runs</h2><span className="req">ML-1.1</span></header>
              <div className="b">
                <span>On the <b>CPU queue</b>{isStudy ? ", with every trial in one job (a trial takes seconds here; S-09)" : ""}. There is no device choice and no VRAM check for classical models.</span>
                <div className="plan">
                  {isStudy ? <>Up to <b>{String(limitsNow.n_trials)} trials</b> or <b>{String(limitsNow.minutes)} min</b>. The best configuration is refit on the train split, scored on validation, registered, then <b>tested once</b>.</> : <>Fits <b>{estimator ?? "the estimator"}</b> on the train split, scores it on validation and test, and registers it.</>}
                </div>
                {failure ? <ErrorState error={failure} title={`The ${isStudy ? "study" : "run"} could not be started`} /> : null}
                <Button variant="primary" disabled={starting || !estimator || !version} onClick={() => { void start(); }}>{startWord}<Icon name="play" /></Button>
                <span className="note">Opens {isStudy ? "the study (SCR-10)" : "the run's live view (SCR-04)"}. <kbd>Ctrl</kbd>+<kbd>Enter</kbd> starts it.</span>
              </div>
            </>
          )}
        </aside>
      </div>
      {drawer}
    </div>
  );
}

