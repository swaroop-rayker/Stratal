// Queries and mutations for the model builder (SCR-08, SCR-09; API.md §3.11, ADR-0017).
// Validation runs on every edit, debounced, and keeps the last result on screen while the
// next one is computed (SCR-08 frame F).
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";

import type { Graph } from "../lib/graph";
import type {
  BlockDefV2,
  CatalogEntryV2,
  GraphFixV2,
  GraphV2,
  ModelBlockOut,
  SpecReportV2,
} from "../lib/graph_v2";
import { api, ApiError, call, type Problem, type Schemas, unreachable } from "./client";

export type SpecSchema = Schemas["SpecSchema"] & {
  v2_layers?: { $defs?: Record<string, Record<string, unknown>> };
  v2_catalog?: CatalogEntryV2[];
  v2_graph?: Record<string, unknown>;
  v2_max_nodes?: number;
  v2_max_edges?: number;
};
export type ValidateResponse = Schemas["ValidateResponse"];
export type SpecReport = NonNullable<ValidateResponse["report"]>;
export type DatasetEnds = Schemas["DatasetEnds"];
export type NodeReport = Schemas["NodeReport"];
export type SpecProblem = Schemas["Problem"];
export type DatasetType = Schemas["DatasetTypeOut"];
export type Optimizer = "adam" | "sgd" | "sgd_momentum";
type GraphBody = Schemas["GraphSpec"];

export const builderKeys = {
  schema: ["builder", "schema"] as const,
  types: ["builder", "types"] as const,
  templates: (type: string | null) => ["builder", "templates", type] as const,
  validate: (version: string, graph: string, optimizer: Optimizer) =>
    ["builder", "validate", version, graph, optimizer] as const,
};

export function useSpecSchema() {
  return useQuery<SpecSchema>({
    queryKey: builderKeys.schema,
    queryFn: () => call(() => api.GET("/api/v1/model-specs/schema")),
    staleTime: Infinity,
  });
}

export function useDatasetTypes() {
  return useQuery({
    queryKey: builderKeys.types,
    queryFn: () => call(() => api.GET("/api/v1/dataset-types")),
    staleTime: Infinity,
  });
}

export function useTemplates(datasetType: string | null) {
  return useQuery({
    queryKey: builderKeys.templates(datasetType),
    queryFn: () =>
      call(() =>
        api.GET("/api/v1/model-templates", {
          params: { query: { dataset_type: datasetType ?? undefined } },
        }),
      ),
  });
}

/** A template as the list endpoint returns it. */
export type Template = NonNullable<ReturnType<typeof useTemplates>["data"]>[number];

/** A value that settles ``ms`` after its last change. */
export function useDebounced<T>(value: T, ms: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setSettled(value);
    }, ms);
    return () => {
      window.clearTimeout(timer);
    };
  }, [value, ms]);
  return settled;
}

/** The spec between the version's two locked ends (BUILD-1.3 to 1.6), 250 ms after an edit. */
export function useValidate(version: string | null, graph: Graph, optimizer: Optimizer) {
  const body = useDebounced(JSON.stringify(graph), 250);
  return useQuery({
    queryKey: builderKeys.validate(version ?? "", body, optimizer),
    queryFn: () =>
      call(() =>
        api.POST("/api/v1/model-specs/validate", {
          body: {
            graph: JSON.parse(body) as GraphBody,
            dataset_version: version ?? "",
            optimizer,
          },
        }),
      ),
    enabled: version !== null,
    placeholderData: keepPreviousData,
  });
}

export function useSaveTemplate() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (input: { name: string; description: string; dataset_type: string; spec: Graph }) =>
      call(() => api.POST("/api/v1/model-templates", { body: { ...input, spec: input.spec as GraphBody } })),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["builder", "templates"] });
    },
  });
}

export function useDeleteTemplate() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) =>
      call(() => api.DELETE("/api/v1/model-templates/{template_id}", { params: { path: { template_id: id } } })),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["builder", "templates"] });
    },
  });
}

/** The parameter count of a template on this dataset's ends, for the start screen. */
export function useTemplateCount(version: string | null, spec: Graph) {
  return useValidate(version, spec, "adam");
}

// ---------------------------------------------------------------------------- v2 free-form API (M16)

async function jsonRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (!headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  let response: Response;
  try {
    response = await globalThis.fetch(new Request(`${globalThis.location.origin}${path}`, {
      ...init,
      headers,
    }));
  } catch {
    throw unreachable();
  }
  if (response.status === 204) return undefined as T;
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    if (body && typeof body === "object" && "code" in body && "detail" in body) {
      throw new ApiError({ ...(body as Problem), status: response.status });
    }
    if (response.status >= 502 && response.status <= 504) throw unreachable();
    throw new ApiError({
      status: response.status,
      code: response.status >= 500 ? "dependency_unavailable" : "http_error",
      title: "HTTP error",
      detail: `The API answered ${String(response.status)} ${response.statusText}.`,
      suggested_action: null,
      request_id: response.headers.get("X-Request-ID"),
      errors: [],
    });
  }
  return body as T;
}

export interface ValidateV2Response {
  dataset: DatasetEnds | null;
  report: SpecReportV2 | null;
}

export function useValidateV2(
  version: string | null,
  graph: GraphV2,
  optimizer: Optimizer,
  enabled = true,
) {
  const body = useDebounced(JSON.stringify(graph), 250);
  return useQuery({
    queryKey: ["builder", "validate-v2", version ?? "", body, optimizer] as const,
    queryFn: () =>
      jsonRequest<ValidateV2Response>("/api/v1/model-specs/validate", {
        method: "POST",
        body: JSON.stringify({
          graph: JSON.parse(body) as GraphV2,
          dataset_version: version,
          optimizer,
        }),
      }),
    enabled,
    placeholderData: keepPreviousData,
  });
}

export function useApplyFix() {
  return useMutation({
    mutationFn: (input: { graph: GraphV2; fix: GraphFixV2 }) =>
      jsonRequest<GraphV2>("/api/v1/model-specs/apply-fix", {
        method: "POST",
        body: JSON.stringify(input),
      }),
  });
}

export interface CodeResponse {
  python: string;
  spec_json: string;
  spec: GraphV2 | Graph;
  structure_hash: string;
}

export function useSpecCode(version: string | null, graph: GraphV2, optimizer: Optimizer, enabled: boolean) {
  const body = useDebounced(JSON.stringify(graph), 250);
  return useQuery({
    queryKey: ["builder", "code", version ?? "", body, optimizer] as const,
    queryFn: () =>
      jsonRequest<CodeResponse>("/api/v1/model-specs/code", {
        method: "POST",
        body: JSON.stringify({
          graph: JSON.parse(body) as GraphV2,
          dataset_version: version,
          optimizer,
        }),
      }),
    enabled,
    placeholderData: keepPreviousData,
  });
}

export interface ImportSpecResponse {
  spec: GraphV2 | Graph;
  report: SpecReportV2 | SpecReport | null;
  structure_hash: string;
}

export function useImportSpec() {
  return useMutation({
    mutationFn: (input: { raw: string | Record<string, unknown>; dataset_version?: string | null; optimizer?: Optimizer }) =>
      jsonRequest<ImportSpecResponse>("/api/v1/model-specs/import", {
        method: "POST",
        body: JSON.stringify(input),
      }),
  });
}

export function useSaveTemplateV2() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (input: { name: string; description: string; dataset_type: string; spec: GraphV2 }) =>
      jsonRequest<Template>("/api/v1/model-templates", {
        method: "POST",
        body: JSON.stringify(input),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["builder", "templates"] });
    },
  });
}

export function useModelBlocks() {
  return useQuery({
    queryKey: ["builder", "blocks"] as const,
    queryFn: () => jsonRequest<ModelBlockOut[]>("/api/v1/model-blocks"),
  });
}

export function useCreateBlock() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (input: { name: string; description: string; spec: BlockDefV2 }) =>
      jsonRequest<ModelBlockOut>("/api/v1/model-blocks", {
        method: "POST",
        body: JSON.stringify(input),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["builder", "blocks"] });
    },
  });
}

export function useUpdateBlock() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (input: { id: string; name?: string; description?: string; spec?: BlockDefV2 }) =>
      jsonRequest<ModelBlockOut>(`/api/v1/model-blocks/${input.id}`, {
        method: "PUT",
        body: JSON.stringify({ name: input.name, description: input.description, spec: input.spec }),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["builder", "blocks"] });
      void client.invalidateQueries({ queryKey: ["builder", "validate-v2"] });
    },
  });
}

export function useDeleteBlock() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (input: { id: string; detach?: boolean }) =>
      jsonRequest<undefined>(`/api/v1/model-blocks/${input.id}${input.detach ? "?detach=true" : ""}`, {
        method: "DELETE",
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["builder", "blocks"] });
      void client.invalidateQueries({ queryKey: ["builder", "templates"] });
    },
  });
}

// ---- M16 Part 4: Architecture templates (BUILD-2.1–2.3)

export interface ArchTemplateField {
  key: string;
  type: "int" | "float" | "bool" | "enum";
  section: string;
  help: string;
  min?: number | null;
  max?: number | null;
  options?: (string | number)[] | null;
}

export interface ArchTemplateSummary {
  id: string;
  name: string;
  group: string;
  glyph: string;
  blurb: string;
  data: string;
  data_label: string;
  objective: string;
  fields: ArchTemplateField[];
  defaults: Record<string, unknown>;
  presets: string[];
  sections: Record<string, string>;
  default_trainable: number;
  default_frozen: number;
  default_active: number;
  compatible: boolean;
  incompatible_reason: string | null;
  recommended?: boolean;
  recommended_reason?: string | null;
}

export interface DiagramNode {
  group: false;
  id: string;
  ty: string;
  kv: string;
  out: string;
  parameters: number;
  section: string;
  lock: boolean;
  frozen: boolean;
  fixed: number;
  res: boolean;
  link: string;
  once: boolean;
  row: number | null;
}

export interface DiagramGroup {
  group: true;
  id: string;
  label: string;
  count: number;
  nodes: DiagramNode[];
  section: string;
  note: string;
  ptotal: number | null;
  row: number | null;
}

export type DiagramItem = DiagramNode | DiagramGroup;

export interface DiagramColumn {
  key: string;
  title: string;
  items: DiagramItem[];
}

export interface DiagramLink {
  from_ref: [string, string];
  to_ref: [string, string];
  label: string;
  skip: boolean;
}

export interface TemplateDiagram {
  cols: DiagramColumn[];
  links: DiagramLink[];
  inactive: number;
  parts: [string, number][];
}

export interface ArchTemplateProblem {
  section: string;
  field: string;
  code: string;
  message: string;
}

export interface ArchTemplateBuildResponse {
  template_id: string;
  preset: string | null;
  config: Record<string, unknown>;
  spec: GraphV2 | null;
  diagram: TemplateDiagram;
  problems: ArchTemplateProblem[];
  report: SpecReportV2 | null;
  compatible: boolean;
  incompatible_reason: string | null;
  trainable_parameters: number;
  active_parameters: number;
  frozen_parameters: number;
  fixed_parameters: number;
}

export function useArchTemplates(datasetVersion: string | null) {
  return useQuery({
    queryKey: ["builder", "arch-templates", datasetVersion ?? ""] as const,
    queryFn: () => {
      const qs = datasetVersion ? `?dataset_version=${encodeURIComponent(datasetVersion)}` : "";
      return jsonRequest<ArchTemplateSummary[]>(`/api/v1/model-specs/templates${qs}`);
    },
  });
}

export function useBuildArchTemplate(
  templateId: string | null,
  config: Record<string, unknown>,
  preset: string | null,
  datasetVersion: string | null,
  optimizer: Optimizer = "adam",
) {
  const body = JSON.stringify({
    config,
    preset: preset ?? null,
    dataset_version: datasetVersion,
    optimizer,
  });
  return useQuery({
    queryKey: ["builder", "arch-template-build", templateId ?? "", body] as const,
    queryFn: () =>
      jsonRequest<ArchTemplateBuildResponse>(
        `/api/v1/model-specs/templates/${encodeURIComponent(templateId ?? "")}/build`,
        { method: "POST", body },
      ),
    enabled: templateId !== null,
    placeholderData: keepPreviousData,
  });
}
