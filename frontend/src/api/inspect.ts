// Model inspector API hooks (REG-1.9, REG-1.10, ADR-0030).
import { useQuery } from "@tanstack/react-query";

import type { TemplateDiagram } from "./builder";
import { ApiError, type Problem } from "./client";

export interface TensorGroup {
  pattern: string;
  count: number;
  shape: number[];
  dtype: string;
  parameters: number;
  index_range: string | null;
  tied: boolean;
  note: string;
}

export interface ParamAdjustment {
  name: string;
  delta: number;
  reason: string;
}

export interface ConfigMappingRow {
  key: string;
  value: unknown;
  template_field: string;
}

export interface ModuleTreeNode {
  path: string;
  label: string;
  depth: number;
  parameters: number;
  share: number;
  tensor_count: number;
}

export interface ComponentSummary {
  name: string;
  class_name: string;
  has_weights: boolean;
}

export interface BuilderTemplateRef {
  template_id: string;
  template_name: string;
  params: Record<string, unknown>;
  total_parameters: number;
  structure_hash: string | null;
}

export interface InspectReport {
  source_kind: string;
  source_id: string;
  display_name: string;
  format: string;
  header_bytes_read: number;
  disk_bytes: number;
  file_count: number;
  shard_count: number;
  tensor_count: number;
  dtypes: string[];
  architecture: string | null;
  metadata: Record<string, unknown>;
  components: ComponentSummary[];
  active_component: string | null;
  headers_total: number;
  adjustments: ParamAdjustment[];
  unique_parameters: number;
  template_parameters: number | null;
  template_match: boolean | null;
  template_delta: number | null;
  config_mapping: ConfigMappingRow[];
  tensor_groups: TensorGroup[];
  diagram: TemplateDiagram | null;
  module_tree: ModuleTreeNode[];
  builder_template: BuilderTemplateRef | null;
}

export interface InspectFileEntry {
  name: string;
  rel_path: string;
  kind: string;
  format: string;
  size_bytes: number;
  status: "ready" | "refused";
  summary: string;
  refusal_code: string | null;
  refusal_reason: string | null;
}

export interface InspectFilesResponse {
  folder_shown: string;
  items: InspectFileEntry[];
}

async function getJson<T>(path: string): Promise<T> {
  const resp = await globalThis.fetch(`${globalThis.location.origin}${path}`);
  const body = (await resp.json().catch(() => null)) as unknown;
  if (!resp.ok) {
    if (body && typeof body === "object" && "code" in body && "detail" in body) {
      throw new ApiError({ ...(body as Problem), status: resp.status });
    }
    throw new ApiError({
      status: resp.status,
      code: "http_error",
      title: "HTTP error",
      detail: `The API answered ${String(resp.status)} ${resp.statusText}.`,
      suggested_action: null,
      request_id: resp.headers.get("X-Request-ID"),
      errors: [],
    });
  }
  return body as T;
}

export function useInspectFiles() {
  return useQuery({
    queryKey: ["inspect", "files"] as const,
    queryFn: () => getJson<InspectFilesResponse>("/api/v1/inspect-files"),
  });
}

export function useInspectModel(
  kind: "pretrained" | "file" | "huggingface",
  id: string,
  component: string | null,
  revision?: string | null,
) {
  let path: string;
  if (kind === "huggingface") {
    const params = new URLSearchParams({ repo_id: id });
    if (revision) params.set("revision", revision);
    if (component) params.set("component", component);
    path = `/api/v1/pretrained-models/inspect-hf?${params.toString()}`;
  } else {
    const qs = component ? `?component=${encodeURIComponent(component)}` : "";
    path =
      kind === "pretrained"
        ? `/api/v1/pretrained-models/${encodeURIComponent(id)}/inspect${qs}`
        : `/api/v1/inspect-files/${encodeURI(id)}/inspect${qs}`;
  }
  return useQuery({
    queryKey: ["inspect", kind, id, revision ?? "", component ?? ""] as const,
    queryFn: () => getJson<InspectReport>(path),
    enabled: id.length > 0,
  });
}
