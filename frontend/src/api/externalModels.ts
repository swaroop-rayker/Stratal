// API client helpers for M20 external models (REG-1.6) and adapter evaluation reports (EVAL-1.5).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { ApiError, type Problem } from "./client";
import { purgeKeys } from "./purge";

export interface LocalModelFolder {
  source_root: "local_models" | "inspect";
  rel_path: string;
  name: string;
  is_dir: boolean;
  files: number;
  total_bytes: number;
  has_safetensors: boolean;
  has_gguf: boolean;
  has_config: boolean;
}

export interface LocalFoldersResponse {
  local_models_dir_shown: string;
  inspect_dir_shown: string;
  items: LocalModelFolder[];
}

export interface ProposalIssue {
  code: string;
  detail: string;
  suggested_action: string;
}

export interface RefusedFile {
  path: string;
  size: number;
  reason: string;
}

export interface ProposalVramEstimate {
  trainable_parameters: number;
  adapter_mb: number;
  base_mb: number;
  activations_mb: number;
  vram_mb: number;
  cap_mb: number;
  fits_nfr1: boolean;
  suggestions: string[];
}

export interface ModelProposalView {
  source_kind: string;
  name: string;
  display: string;
  repo_id: string;
  revision: string;
  licence: string;
  gated: boolean;
  model_type: string;
  family: string;
  role: string;
  purpose: string;
  approved_for_catalog: boolean;
  total_bytes: number;
  weights_bytes: number;
  included_files: { path: string; size: number; sha256?: string | null; git_oid?: string | null }[];
  refused_files: RefusedFile[];
  issues: ProposalIssue[];
  vram_estimate: ProposalVramEstimate | null;
  config_summary: Record<string, unknown>;
  catalog_snippet: string;
  pull_command: string;
  registered?: boolean;
  imported_name?: string;
}

export interface PreflightUploadResponse extends ModelProposalView {
  session_id: string | null;
}

export interface RemoteEvalProvenance {
  computed_remotely: boolean;
  recomputed_locally?: boolean;
  remote_run_id?: string;
  target_profile?: string;
  gpu?: string;
  precision?: string;
  seconds?: number;
  versions?: Record<string, string>;
  spot_check?: {
    status: string;
    sample_size?: number;
    matched_count?: number;
    agreement_rate?: number;
    max_abs_diff?: number;
    tolerance?: number;
    reason?: string;
    detail?: string;
  };
}

export interface AdapterEvalReport {
  id: number;
  version_id: string;
  kind: string;
  created_at: string;
  report: {
    task: string;
    primary_metric?: string;
    higher_is_better?: boolean;
    rows?: number;
    rows_scored?: number;
    base?: Record<string, unknown>;
    adapter?: Record<string, unknown>;
    metrics?: Record<string, unknown>;
    delta?: number;
    ci_95?: [number, number];
    better?: number | null;
    same?: number | null;
    worse?: number | null;
    improved?: boolean;
    base_head_untrained?: boolean;
    base_model?: string;
    family?: string;
    role?: string;
    provenance?: RemoteEvalProvenance;
  };
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  const text = await resp.text();
  const parsed = text ? (JSON.parse(text) as unknown) : null;
  if (!resp.ok) {
    const p = (parsed && typeof parsed === "object" ? parsed : {}) as Partial<Problem>;
    throw new ApiError({
      title: p.title ?? `HTTP ${String(resp.status)}`,
      status: p.status ?? resp.status,
      code: p.code ?? "request_failed",
      detail: p.detail ?? (text || resp.statusText),
      suggested_action: p.suggested_action ?? null,
      request_id: p.request_id ?? null,
      errors: Array.isArray(p.errors) ? p.errors : [],
    });
  }
  return parsed as T;
}

export function useLocalFolders(enabled: boolean) {
  return useQuery({
    queryKey: ["pretrained-models", "local", "folders"],
    queryFn: () => fetchJson<LocalFoldersResponse>("/api/v1/pretrained-models/local/folders"),
    enabled,
  });
}

export function useScanLocalFolder() {
  return useMutation({
    mutationFn: (body: {
      source_root: "local_models" | "inspect";
      rel_path: string;
      name?: string;
      display?: string;
      role?: string;
      licence?: string;
    }) =>
      fetchJson<ModelProposalView>("/api/v1/pretrained-models/local/scan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
  });
}

export function useImportLocalFolder() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: {
      source_root: "local_models" | "inspect";
      rel_path: string;
      name?: string;
      display?: string;
      role?: string;
      licence?: string;
    }) =>
      fetchJson<ModelProposalView>("/api/v1/pretrained-models/local/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: purgeKeys.pretrained });
      void client.invalidateQueries({ queryKey: ["fine-tune-bases"] });
      void client.invalidateQueries({ queryKey: ["pretrained-models", "local", "folders"] });
    },
  });
}

export function useProposeModel() {
  return useMutation({
    mutationFn: (body: { repo_id: string; revision?: string; name?: string; role?: string }) =>
      fetchJson<ModelProposalView>("/api/v1/pretrained-models/propose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...body, approve: false }),
      }),
  });
}

export function useApproveProposal() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { repo_id: string; revision?: string; name?: string; role?: string }) =>
      fetchJson<ModelProposalView>("/api/v1/pretrained-models/propose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...body, approve: true }),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: purgeKeys.pretrained });
      void client.invalidateQueries({ queryKey: ["fine-tune-bases"] });
    },
  });
}

export async function preflightBrowserUpload(body: {
  folder_name: string;
  files: { path: string; size: number; head_b64?: string | null }[];
  config_json?: Record<string, unknown> | null;
  license_text?: string | null;
  readme_text?: string | null;
  name?: string;
  display?: string;
  role?: string;
  licence?: string;
}): Promise<PreflightUploadResponse> {
  return fetchJson<PreflightUploadResponse>("/api/v1/pretrained-models/local/preflight", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function uploadBrowserFile(
  sessionId: string,
  path: string,
  file: File,
): Promise<void> {
  const params = new URLSearchParams({ path });
  await fetchJson<unknown>(
    `/api/v1/pretrained-models/local/sessions/${encodeURIComponent(sessionId)}/files?${params.toString()}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    },
  );
}

export async function commitBrowserUpload(sessionId: string): Promise<ModelProposalView> {
  return fetchJson<ModelProposalView>(
    `/api/v1/pretrained-models/local/sessions/${encodeURIComponent(sessionId)}/commit`,
    { method: "POST" },
  );
}

export function useAdapterEvalReports(versionId: string | null) {
  return useQuery({
    queryKey: ["model-versions", versionId, "reports", "adapter_eval"],
    queryFn: async () => {
      const data = await fetchJson<{ items: AdapterEvalReport[] }>(
        `/api/v1/model-versions/${encodeURIComponent(versionId ?? "")}/reports`,
      );
      return data.items.filter((r) => r.kind === "adapter_eval");
    },
    enabled: versionId !== null,
  });
}
