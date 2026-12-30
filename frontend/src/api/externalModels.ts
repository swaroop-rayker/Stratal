// API client helpers for M20 external models (REG-1.6) and adapter evaluation reports (EVAL-1.5).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { ApiError, type Problem } from "./client";
import { purgeKeys } from "./purge";

export interface LocalModelFolder {
  root: string;
  folder_name: string;
  suggested_name: string;
  family: string | null;
  role: string | null;
  licence: string;
  total_bytes: number;
  weight_bytes: number;
  file_count: number;
  vram_estimate_mb: number | null;
  fits_nfr1: boolean;
  refusal_reason: string | null;
}

export interface ExternalModelSummary {
  name: string;
  repo_id: string;
  revision: string;
  role: string;
  family: string;
  display: string;
  licence: string;
  source_kind: string;
  total_bytes: number;
  weights_bytes: number;
  pull_command?: string;
}

export interface ProposalPreview {
  name: string;
  repo_id: string;
  revision: string;
  role: string;
  family: string;
  display: string;
  licence: string;
  total_bytes: number;
  weights_bytes: number;
  file_count: number;
  vram_estimate_mb: number;
  fits_nfr1: boolean;
  suggestions: string[];
  files: { path: string; size: number; sha256?: string | null; git_oid?: string | null }[];
}

export interface UploadInitResponse {
  session_id: string;
  name: string;
  role: string;
  family: string;
  display: string;
  licence: string;
  total_bytes: number;
  vram_estimate_mb: number | null;
  fits_nfr1: boolean;
}

export interface AdapterEvalReport {
  id: number;
  version_id: string;
  kind: string;
  created_at: string;
  report: {
    task: string;
    primary_metric: string;
    higher_is_better: boolean;
    rows: number;
    base: Record<string, unknown>;
    adapter: Record<string, unknown>;
    delta: number;
    ci_95: [number, number];
    better: number;
    same: number;
    worse: number;
    improved: boolean;
    base_head_untrained?: boolean;
    base_model?: string;
    family?: string;
    role?: string;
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
    queryKey: ["pretrained-models", "local-folders"],
    queryFn: () => fetchJson<{ items: LocalModelFolder[] }>("/api/v1/pretrained-models/local-folders"),
    enabled,
  });
}

export function useImportLocalFolder() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { folder_name: string; root?: string; name?: string; display?: string }) =>
      fetchJson<ExternalModelSummary>("/api/v1/pretrained-models/import-local", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: purgeKeys.pretrained });
      void client.invalidateQueries({ queryKey: ["fine-tune-bases"] });
      void client.invalidateQueries({ queryKey: ["pretrained-models", "local-folders"] });
    },
  });
}

export function useProposeModel() {
  return useMutation({
    mutationFn: (body: { repo_id: string; revision?: string; name?: string }) =>
      fetchJson<ProposalPreview>("/api/v1/pretrained-models/propose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
  });
}

export function useApproveProposal() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { repo_id: string; revision: string; name?: string }) =>
      fetchJson<ExternalModelSummary>("/api/v1/pretrained-models/propose/approve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: purgeKeys.pretrained });
      void client.invalidateQueries({ queryKey: ["fine-tune-bases"] });
    },
  });
}

export async function initBrowserUpload(body: {
  name?: string;
  display?: string;
  files: { relpath: string; size: number }[];
  config_json?: Record<string, unknown> | null;
  licence?: string | null;
}): Promise<UploadInitResponse> {
  return fetchJson<UploadInitResponse>("/api/v1/pretrained-models/upload/init", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function uploadBrowserFile(
  sessionId: string,
  relpath: string,
  file: File,
): Promise<void> {
  const params = new URLSearchParams({ relpath });
  await fetchJson<unknown>(
    `/api/v1/pretrained-models/upload/${encodeURIComponent(sessionId)}/file?${params.toString()}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    },
  );
}

export async function commitBrowserUpload(sessionId: string): Promise<ExternalModelSummary> {
  return fetchJson<ExternalModelSummary>(
    `/api/v1/pretrained-models/upload/${encodeURIComponent(sessionId)}/commit`,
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
