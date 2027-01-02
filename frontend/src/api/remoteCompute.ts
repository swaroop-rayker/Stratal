// API client helpers for M21 Remote Compute (RUN-1.14, RUN-1.15, EVAL-1.6, REG-1.8, DATA-1.6; ADR-0035).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { ApiError, type Job, type Problem } from "./client";

export type BundleKind = "train" | "eval" | "infer";
export type BundleFamily =
  | "image_lora"
  | "builder"
  | "encoder_adapter"
  | "vision_adapter"
  | "seq2seq_adapter"
  | "qlora";

export interface RemoteGpuProfile {
  id: string;
  display: string;
  total_vram_mb: number;
  safe_cap_mb: number;
  sm_major: number;
  sm_minor: number;
  native_bf16: boolean;
  supports_bitsandbytes_quant: boolean;
  recommended_precision: string;
}

export interface RemoteVramEstimate {
  profile_id: string;
  profile_display: string;
  vram_mb: number;
  safe_cap_mb: number;
  headroom_mb: number;
  fits_remote: boolean;
  fits_local_nfr1: boolean;
  runtime_precision: string;
  precision_note: string | null;
  compatible: boolean;
  incompatibility_reason: string | null;
  suggestions: string[];
}

export interface DataPackView {
  id: string;
  kind: "data" | "weights";
  dataset_version_id: string | null;
  model_version_id: string | null;
  external_model_name: string | null;
  pack_bytes: number;
  pack_sha256: string;
  downloadable: boolean;
  manifest_summary: Record<string, unknown>;
  export_job_id: string | null;
  created_at: string;
}

export interface RemoteFolderEntry {
  id: string;
  files: number;
  total_bytes: number;
  safe: boolean;
  warning: string | null;
  remote_run_state: string | null;
  kind: string | null;
  family: string | null;
  dataset: string | null;
}

export interface RemoteFolderListResponse {
  remote_folder: string;
  items: RemoteFolderEntry[];
}

export interface RemoteBundleExportRequest {
  dataset_version: string;
  kind: BundleKind;
  family: BundleFamily;
  target_profile: string;
  config?: Record<string, unknown>;
  model_version_id?: string | null;
  data_pack_id?: string | null;
  weights_pack_id?: string | null;
  base?: string | null;
}

export interface RemoteEstimateRequest {
  family: BundleFamily;
  kind: BundleKind;
  target_profile: string;
  config?: Record<string, unknown>;
  model_version_id?: string | null;
  base?: string | null;
  dataset_version?: string | null;
}

export const REMOTE_FOLDER_FALLBACK = ".\\remote";

export const remoteKeys = {
  profiles: ["remote", "profiles"] as const,
  packs: (filters?: { kind?: string; dataset_version_id?: string; model_version_id?: string }) =>
    ["remote", "packs", filters ?? {}] as const,
  folders: ["remote", "folders"] as const,
  estimate: (req: RemoteEstimateRequest | null) => ["remote", "estimate", req] as const,
};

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

export function packDownloadUrl(packId: string): string {
  return `/api/v1/packs/${encodeURIComponent(packId)}/download`;
}

export function useRemoteProfiles(enabled = true) {
  return useQuery({
    queryKey: remoteKeys.profiles,
    queryFn: () => fetchJson<{ default_profile_id: string; items: RemoteGpuProfile[] }>("/api/v1/bundles/profiles"),
    enabled,
    staleTime: 60_000,
  });
}

export function useRemoteEstimate(req: RemoteEstimateRequest | null, enabled = true) {
  return useQuery({
    queryKey: remoteKeys.estimate(req),
    queryFn: () =>
      fetchJson<RemoteVramEstimate>("/api/v1/bundles/estimate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
      }),
    enabled: enabled && req !== null,
    retry: false,
  });
}

export function useDataPacks(
  filters?: { kind?: "data" | "weights"; dataset_version_id?: string; model_version_id?: string },
  enabled = true,
) {
  return useQuery({
    queryKey: remoteKeys.packs(filters),
    queryFn: () => {
      const sp = new URLSearchParams();
      if (filters?.kind) sp.set("kind", filters.kind);
      if (filters?.dataset_version_id) sp.set("dataset_version_id", filters.dataset_version_id);
      if (filters?.model_version_id) sp.set("model_version_id", filters.model_version_id);
      const qs = sp.toString();
      return fetchJson<{ items: DataPackView[] }>(`/api/v1/packs${qs ? `?${qs}` : ""}`);
    },
    enabled,
  });
}

export function useExportPack() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: {
      kind: "data" | "weights";
      dataset_version_id?: string;
      model_version_id?: string;
      external_model_name?: string;
    }) =>
      fetchJson<Job>("/api/v1/packs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["remote", "packs"] });
    },
  });
}

export function useExportRemoteBundle() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: RemoteBundleExportRequest) =>
      fetchJson<Job>("/api/v1/bundles", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["remote-runs"] });
    },
  });
}

export function useRemoteFolders(enabled: boolean) {
  return useQuery({
    queryKey: remoteKeys.folders,
    queryFn: () => fetchJson<RemoteFolderListResponse>("/api/v1/bundles/remote-folders"),
    enabled,
  });
}

export function useImportRemoteFolder() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (remoteRunId: string) =>
      fetchJson<Job>(`/api/v1/bundles/${encodeURIComponent(remoteRunId)}/import-folder`, {
        method: "POST",
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["remote-runs"] });
      void client.invalidateQueries({ queryKey: remoteKeys.folders });
    },
  });
}
