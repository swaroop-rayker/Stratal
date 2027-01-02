// Remote-offload bundles (M14, IMG-1.4; API.md §3.17, ADR-0027): the remote runs, an export,
// and the upload of a remote run's output.zip. The upload is the request body itself
// (application/zip, rule 11 as amended), sent with XMLHttpRequest for its progress.
import { useQuery } from "@tanstack/react-query";

import { api, ApiError, call, type Job, type Schemas } from "./client";

export type RemoteRun = Schemas["RemoteRunView"] & {
  kind?: string;
  family?: string;
  target_profile?: string;
  format_version?: number;
  model_version_id?: string | null;
  pack_ids?: string[];
  output_dataset_version_id?: string | null;
  eval_report_id?: number | null;
};

export const bundleKeys = {
  runs: (state: string | null) => ["remote-runs", state] as const,
  run: (id: string) => ["remote-runs", "one", id] as const,
};

/** ``watchMs``: also look again this often while nothing imports, to see a pickup from the
 * drop folder start (the Import LoRA… dialog, while open). */
export function useRemoteRuns(state: string | null = null, enabled = true, watchMs: number | false = false) {
  return useQuery({
    queryKey: bundleKeys.runs(state),
    queryFn: () => call(() => api.GET("/api/v1/remote-runs", { params: { query: state ? { state } : {} } })),
    enabled,
    // While an import runs (an upload, or a pickup from the drop folder), follow its checks.
    refetchInterval: (query) => (query.state.data?.items.some((r) => r.importing) ? 2000 : watchMs),
  });
}

/** Where to save a remote result for the drop folder (ADR-0027 Addendum A3). */
export const DROP_FOLDER_FALLBACK = ".\\imports";

export function colabUrl(id: string): string {
  return `/api/v1/bundles/${id}/colab.ipynb`;
}

export function useRemoteRun(id: string | null) {
  return useQuery<RemoteRun>({
    queryKey: bundleKeys.run(id ?? ""),
    queryFn: () =>
      call(() =>
        api.GET("/api/v1/remote-runs/{remote_run_id}", {
          params: { path: { remote_run_id: id ?? "" } },
        }),
      ),
    enabled: id !== null,
  });
}

/** Runs waiting for their result: exported, or refused once and still open. */
export function waiting(runs: RemoteRun[]): RemoteRun[] {
  return runs.filter((r) => r.state === "exported" || r.state === "refused");
}

export function downloadUrl(id: string): string {
  return `/api/v1/bundles/${id}/download`;
}

/** Upload output.zip as the body; resolves with the import job, rejects with an ApiError. */
export function uploadResult(id: string, file: Blob, onProgress: (sent: number, total: number) => void): Promise<Job> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/v1/bundles/${id}/import`);
    xhr.setRequestHeader("Content-Type", "application/zip");
    xhr.upload.onprogress = (e) => { onProgress(e.loaded, e.lengthComputable ? e.total : file.size); };
    xhr.onload = () => {
      let body: unknown;
      try { body = JSON.parse(xhr.responseText); } catch { body = null; }
      if (xhr.status === 202) { resolve(body as Job); return; }
      const problem = (body ?? {}) as Partial<ApiError["problem"]>;
      reject(new ApiError({
        status: xhr.status,
        code: problem.code ?? "http_error",
        title: problem.title ?? "Upload refused",
        detail: problem.detail ?? `The API answered ${String(xhr.status)}.`,
        suggested_action: problem.suggested_action ?? null,
        request_id: xhr.getResponseHeader("X-Request-ID"),
        errors: problem.errors ?? [],
      }));
    };
    xhr.onerror = () => {
      reject(new ApiError({ status: 0, code: "dependency_unavailable", title: "Upload failed", detail: "The upload could not reach the API.", suggested_action: "Check that the stack is running, then upload again.", request_id: null, errors: [] }));
    };
    xhr.send(file);
  });
}
