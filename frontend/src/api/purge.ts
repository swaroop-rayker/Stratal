// Deleting permanently (DATA-3.6, RUN-1.11, REG-3.1, REG-1.5; ADR-0024; API.md §3.15) and the
// downloaded models (REG-1.5). The warning fetches a plan; confirming sends its token. A
// `purge` job's end refreshes everything it may have deleted.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback } from "react";

import { ApiError, api, call, type Job, type Schemas } from "./client";
import { useFeedMessage } from "./stream";

export type PurgeRequest = Schemas["PurgeRequest"];
export type PurgePlan = Schemas["PurgePlan"];
export type PlanBlocked = Schemas["PlanBlocked"];
export type Pretrained = Schemas["PretrainedModel"];

export const purgeKeys = {
  plan: (request: PurgeRequest) => ["purge", "plan", request] as const,
  pretrained: ["pretrained-models"] as const,
};

/** A non-empty request, with the empty lists left out. */
export function requestOf(parts: PurgeRequest): PurgeRequest {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(parts) as [string, unknown][]) {
    if (Array.isArray(value) ? value.length > 0 : value !== null && value !== undefined) out[key] = value;
  }
  return out;
}

/** The dry run. Never cached for long: a plan is only good until something changes. */
export function usePurgePlan(request: PurgeRequest | null) {
  return useQuery({
    queryKey: purgeKeys.plan(request ?? {}),
    queryFn: () => call(() => api.POST("/api/v1/purge/plan", { body: request ?? {} })),
    enabled: request !== null,
    staleTime: 0,
    gcTime: 0,
    retry: false,
  });
}

/** The new plan a 409 ``plan_changed`` carries, to show and confirm again. */
export function changedPlan(error: unknown): PurgePlan | null {
  if (!(error instanceof ApiError) || error.problem.code !== "plan_changed") return null;
  const plan = (error.problem as unknown as { plan?: PurgePlan }).plan;
  return plan ?? null;
}

export function usePurgeRun() {
  return useMutation({
    mutationFn: ({ request, token }: { request: PurgeRequest; token: string }) =>
      call(() => api.POST("/api/v1/purge/run", { body: { request, token } })),
  });
}

export function usePretrained() {
  return useQuery({
    queryKey: purgeKeys.pretrained,
    queryFn: () => call(() => api.GET("/api/v1/pretrained-models")),
  });
}

/** Refresh what a purge may have deleted when it ends (mounted once, in the shell). */
export function usePurgeLive(): void {
  const client = useQueryClient();
  const onJob = useCallback(
    (job: Job) => {
      if (job.kind !== "purge" || !["completed", "failed", "cancelled"].includes(job.state)) return;
      for (const key of [["datasets"], ["versions"], ["models"], ["jobs"], ["pretrained-models"], ["chat"]]) {
        void client.invalidateQueries({ queryKey: key });
      }
    },
    [client],
  );
  useFeedMessage("job", onJob);
}

/** The deletion in flight, if any: purges run one at a time. */
export function purgeRunning(jobs: readonly Job[]): Job | null {
  return jobs.find((j) => j.kind === "purge" && (j.state === "queued" || j.state === "running")) ?? null;
}
