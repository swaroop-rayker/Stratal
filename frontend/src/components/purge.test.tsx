// DATA-3.6, REG-3.1 (ADR-0024): the deletion warning, generalised from ConfirmDeletion.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import type { PurgePlan } from "../api/purge";
import { stubApi } from "../test/api";
import { FakeSource } from "../test/eventsource";
import { PurgeDialog } from "./purge";

const COUNTS = { datasets: 0, versions: 0, jobs: 0, lineages: 0, model_versions: 0, pretrained: 0, generations: 0, encode_caches: 0, bundles: 0, blocked: 0 };

function plan(extra: Partial<PurgePlan>): PurgePlan {
  return {
    datasets: [], versions: [], jobs: [], lineages: [], model_versions: [], pretrained: [], generations: [], encode_caches: [], bundles: [], blocked: [],
    counts: COUNTS, bytes_to_free: 0, blob_bytes_estimate: 0, sweep: false, token: "tok-1-aaaaaaaaaaaa", ...extra,
  };
}

const AT = "2026-11-16T12:18:00Z";
const version = (id: string, why: string) => ({ version_id: id, dataset: "coco1k", stage: "split", rows: 1000, bytes: 271_838, created_at: AT, why });

const DATASETS = plan({
  datasets: [{ slug: "coco1k", versions: 9, bytes: 1_755_039 }, { slug: "demo-m3", versions: 3, bytes: 209_674 }],
  versions: [version("ds_65fe3cd66a1a", "in coco1k")],
  counts: { ...COUNTS, datasets: 2, versions: 12 },
  bytes_to_free: 1_964_713, blob_bytes_estimate: 317_461_228, sweep: true,
});

function show(request = { datasets: ["coco1k", "demo-m3"] }) {
  const queued = vi.fn();
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([
    {
      path: "/",
      element: (
        <PurgeDialog
          open
          onOpenChange={() => undefined}
          request={request}
          title="Delete 2 datasets permanently?"
          confirmLabel={(p) => `Delete ${String(p.counts.datasets || p.counts.versions)}`}
          onQueued={queued}
        />
      ),
    },
  ]);
  render(
    <QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
  return queued;
}

beforeEach(() => { FakeSource.install(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("PurgeDialog", () => {
  test("test_DATA_3_6_whole_datasets_need_the_phrase", async () => {
    const calls = stubApi({
      "/api/v1/purge/plan": DATASETS,
      "/api/v1/purge/run": { id: "job_0164", kind: "purge", state: "queued" },
      "/api/v1/models": { items: [], next_cursor: null },
    });
    const queued = show();
    expect(await screen.findByText("coco1k")).toBeInTheDocument();
    expect(screen.getByText("up to 303 MB")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Keep them" })).toHaveFocus();
    const confirm = screen.getByRole("button", { name: /Delete 2/ });
    expect(confirm).toBeDisabled();
    fireEvent.change(screen.getByLabelText(/to confirm/), { target: { value: "delete 2 dataset" } });
    expect(confirm).toBeDisabled();
    fireEvent.change(screen.getByLabelText(/to confirm/), { target: { value: "delete 2 datasets" } });
    expect(confirm).toBeEnabled();
    fireEvent.click(confirm);
    await waitFor(() => { expect(queued).toHaveBeenCalled(); });
    const run = calls.find((c) => c.url.pathname === "/api/v1/purge/run");
    expect(run?.body).toEqual({ request: { datasets: ["coco1k", "demo-m3"] }, token: "tok-1-aaaaaaaaaaaa" });
  });

  test("test_DATA_3_6_a_changed_plan_replaces_the_plan", async () => {
    const before = plan({
      versions: [version("ds_893b69f5905b", "selected"), version("ds_28027327ad3f", "a later version of ds_893b69f5905b")],
      counts: { ...COUNTS, versions: 2 }, bytes_to_free: 479_546, sweep: true,
    });
    const after = plan({
      ...before,
      versions: [...before.versions, version("ds_4b1d0e7a92c3", "a later version of ds_893b69f5905b")],
      counts: { ...COUNTS, versions: 3 }, token: "tok-2-bbbbbbbbbbbb",
    });
    const calls = stubApi({
      "/api/v1/purge/plan": before,
      "/api/v1/purge/run": () =>
        Response.json(
          { code: "plan_changed", title: "Plan changed", detail: "changed", status: 409, plan: after },
          { status: 409 },
        ),
      "/api/v1/models": { items: [], next_cursor: null },
    });
    const queued = show({ versions: ["ds_893b69f5905b"] } as never);
    fireEvent.click(await screen.findByRole("button", { name: /Delete 2/ }));
    expect(await screen.findByText(/changed since it was shown/)).toBeInTheDocument();
    expect(screen.getByText(/New: ds_4b1d0e7a92c3/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Delete 3/ })).toBeEnabled();
    expect(queued).not.toHaveBeenCalled();
    expect(calls.filter((c) => c.url.pathname === "/api/v1/purge/run")).toHaveLength(1);
  });

  test("test_IMG_1_4_a_split_s_bundles_and_encode_caches_show_as_lines", async () => {
    stubApi({
      "/api/v1/purge/plan": plan({
        versions: [version("ds_5eb29915668d", "selected")],
        encode_caches: [{ path: "cache/lora-encode/abc.safetensors", split_version_id: "ds_5eb29915668d", bytes: 152_000_000, why: "its split ds_5eb29915668d goes" }],
        bundles: [{ id: "rr_e8173bfc2db4", state: "imported", bytes: 72_579_992, created_at: AT, why: "its split ds_5eb29915668d goes" }],
        generations: [{ count: 3, bytes: 2_000_000, first: AT, last: AT }],
        counts: { ...COUNTS, versions: 1, encode_caches: 1, bundles: 1, generations: 3 }, bytes_to_free: 226_000_000, sweep: true,
      }),
    });
    show({ versions: ["ds_5eb29915668d"] } as never);
    expect(await screen.findByText("rr_e8173bfc2db4.zip")).toBeInTheDocument();
    expect(screen.getByText(/the remote run stays/)).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "Encode cache" })).toBeInTheDocument();
    expect(screen.getByText("3 requests")).toBeInTheDocument();
  });

  test("test_DATA_3_6_nothing_to_delete_disables_the_button", async () => {
    stubApi({
      "/api/v1/purge/plan": plan({
        blocked: [{ kind: "dataset", id: "scale-2m", label: "scale-2m", reason: "models were trained on it: delete them first", by: ["ml_bb7d7753c1cf"] }],
        counts: { ...COUNTS, blocked: 1 },
      }),
      "/api/v1/models": { items: [{ id: "ml_bb7d7753c1cf", name: "lasso · scale-2m" }], next_cursor: null },
    });
    show({ datasets: ["scale-2m"] });
    expect(await screen.findByText(/Nothing to delete\./)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Nothing to delete" })).toBeDisabled();
    expect(screen.getByText(/models were trained on it/)).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "lasso · scale-2m" })).toBeInTheDocument();
  });
});
