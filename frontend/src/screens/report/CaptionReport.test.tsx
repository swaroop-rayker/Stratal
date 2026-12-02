// LABEL-1.7 on SCR-06 (M13-sheets_v1 frames B and C): the means, the paired difference with its
// interval in words, the counts, both distributions, the largest changes, and every state.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import type { Job } from "../../api/client";
import { globalFeed } from "../../api/stream";
import { stubApi } from "../../test/api";
import { FakeSource } from "../../test/eventsource";
import { axisOf, type CaptionBody, shownBins, signed, verdict } from "./CaptionReport";
import { ReportScreen } from "./ReportScreen";

const VERSION = "ds_5c0b7e91d2aa";
const version = (stage: string) => ({
  version_id: VERSION, dataset: "coco1k", stage, parent_version_id: "ds_filter000001", content_hash: "a".repeat(64), config_hash: "b".repeat(64),
  config: {}, dtype: "image_caption", row_count: 985, counts: { accepted: 985 }, manifest_path: "m", manifest_bytes: 1, new_blob_bytes: 0,
  schema_version: 1, code_version: null, created_by_job_id: "job_0181", created_by_job_state: "completed", created_at: "2026-12-01T10:00:00Z",
});

const EDGES = Array.from({ length: 35 }, (_, i) => Math.round(i * 15) / 1000);
const bins = (at: Record<number, number>) => EDGES.slice(1).map((_, i) => at[i] ?? 0);
const dist = (at: Record<number, number>, mean: number) => ({
  count: 983, mean, std: 0.04, minimum: 0.2, maximum: 0.4, quantiles: {}, edges: EDGES, histogram: bins(at), below: 0, above: 0,
});
const change = (key: string, raw: number, refined: number) => ({
  row_key: key, sha256: "c".repeat(64), derived_sha256: "d".repeat(64), caption: `raw of ${key}`, refined_caption: `refined of ${key}`, raw, refined, difference: refined - raw,
});

function body(extra: Partial<CaptionBody["comparison"]> = {}): CaptionBody {
  return {
    version_id: VERSION,
    clip: { model: "clip-vit-b-32-laion2b", revision: "1a25a446712b", display: "CLIP ViT-B/32" },
    refine: { model: "qwen3-1.7b-q4km", display: "Qwen3-1.7B (Q4_K_M)" },
    rows: { accepted: 985, compared: 982, not_refined: 2, no_vector: 1 },
    comparison: {
      rows: 982, mean_raw: 0.3061, mean_refined: 0.3181, difference: { estimate: 0.012, low: 0.01, high: 0.014, confidence: 0.95 },
      improved: 620, tied: 14, worsened: 348, ...extra,
    },
    distributions: { raw: dist({ 16: 400, 18: 582 }, 0.306), refined: dist({ 18: 300, 20: 682 }, 0.318) },
    largest: { improved: [change("a.jpg", 0.241, 0.331)], worsened: [change("b.jpg", 0.348, 0.281)] },
    texts: { distinct: 1900, from_cache: 0 },
    seconds: 41.2,
  };
}

const REPORT = (b = body()) => ({
  id: 9, version_id: VERSION, kind: "caption_compare", review_session_id: null, job_id: "job_0182", created_at: "2026-12-01T10:12:00Z", report: b,
});
const NONE = Response.json(
  { type: "about:blank", title: "Not found", status: 404, code: "not_found", detail: `Version ${VERSION} has no caption_compare report yet.`, suggested_action: null, request_id: "r", errors: [] },
  { status: 404 },
);
const job = (state: string, extra: Record<string, unknown> = {}) =>
  ({
    id: "job_0182", kind: "report", state, stages: [{ name: "caption_compare", status: state, step: 640, total: 983, activity: "Encoded 640 of 983 captions" }],
    error: null, created_at: "2026-12-01T10:00:00Z", ...extra,
  }) as unknown as Job;

function show(routes: Record<string, unknown>, query = "") {
  const calls = stubApi({ [`/api/v1/versions/${VERSION}`]: version("refine"), [`/api/v1/versions/${VERSION}/reports/latest`]: REPORT(), ...routes });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter(
    [{ path: "/versions/:versionId/report", element: <ReportScreen /> }, { path: "/versions/:versionId", element: <p>the version</p> }],
    { initialEntries: [`/versions/${VERSION}/report?kind=caption_compare${query}`] },
  );
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  return { calls, router };
}

beforeEach(() => { FakeSource.install(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("SCR-06, the caption comparison", () => {
  test("test_LABEL_1_7_the_means_the_difference_and_what_was_left_out", async () => {
    show({});
    expect(await screen.findByText("0.306")).toBeInTheDocument();
    expect(screen.getByText("0.318")).toBeInTheDocument();
    expect(screen.getByText("+0.012")).toBeInTheDocument();
    expect(screen.getByText("95 % interval +0.010 to +0.014")).toBeInTheDocument();
    expect(screen.getByText("3 left out: 2 not refined, 1 without a CLIP vector")).toBeInTheDocument();
    expect(screen.getByText(/The interval does not contain 0: on this data the refined captions match/)).toBeInTheDocument();
  });

  test("test_LABEL_1_7_the_counts_are_a_table", async () => {
    show({});
    const table = within(await screen.findByRole("table", { name: "Images by which caption scores higher" }));
    expect(table.getAllByRole("row").slice(1).map((r) => r.textContent)).toEqual(["scores higher62063 %", "the same141 %", "scores lower34835 %"]);
  });

  test("test_LABEL_1_7_both_distributions_have_a_table_of_the_bins_in_use", async () => {
    show({});
    const table = within(await screen.findByRole("table", { name: "CLIP score bins" }));
    const rows = table.getAllByRole("row").slice(1).map((r) => within(r).getAllByRole("cell").map((c) => c.textContent));
    expect(rows).toHaveLength(7); // bins 15 to 21: the five in use and one empty each side
    expect(rows[1]).toEqual(["0.240", "0.255", "400", "0"]);
    expect(rows[3]).toEqual(["0.270", "0.285", "582", "300"]);
  });

  test("test_LABEL_1_7_the_largest_changes_open_their_row", async () => {
    const { router } = show({});
    const better = within(await screen.findByRole("region", { name: "Most improved" }));
    const link = better.getByRole("link", { name: "a.jpg: 0.241 raw, 0.331 refined, +0.090" });
    const worse = within(screen.getByRole("region", { name: "Most worsened" }));
    expect(worse.getByText("−0.067")).toBeInTheDocument();
    fireEvent.click(link);
    expect(await screen.findByText("the version")).toBeInTheDocument();
    expect(router.state.location.search).toBe("?row=a.jpg");
  });

  test("test_LABEL_1_7_none_yet_offers_to_build_one_and_follows_the_job", async () => {
    const { calls } = show({
      [`/api/v1/versions/${VERSION}/reports/latest`]: NONE,
      [`/api/v1/versions/${VERSION}/reports`]: job("queued", { stages: [{ name: "caption_compare", status: "queued", step: null, total: null, activity: null }] }),
      "/api/v1/jobs/job_0182": job("running"),
    });
    fireEvent.click(await screen.findByRole("button", { name: "Build the comparison" }));
    expect(await screen.findByText("Encoding captions 640 of 983")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Open job_0182/ })).toHaveAttribute("href", "/jobs/job_0182");
    expect(calls.find((c) => c.method === "POST")?.body).toEqual({ kind: "caption_compare" });
  });

  test("test_LABEL_1_7_when_the_job_ends_the_report_is_shown", async () => {
    let built = false;
    const { router } = show(
      { "/api/v1/jobs/job_0182": job("running"), [`/api/v1/versions/${VERSION}/reports/latest`]: () => (built ? Response.json(REPORT()) : NONE.clone()) },
      "&job=job_0182",
    );
    await screen.findByText("Encoding captions 640 of 983");
    built = true;
    act(() => { globalFeed.dispatch("job", job("completed")); });
    await waitFor(() => { expect(screen.getByText("+0.012")).toBeInTheDocument(); });
    expect(router.state.location.search).toBe("?kind=caption_compare");
  });

  test("test_LABEL_1_7_no_vectors_is_said_with_its_code", async () => {
    show({ "/api/v1/jobs/job_0182": job("failed", { error: { code: "no_image_embeddings", detail: "x" } }) }, "&job=job_0182");
    const alert = within(await screen.findByRole("alert"));
    expect(alert.getByText("no_image_embeddings")).toBeInTheDocument();
    expect(alert.getByText(/The label stage computes them; a report never does/)).toBeInTheDocument();
    expect(alert.getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });

  test("test_LABEL_1_7_another_failure_gives_its_reason", async () => {
    show({ "/api/v1/jobs/job_0182": job("failed", { error: { code: "stage_failed", detail: "needs an owner unit", reason: "Stage caption_compare needs an owner unit" } }) }, "&job=job_0182");
    const alert = within(await screen.findByRole("alert"));
    expect(alert.getByText("The comparison could not be built")).toBeInTheDocument();
    expect(alert.getByText("Stage caption_compare needs an owner unit")).toBeInTheDocument();
  });

  test("test_LABEL_1_7_a_report_that_cannot_be_read_offers_a_retry", async () => {
    show({
      [`/api/v1/versions/${VERSION}/reports/latest`]: Response.json(
        { type: "about:blank", title: "Internal error", status: 500, code: "internal_error", detail: "An unexpected error occurred.", suggested_action: null, request_id: "8f21c0d4", errors: [] },
        { status: 500 },
      ),
    });
    expect(await screen.findByText("The comparison could not be read")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Retry/ })).toBeInTheDocument();
  });

  test("test_LABEL_1_7_another_stage_says_where_comparisons_are_built", async () => {
    show({ [`/api/v1/versions/${VERSION}`]: version("filter") });
    expect(await screen.findByText(/Caption comparisons are built on a refine version/)).toBeInTheDocument();
  });

  test("test_LABEL_1_7_the_verdict_reads_the_interval_not_the_estimate", () => {
    expect(verdict({ estimate: 0.01, low: -0.001, high: 0.02 })).toMatch(/contains 0/);
    expect(verdict({ estimate: -0.01, low: -0.02, high: -0.001 })).toMatch(/the raw captions match/);
    expect(verdict({ estimate: 0.01, low: 0.005, high: 0.02 })).toMatch(/the refined captions match/);
    expect(verdict({ estimate: 0, low: 0, high: 0 })).toMatch(/contains 0/);
  });

  test("test_LABEL_1_7_the_axis_holds_zero_and_the_interval_whichever_side", () => {
    for (const [low, high] of [[0.01, 0.014], [-0.03, -0.02], [-0.004, 0.006], [0, 0], [0.15, 0.3]] as const) {
      const axis = axisOf(low, high);
      expect(axis.from).toBeLessThan(Math.min(0, low) + 1e-9);
      expect(axis.to).toBeGreaterThan(Math.max(0, high) - 1e-9);
      expect(axis.to).toBeGreaterThan(axis.from);
      expect(axis.ticks.some((t) => Math.abs(t) < 1e-9)).toBe(true);
    }
  });

  test("test_LABEL_1_7_signs_and_bins", () => {
    expect(signed(0.0123)).toBe("+0.012");
    expect(signed(-0.0123)).toBe("−0.012");
    expect(signed(-0.0001)).toBe("+0.000");
    expect(shownBins([0, 0, 1, 0], [0, 0, 0, 2])).toEqual({ first: 1, last: 3 });
    expect(shownBins([0, 0], [0, 0])).toEqual({ first: 0, last: 1 });
  });
});
