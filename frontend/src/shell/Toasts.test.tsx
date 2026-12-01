// DATA-3.6 (M12c): a purge's toasts.
import { act, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import type { Job } from "../api/client";
import { globalFeed } from "../api/stream";
import { FakeSource } from "../test/eventsource";
import { Toasts } from "./Toasts";

const job = (state: Job["state"], metrics: Record<string, number> | null = null): Job => ({
  id: "job_0167", kind: "purge", state, desired_state: null, attempt: 1, dataset: null, current_stage: "purge",
  output_version_id: null, error: null, summary: null, created_at: "2026-12-01T09:33:00Z", started_at: "2026-12-01T09:33:00Z",
  finished_at: null,
  stages: [{
    idx: 0, name: "purge", queue: "cpu", status: "running", config: {}, input_version_id: null, output_version_id: null,
    cache_hit: false, step: null, total: null, throughput: null, eta_seconds: null, activity: null, metrics, peaks: null,
    started_at: null, finished_at: null, error: null,
  }],
});

beforeEach(() => { FakeSource.install(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("purge toasts", () => {
  test("test_DATA_3_6_a_purges_result_replaces_its_deleting_toast", () => {
    render(<MemoryRouter><Toasts /></MemoryRouter>);
    act(() => { globalFeed.dispatch("job", job("running")); });
    expect(screen.getByText("Deleting…")).toBeInTheDocument();
    act(() => { globalFeed.dispatch("job", job("completed", { datasets_deleted: 1, versions_deleted: 6, bytes_freed: 1_789_681_120 })); });
    expect(screen.getByText("Deleted 1 dataset, 6 versions · freed 1.7 GB")).toBeInTheDocument();
    expect(screen.queryByText("Deleting…")).not.toBeInTheDocument();
  });
});
