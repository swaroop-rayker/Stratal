// DATA-3.6 (M12c): a purge's toasts, and failed job dismissal.
import { act, fireEvent, render, screen } from "@testing-library/react";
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

beforeEach(() => {
  window.sessionStorage.clear();
  FakeSource.install();
});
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

  test("test_UI_2_1_failed_job_toast_dismisses_via_dismiss_and_close_buttons", () => {
    render(<MemoryRouter><Toasts /></MemoryRouter>);
    const failed1: Job = {
      ...job("failed"),
      id: "job_0355",
      kind: "train",
      current_stage: "train",
      error: { code: "gpu_oom", reason: "Out of VRAM", suggested_action: "Reduce batch_size" },
    };
    const failed2: Job = { ...failed1, id: "job_0356" };

    act(() => {
      globalFeed.dispatch("job", failed1);
      globalFeed.dispatch("job", failed2);
    });
    expect(screen.getByText("job_0355")).toBeInTheDocument();
    expect(screen.getByText("job_0356")).toBeInTheDocument();

    // Dismiss first toast via the Dismiss text button
    const [firstDismiss] = screen.getAllByRole("button", { name: "Dismiss" });
    expect(firstDismiss).toBeDefined();
    if (firstDismiss) fireEvent.click(firstDismiss);
    expect(screen.queryByText("job_0355")).not.toBeInTheDocument();
    expect(screen.getByText("job_0356")).toBeInTheDocument();

    // Dismiss second toast via the top-right × button
    fireEvent.click(screen.getByRole("button", { name: "Close notification" }));
    expect(screen.queryByText("job_0356")).not.toBeInTheDocument();

    // Replaying the same failed job event does not re-open it
    act(() => { globalFeed.dispatch("job", failed1); });
    expect(screen.queryByText("job_0355")).not.toBeInTheDocument();
  });
});
