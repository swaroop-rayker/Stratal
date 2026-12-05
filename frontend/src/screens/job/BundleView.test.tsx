// IMG-1.4 (SCR-04finetune_v1 frames E–G, M14-sheets_v1 frame E): the export job's bundle, the
// import job's checks and refusal, and SCR-11's Import LoRA… dialog.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import type { ReactNode } from "react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, describe, expect, test, vi } from "vitest";

import type { Job, StreamEvent } from "../../api/client";
import { stubApi } from "../../test/api";
import { ImportDialog } from "../models/ImportDialog";
import { checkStates, ExportResult, ImportView } from "./BundleView";

const RR = "rr_3c91d07a5e12";

function wrap(node: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/", element: node }], { initialEntries: ["/"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
}

function check(name: string, result: string, detail = ""): StreamEvent {
  return {
    id: 1, event_uid: `${name}-${result}`, ts: "2026-12-05T10:00:00Z", job_id: "job_0251", stage: "lora_import", substage: "check",
    version_id: null, type: "activity", level: "INFO", step: null, total: null,
    message: `${name}: ${result}${detail ? ` · ${detail}` : ""}`, metrics: { check: name, result },
  } as unknown as StreamEvent;
}

afterEach(() => { vi.unstubAllGlobals(); });

describe("SCR-04, the bundle jobs", () => {
  test("test_IMG_1_4_the_checks_read_in_order_with_their_state", () => {
    const events = [check("unsafe_zip", "checking"), check("unsafe_zip", "passed", "3 entries"), check("unexpected_file", "passed"),
      check("not_safetensors", "passed"), check("unknown_bundle", "passed"), check("config_mismatch", "passed"),
      check("shape_mismatch", "failed", "…to_q.lora_A.weight is [16, 320], expected [8, 320]")];
    const states = checkStates(events, "failed");
    expect(states.map((s) => s.state)).toEqual(["passed", "passed", "passed", "passed", "passed", "failed", "not reached", "not reached"]);
    expect(states[0]?.detail).toBe("3 entries");
    expect(checkStates([check("unsafe_zip", "checking")], "running")[0]?.state).toBe("checking");
  });

  test("test_IMG_1_4_a_refused_import_names_its_check_and_offers_another_upload", async () => {
    const job = {
      id: "job_0249", kind: "import", state: "failed",
      error: { code: "bundle_invalid", reason: "shape_mismatch: …to_q.lora_A.weight is [16, 320], expected [8, 320]", suggested_action: "Upload the output.zip that this bundle's run.py wrote, unchanged.", detail: null },
      stages: [{ name: "lora_import", config: { remote_run_id: RR }, metrics: {} }],
    } as unknown as Job;
    stubApi({});
    wrap(<ImportView job={job} events={[check("unsafe_zip", "passed"), check("shape_mismatch", "failed", "wrong")]} />);
    expect(await screen.findByText(/The upload was refused: shape_mismatch/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Upload another output.zip/ })).toHaveAttribute("href", `/models?import=${RR}`);
    const list = screen.getByRole("list", { name: "Import checks, in order" });
    expect(within(list).getAllByText("not reached")).toHaveLength(6);
  });

  test("test_IMG_1_4_a_finished_export_offers_its_bundle", async () => {
    stubApi({
      [`/api/v1/remote-runs/${RR}`]: { id: RR, bundle_bytes: 482_000_000, bundle_sha256: "9f4e".padEnd(64, "0") + "c21a", downloadable: true, config: { epochs: 1 }, state: "exported" },
    });
    const job = { id: "job_0246", kind: "export", state: "completed", stages: [{ name: "bundle", config: { remote_run_id: RR }, metrics: { train_rows: 7893, validation_rows: 64 } }] } as unknown as Job;
    wrap(<ExportResult job={job} />);
    const download = await screen.findByRole("link", { name: /Download bundle/ });
    expect(download).toHaveAttribute("href", `/api/v1/bundles/${RR}/download`);
    expect(screen.getByText(`${RR}.zip`)).toBeInTheDocument();
    expect(screen.getByText(/7,893 train and 64 validation images/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Models → Import LoRA/ })).toHaveAttribute("href", `/models?import=${RR}`);
  });
});

describe("SCR-11, Import LoRA…", () => {
  test("test_IMG_1_4_the_dialog_lists_the_bundles_waiting_and_the_last_refusal", async () => {
    stubApi({
      "/api/v1/remote-runs": { items: [
        { id: RR, state: "exported", dataset: "coco10k", dataset_version_id: "ds_7d02e9b14c3a", config: { rank: 8 }, created_at: "2026-12-04T15:20:00Z", bundle_bytes: 482_000_000, refusal: null },
        { id: "rr_e81d3b06c7aa", state: "refused", dataset: "coco10k", dataset_version_id: "ds_7d02e9b14c3a", config: { rank: 16 }, created_at: "2026-12-02T15:20:00Z", bundle_bytes: 482_000_000, refusal: { reason: "unknown_bundle", detail: "That output.zip belongs to rr_3c91d07a5e12.", suggested_action: "Upload this bundle's own result." } },
        { id: "rr_000000000000", state: "imported", dataset: "coco1k", dataset_version_id: "ds_x", config: {}, created_at: "2026-12-01T10:00:00Z", bundle_bytes: 1, refusal: null },
      ] },
    });
    wrap(<ImportDialog open onOpenChange={() => undefined} focusId={RR} />);
    const list = await screen.findByRole("list", { name: "Bundles waiting for a result" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(2);
    expect(within(list).getByRole("button", { name: `Upload output.zip for ${RR}` })).toBeInTheDocument();
    expect(within(list).getByText(/Upload again/)).toBeInTheDocument();
    expect(within(list).getByText("unknown_bundle")).toBeInTheDocument();
  });

  test("test_IMG_1_4_with_nothing_waiting_the_dialog_says_how_to_export", async () => {
    stubApi({ "/api/v1/remote-runs": { items: [] } });
    wrap(<ImportDialog open onOpenChange={() => undefined} />);
    expect(await screen.findByText("No bundle is waiting for a result.")).toBeInTheDocument();
  });
});
