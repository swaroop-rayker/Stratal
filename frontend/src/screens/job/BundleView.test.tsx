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

describe("M14b, the Colab notebook and the drop folder (M14b-sheet_v1 frames A and B)", () => {
  test("test_IMG_1_4_AC2_a_finished_export_offers_the_notebook_and_the_drop_folder", async () => {
    stubApi({
      [`/api/v1/remote-runs/${RR}`]: { id: RR, bundle_bytes: 72_579_992, bundle_sha256: "3b80".padEnd(60, "0") + "3342", downloadable: true, config: { epochs: 1 }, state: "exported" },
      "/api/v1/remote-runs": { items: [], drop_folder: ".\\imports" },
    });
    const job = { id: "job_0280", kind: "export", state: "completed", stages: [{ name: "bundle", config: { remote_run_id: RR }, metrics: { train_rows: 788, validation_rows: 64 } }] } as unknown as Job;
    wrap(<ExportResult job={job} />);
    const notebook = await screen.findByRole("link", { name: /Colab notebook/ });
    expect(notebook).toHaveAttribute("href", `/api/v1/bundles/${RR}/colab.ipynb`);
    expect(notebook).toHaveAttribute("download", `${RR}-colab.ipynb`);
    expect(notebook).not.toHaveClass("primary");
    expect(screen.getByRole("link", { name: /Download bundle/ })).toHaveClass("primary");
    expect(await screen.findAllByText(".\\imports")).not.toHaveLength(0);
    expect(screen.getByRole("button", { name: "Copy the drop folder's path" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /On Colab, with the notebook/ })).toBeInTheDocument();
    expect(screen.getByText(/Runtime → Run all/)).toBeInTheDocument();
  });

  test("test_IMG_1_4_AC2_a_purged_bundle_offers_no_notebook", async () => {
    stubApi({
      [`/api/v1/remote-runs/${RR}`]: { id: RR, bundle_bytes: 1, bundle_sha256: "0".repeat(64), downloadable: false, config: {}, state: "exported" },
      "/api/v1/remote-runs": { items: [], drop_folder: ".\\imports" },
    });
    const job = { id: "job_0280", kind: "export", state: "completed", stages: [{ name: "bundle", config: { remote_run_id: RR }, metrics: {} }] } as unknown as Job;
    wrap(<ExportResult job={job} />);
    expect(await screen.findByText(/deleted by the purge: export again/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Colab notebook/ })).not.toBeInTheDocument();
  });

  test("test_IMG_1_4_AC2_the_dialog_shows_a_pickup_and_a_refused_dropped_file", async () => {
    stubApi({
      "/api/v1/remote-runs": {
        drop_folder: ".\\imports",
        items: [
          { id: "rr_5a0e7c21b9f4", state: "exported", dataset: "coco1k", dataset_version_id: "ds_5eb29915668d", config: { rank: 4 }, created_at: "2026-12-03T10:00:00Z", bundle_bytes: 51_000_000, refusal: null,
            importing: { job_id: "job_0290", source: "drop_folder", dropped: "rr_5a0e7c21b9f4-output.zip", step: 6, total: 8 } },
          { id: "rr_e81d3b06c7aa", state: "refused", dataset: "coco10k", dataset_version_id: "ds_7d02e9b14c3a", config: { rank: 16 }, created_at: "2026-12-02T15:20:00Z", bundle_bytes: 482_000_000, importing: null,
            refusal: { reason: "shape_mismatch", detail: "The tensors are a rank-8 LoRA; this bundle trains rank 16.", suggested_action: "Train the bundle as exported.", source: "drop_folder", dropped: "rr_e81d3b06c7aa-output.zip" } },
        ],
      },
    });
    wrap(<ImportDialog open onOpenChange={() => undefined} />);
    const list = await screen.findByRole("list", { name: "Bundles waiting for a result" });
    expect(screen.getByText(/Save the result into the drop folder/)).toBeInTheDocument();
    const [picking, refused] = within(list).getAllByRole("listitem") as [HTMLElement, HTMLElement];
    expect(within(picking).getByRole("status")).toHaveTextContent("Importing from the drop folder: rr_5a0e7c21b9f4-output.zip · check 6 of 8");
    expect(within(picking).getByRole("link", { name: "Open the import job job_0290" })).toHaveAttribute("href", "/jobs/job_0290");
    expect(within(picking).queryByRole("button", { name: /Upload/ })).not.toBeInTheDocument();
    expect(within(refused).getByRole("alert")).toHaveTextContent(/The dropped file was refused: shape_mismatch\..*It is in \.\\imports\\refused\\ with the reason beside it\./);
    expect(within(refused).getByText(/Upload again/)).toBeInTheDocument();
  });
});
