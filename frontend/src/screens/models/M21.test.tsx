// M21 Vitest tests: RUN-1.14 (BundleView format-2 + pack_export), REG-1.8 (ImportDialog 3-tab
// folder import + empty/unsafe states), EVAL-1.6 (AdapterEvalView Computed remotely + spot-check),
// RUN-1.15 (RemoteInferProvenanceBanner + PredictRemotelyDrawer), DATA-1.6 (DataPacksBar +
// RemoteModelActions Export weights pack & remote-only guidance).
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, test, vi } from "vitest";

import type { Job } from "../../api/client";
import { ExportResult, ImportView } from "../job/BundleView";
import { DataPacksBar, RemoteInferProvenanceBanner } from "../version/RemoteDatasetPanels";
import type { Version } from "../version/rows";
import { AdapterEvalView } from "./AdapterEvalCard";
import { ImportDialog } from "./ImportDialog";
import { inferBundleFamily, RemoteModelActions } from "./RemoteModelActions";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function wrap(ui: React.ReactNode) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("M21 Remote Compute UI", () => {
  test("test_EVAL_1_6_adapter_eval_view_shows_computed_remotely_and_spot_check", () => {
    wrap(
      <AdapterEvalView
        report={{
          task: "classification",
          rows_scored: 1000,
          metrics: { n: 1000, accuracy: 0.941, macro_f1: 0.939 },
          provenance: {
            computed_remotely: true,
            recomputed_locally: true,
            remote_run_id: "rr_5a19f083d2c4",
            gpu: "Tesla T4",
            precision: "fp16",
            spot_check: {
              status: "passed",
              sample_size: 16,
              matched_count: 16,
              max_abs_diff: 0.006,
            },
          },
        }}
      />,
    );

    expect(screen.getByText("Computed remotely")).toBeTruthy();
    expect(screen.getByText(/Spot-check passed \(16\/16\)/)).toBeTruthy();
    expect(screen.getByText(/Tesla T4/)).toBeTruthy();
    expect(screen.getByText(/0\.9410/)).toBeTruthy();
  });

  test("test_EVAL_1_6_adapter_eval_view_shows_skipped_spot_check_for_oversized_model", () => {
    wrap(
      <AdapterEvalView
        report={{
          task: "loss",
          rows_scored: 750,
          metrics: { n: 750, mean_loss: 1.412, perplexity: 4.104 },
          provenance: {
            computed_remotely: true,
            recomputed_locally: true,
            gpu: "Tesla T4",
            precision: "fp16",
            spot_check: { status: "skipped_too_large_for_local", reason: "estimated_vram_mb > 5100" },
          },
        }}
      />,
    );

    expect(screen.getByText("Computed remotely")).toBeTruthy();
    expect(screen.getByText(/Not spot-checked/)).toBeTruthy();
  });

  test("test_REG_1_8_import_dialog_folder_tab_lists_and_imports_in_place", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/remote-runs")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({ items: [], drop_folder: ".\\imports", remote_folder: ".\\remote" }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url.includes("/api/v1/bundles/remote-folders")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              remote_folder: ".\\remote",
              items: [
                {
                  id: "rr_91c4e208b3a1",
                  files: 3,
                  total_bytes: 1_500_000_000,
                  safe: true,
                  warning: null,
                  remote_run_state: "exported",
                  kind: "train",
                  family: "builder",
                  dataset: "cifar",
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url.includes("/api/v1/bundles/rr_91c4e208b3a1/import-folder") && init?.method === "POST") {
        return Promise.resolve(
          new Response(JSON.stringify({ id: "job_9001" }), {
            status: 202,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      return Promise.resolve(new Response("{}", { status: 200 }));
    });

    wrap(<ImportDialog open onOpenChange={() => {}} />);
    const folderTab = screen.getByRole("tab", { name: /Folder \(.*unlimited\)/ });
    fireEvent.click(folderTab);

    await waitFor(() => {
      expect(screen.getByText(/rr_91c4e208b3a1/)).toBeTruthy();
    });

    const importBtn = screen.getByRole("button", { name: /Import folder in place/ });
    fireEvent.click(importBtn);
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/v1/bundles/rr_91c4e208b3a1/import-folder",
        expect.objectContaining({ method: "POST" }),
      );
    });
  });

  test("test_RUN_1_15_and_DATA_1_6_remote_infer_banner_and_packs_bar", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/packs")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              items: [
                {
                  id: "pk_41a8e7c20b9f",
                  kind: "data",
                  dataset_version_id: "ds_f91e30b4c102",
                  model_version_id: null,
                  external_model_name: null,
                  pack_bytes: 18_400_000,
                  pack_sha256: "a".repeat(64),
                  downloadable: true,
                  manifest_summary: {},
                  export_job_id: "job_01",
                  created_at: "2027-01-02T00:00:00Z",
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(new Response("{}", { status: 200 }));
    });

    const version = {
      version_id: "ds_f91e30b4c102",
      dataset: "cifar",
      stage: "remote_infer",
      parent_version_id: "ds_7d02e9b14c3a",
      row_count: 100,
      counts: { accepted: 100 },
      dtype: "labelled_images",
      config: {
        remote_run_id: "rr_82bc4190a7e1",
        model_version_id: "mv_c81a209f11de",
        gpu: "Tesla T4",
        precision: "fp16",
        spot_check: { status: "passed", matched_count: 16, sample_size: 16 },
      },
      created_at: "2027-01-02T00:00:00Z",
      created_by_job_id: "job_02",
      created_by_job_state: "completed",
      languages: null,
    } as unknown as Version;

    const onPredict = vi.fn();
    wrap(
      <>
        <RemoteInferProvenanceBanner version={version} />
        <DataPacksBar version={version} onPredictRemotely={onPredict} />
      </>,
    );

    expect(screen.getByText(/stage: remote_infer/)).toBeTruthy();
    expect(screen.getByText(/Spot-check passed \(16\/16\)/)).toBeTruthy();
    await waitFor(() => {
      expect(screen.getByText("pk_41a8e7c20b9f")).toBeTruthy();
    });
    fireEvent.click(screen.getByRole("button", { name: /Predict remotely/ }));
    expect(onPredict).toHaveBeenCalledTimes(1);
  });

  test("test_RUN_1_14_remote_model_actions_and_bundle_v2_views", () => {
    expect(inferBundleFamily("adapter", "qwen3-4b@abc", null)).toBe("qlora");
    expect(inferBundleFamily("adapter", "vit-base-patch16-224@abc", null)).toBe("vision_adapter");
    expect(inferBundleFamily("adapter", "opus-mt-en-de@abc", null)).toBe("seq2seq_adapter");
    expect(inferBundleFamily("full", null, { model: { name: "mlp" } })).toBe("builder");

    wrap(
      <RemoteModelActions
        versionId="mv_4b90d112a8ef"
        datasetVersionId="ds_a41c92e081f2"
        weightsKind="adapter"
        baseModel="qwen3-4b@abc1234"
        remoteRunId="rr_111122223333"
        metrics={{ gpu: "Tesla T4", smoke_skipped: "exceeds_local_vram" }}
        config={{}}
        usable
      />,
    );
    expect(screen.getByText(/Remote-only/)).toBeTruthy();
    expect(screen.getByRole("button", { name: /Score remotely/ })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Predict remotely/ })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Export weights pack/ })).toBeTruthy();
  });

  test("test_RUN_1_14_bundle_view_renders_pack_export_and_remote_import_infer", () => {
    const packJob = {
      id: "job_pk1",
      kind: "export",
      state: "completed",
      stages: [
        {
          name: "pack_export",
          status: "completed",
          config: { pack_id: "pk_aabbccddeeff", kind: "data" },
          metrics: { pack_id: "pk_aabbccddeeff", pack_bytes: 5_000_000, files: 12 },
        },
      ],
    } as unknown as Job;

    const inferImportJob = {
      id: "job_imp1",
      kind: "import",
      state: "completed",
      stages: [
        {
          name: "remote_import",
          status: "completed",
          config: { remote_run_id: "rr_aabbccddeeff" },
          metrics: {
            kind: "infer",
            output_dataset_version_id: "ds_998877665544",
            rows_scored: 250,
            gpu: "Tesla T4",
            spot_check_status: "passed",
          },
        },
      ],
    } as unknown as Job;

    wrap(
      <>
        <ExportResult job={packJob} />
        <ImportView job={inferImportJob} events={[]} />
      </>,
    );
    expect(screen.getByText(/pk_aabbccddeeff\.zip/)).toBeTruthy();
    expect(screen.getByText(/ds_998877665544/)).toBeTruthy();
    expect(screen.getByText(/stage: remote_infer/)).toBeTruthy();
  });
});
