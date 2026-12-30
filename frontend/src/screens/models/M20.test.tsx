// M20 Vitest tests: REG-1.6 (AddExternalModelDrawer), EVAL-1.5 (AdapterEvalView),
// RUN-1.13 (builder LoRA toggle), ML-1.6 (classical continuation), REG-1.7 (Answer seq2seq),
// and RUN-1.12 (FineTuneRun adapter schema & request builder).
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, test, vi } from "vitest";

import { requestOf, SECTIONS } from "../build/FineTuneRun";
import { StartFromCard } from "../build/FineTune";
import { AdapterEvalView } from "./AdapterEvalCard";
import { AddExternalModelDrawer } from "./AddExternalModelDrawer";
import { Answer } from "./TryValues";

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

describe("M20 UI components", () => {
  test("test_REG_1_6_add_external_model_drawer_tabs_and_local_scan", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/pretrained-models/local-folders")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              items: [
                {
                  root: "local-models",
                  folder_name: "my-distilbert",
                  suggested_name: "my-distilbert",
                  family: "distilbert",
                  role: "encoder_base",
                  licence: "Apache-2.0",
                  total_bytes: 268_000_000,
                  weight_bytes: 267_000_000,
                  file_count: 5,
                  vram_estimate_mb: 620,
                  fits_nfr1: true,
                  refusal_reason: null,
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(new Response("{}", { status: 200 }));
    });

    wrap(<AddExternalModelDrawer open onOpenChange={() => {}} />);

    expect(screen.getByRole("tab", { name: /Local folder/i })).toBeTruthy();
    expect(screen.getByRole("tab", { name: /Browse PC folder/i })).toBeTruthy();
    expect(screen.getByRole("tab", { name: /Hugging Face online/i })).toBeTruthy();

    await waitFor(() => {
      expect(screen.getByText("my-distilbert")).toBeTruthy();
      expect(screen.getByText("encoder_base")).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("tab", { name: /Browse PC folder/i }));
    expect(screen.getByText(/Pick model folder from PC/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("tab", { name: /Hugging Face online/i }));
    expect(screen.getByLabelText(/Hugging Face repository ID/i)).toBeTruthy();
  });

  test("test_EVAL_1_5_adapter_eval_card_renders_delta_ci_and_untrained_note", () => {
    wrap(
      <AdapterEvalView
        report={{
          task: "classification",
          primary_metric: "macro_f1",
          higher_is_better: true,
          rows: 100,
          base: { macro_f1: 0.42 },
          adapter: { macro_f1: 0.89 },
          delta: 0.47,
          ci_95: [0.39, 0.54],
          better: 52,
          same: 44,
          worse: 4,
          improved: true,
          base_head_untrained: true,
        }}
      />,
    );

    expect(screen.getByText("Improved")).toBeTruthy();
    expect(screen.getByText(/\+0\.4700/)).toBeTruthy();
    expect(screen.getByText(/freshly initialised/i)).toBeTruthy();
    expect(screen.getByRole("img", { name: /Better 52, same 44, worse 4/i })).toBeTruthy();
  });

  test("test_RUN_1_12_finetune_run_adapter_shape_builds_request", () => {
    expect(SECTIONS.adapter.length).toBeGreaterThanOrEqual(3);
    const req = requestOf(
      "adapter",
      { rank: 8, alpha: 16, batch_size: 16, epochs: 3, precision: "bf16" },
      null,
      "encoder",
      "distilbert-base-uncased",
    );
    expect(req.base).toBe("distilbert-base-uncased");
    expect(req.rank).toBe(8);
  });

  test("test_RUN_1_13_builder_lora_toggle_enables_only_above_1m_params", () => {
    const onLora = vi.fn();
    const fakeParent = {
      id: "mv_000000000001",
      lineage_id: "ml_1",
      lineage_name: "BigMLP",
      state: "trained" as const,
      weights_status: "present" as const,
      weights_bytes: 5_000_000,
      weights_deleted_by_job_id: null,
      config: {},
      metrics: {},
      dataset_version_id: "ds_1",
      job_id: "job_1",
      created_at: "2026-12-30T00:00:00Z",
      trained_at: "2026-12-30T00:00:00Z",
      parent_version_id: null,
      children: [],
      config_hash: "abc",
      retention_reason: "latest",
      retention_action: "keep" as const,
      is_latest: true,
      job_state: "completed" as const,
      main_metric: 0.9,
      weights_path: null,
      pinned: false,
      note: null,
      study_id: null,
      remote_run_id: null,
      weights_kind: "full" as const,
      base_model: null,
      history: [],
      weights_deleted_at: null,
    };
    const fakeVal = {
      parent_version_id: "mv_000000000001",
      checks: [],
      lineage: null,
      freeze_problems: [],
      trainable_parameters: 100,
      frozen_parameters: 0,
      memory: null,
    };

    const { rerender } = wrap(
      <StartFromCard
        fineTune
        onMode={() => {}}
        parent={fakeParent}
        candidates={[]}
        candidatesLoading={false}
        onPick={() => {}}
        resetHead={false}
        onReset={() => {}}
        validation={fakeVal}
        validating={false}
        headText="output"
        isStudy={false}
        classical={false}
        serverError={undefined}
        version="ds_1"
        builderLora={null}
        onBuilderLora={onLora}
        totalParams={500_000}
      />,
    );
    const smallBtn = screen.getByRole<HTMLButtonElement>("button", { name: /LoRA adapter/i });
    expect(smallBtn.disabled).toBe(true);

    const qc = new QueryClient();
    rerender(
      <QueryClientProvider client={qc}>
        <MemoryRouter>
          <StartFromCard
            fineTune
            onMode={() => {}}
            parent={fakeParent}
            candidates={[]}
            candidatesLoading={false}
            onPick={() => {}}
            resetHead={false}
            onReset={() => {}}
            validation={fakeVal}
            validating={false}
            headText="output"
            isStudy={false}
            classical={false}
            serverError={undefined}
            version="ds_1"
            builderLora={null}
            onBuilderLora={onLora}
            totalParams={2_000_000}
          />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    const bigBtn = screen.getByRole<HTMLButtonElement>("button", { name: /LoRA adapter/i });
    expect(bigBtn.disabled).toBe(false);
    fireEvent.click(bigBtn);
    expect(onLora).toHaveBeenCalledWith(expect.objectContaining({ rank: 8, alpha: 16 }));
  });

  test("test_ML_1_6_classical_continuation_card_shows_warm_start_badge", () => {
    wrap(
      <StartFromCard
        fineTune
        onMode={() => {}}
        parent={null}
        candidates={[
          {
            id: "mv_000000000002",
            lineageId: "ml_2",
            lineageName: "random_forest",
            datasetVersion: "ds_1",
            metric: 0.91,
            present: true,
            trainedAt: "2026-12-30T00:00:00Z",
            jobId: "job_2",
          },
        ]}
        candidatesLoading={false}
        onPick={() => {}}
        resetHead={false}
        onReset={() => {}}
        validation={null}
        validating={false}
        headText=""
        isStudy={false}
        classical
        serverError={undefined}
        version="ds_1"
        classicalInitFrom="mv_000000000002"
        onClassicalInitFrom={() => {}}
        classicalInfo={{
          continuation_mode: "warm_start",
          continuation_reason: "Reusing parent's 10 trees and growing 15 additional trees.",
        }}
      />,
    );
    expect(screen.getByText("warm_start")).toBeTruthy();
    expect(screen.getByText(/Reusing parent's 10 trees/i)).toBeTruthy();
  });

  test("test_REG_1_7_answer_renders_seq2seq_adapter_output_text", () => {
    wrap(
      <Answer
        result={
          {
            version_id: "mv_000000000003",
            lineage_id: "ml_3",
            device: "gpu",
            fallback_reason: null,
            task: "translation",
            text: "नमस्ते दुनिया",
            load_ms: 120,
            total_ms: 180,
          } as never
        }
        truth={null}
        target={null}
      />,
    );
    expect(screen.getByText("नमस्ते दुनिया")).toBeTruthy();
  });
});
