// TRANS-1.2's screens (M15-sheets_v1 frames C, D, E and G): the Train a model drawer's
// translation kinds on a parallel-text split, SCR-09's fine-tune setup with its estimate,
// SCR-04's reading of a seq2seq run's events, and SCR-11's translation report.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import type { StreamEvent } from "../../api/client";
import { stubApi } from "../../test/api";
import { FakeSource } from "../../test/eventsource";
import { deriveLora } from "../job/LoraView";
import { differing, TranslateReport } from "../models/TranslateReport";
import { RunScreen } from "./RunScreen";
import { TrainDrawer } from "./TrainDrawer";

const SPLIT = "ds_9acf9ce02c78";
const TYPES = [
  { name: "parallel_text", title: "Parallel text", input_kind: null, families: [], default_metrics: ["bleu", "chrf"], trainable: false, note: "Sentence pairs in two languages, for translation." },
];
const ENDS = {
  version_id: SPLIT, dataset_type: "parallel_text", input: null, input_text: null, output_size: null, classes: [], families: [],
  trainable: false, problem: "Parallel text is not trained by the builder.",
};
const VERSION = {
  version_id: SPLIT, dataset: "iitb50k", stage: "split", dtype: "parallel_text", row_count: 53_029, counts: {},
  languages: { source: "en", target: "hi" }, created_at: "2026-12-11T16:12:00Z",
};
const marian = (pulled: boolean) => ({
  name: "opus-mt-en-hi", display: "MarianMT en→hi", role: "translator", uses: "", stops: "", repo_id: "Helsinki-NLP/opus-mt-en-hi",
  revision: "43211ff5af2aad1a5da49a7017bf790346dc0eef", licence: "CC-BY-4.0", purpose: "", catalog_bytes: 300_000_000, weights_bytes: 300_000_000,
  files: 9, pulled, pulled_at: null, disk_bytes: 0, pull_command: "python -m stratal.cli models pull opus-mt-en-hi",
});
const ESTIMATE = {
  parent_version_id: null, checks: [], lineage: { id: "ml_1", name: "MarianMT en→hi · LoRA · iitb50k", joins: false }, freeze_problems: [],
  trainable_parameters: 1_179_648, frozen_parameters: 0, memory: null,
  seq2seq: {
    base: "opus-mt-en-hi", base_revision: "43211ff5af2aad1a5da49a7017bf790346dc0eef", family: "marian", source_lang: "en", target_lang: "hi",
    train_rows: 49_170, validation_rows: 500, test_rows: 2_506, steps: 3_073, trainable_parameters: 1_179_648, adapter_bytes: 4_722_688,
    step_seconds: 0.094, seconds: 312, vram_estimate_mb: 2700, report_seconds: 120,
  },
};
const SCHEMA = {
  type: "object",
  properties: {
    rank: { enum: [4, 8, 16, 32], default: 16, type: "integer" },
    alpha: { type: "integer", default: 16, minimum: 1, maximum: 128 },
    epochs: { type: "integer", default: 1, minimum: 1, maximum: 10 },
    learning_rate: { type: "number", default: 0.0005 },
    batch_size: { type: "integer", default: 16, minimum: 1, maximum: 16 },
    max_tokens: { type: "integer", default: 128, minimum: 32, maximum: 256 },
    seed: { anyOf: [{ type: "integer" }, { type: "null" }], default: null },
    dropout: { type: "number", default: 0 },
    warmup_steps: { type: "integer", default: 100 },
    validate_every_steps: { type: "integer", default: 500 },
    checkpoint_every_steps: { type: "integer", default: 1000 },
    checkpoint_every_s: { type: "integer", default: 300 },
  },
};

function routes(pulled = true) {
  return {
    "/api/v1/dataset-types": TYPES,
    "/api/v1/datasets": { items: [{ slug: "iitb50k" }], next_cursor: null },
    "/api/v1/datasets/iitb50k/versions": { items: [VERSION], next_cursor: null },
    [`/api/v1/versions/${SPLIT}`]: VERSION,
    "/api/v1/model-specs/validate": { dataset: ENDS, report: null },
    "/api/v1/pretrained-models": { items: [marian(pulled)] },
    "/api/v1/config/schemas/seq2seq": SCHEMA,
    "/api/v1/jobs/validate": ESTIMATE,
    "/api/v1/system": { vram_total_mb: 6141, vram_cap_fraction: 0.85 },
    "/api/v1/jobs": { id: "job_0305", items: [], next_cursor: null, counts: {} },
  };
}

function renderAt(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter(
    [
      { path: "/models", element: <TrainDrawer open version={SPLIT} onOpenChange={() => undefined} /> },
      { path: "/runs/new", element: <RunScreen /> },
      { path: "/jobs/:jobId", element: <p>SCR-04</p> },
    ],
    { initialEntries: [path] },
  );
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  return router;
}

beforeEach(() => { FakeSource.install(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("TRANS-1.2 screens", () => {
  test("test_TRANS_1_2_the_drawer_offers_the_fine_tune_on_a_parallel_split", async () => {
    stubApi(routes());
    const router = renderAt("/models");
    const kinds = await screen.findByRole("group", { name: "What kind of model?" });
    const fine = await within(kinds).findByRole("radio", { name: /Translation fine-tune/ });
    await waitFor(() => { expect(fine).toBeChecked(); });
    expect(within(kinds).getByRole("radio", { name: /Network/ })).toBeDisabled();
    expect(kinds).toHaveTextContent("Sentence pairs are not trained by the builder.");
    expect(within(kinds).getByRole("radio", { name: /Seq2seq from scratch/ })).toBeDisabled();
    expect(within(kinds).queryByRole("radio", { name: /Image LoRA/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Set up the run/ }));
    await waitFor(() => { expect(router.state.location.search).toBe(`?version=${SPLIT}&kind=seq2seq`); });
  });

  test("test_TRANS_1_2_a_missing_base_greys_the_fine_tune_with_its_pull_command", async () => {
    stubApi(routes(false));
    renderAt("/models");
    const kinds = await screen.findByRole("group", { name: "What kind of model?" });
    await waitFor(() => { expect(within(kinds).getByRole("radio", { name: /Translation fine-tune/ })).toBeDisabled(); });
    expect(kinds).toHaveTextContent("Download opus-mt-en-hi first");
    expect(kinds).toHaveTextContent("python -m stratal.cli models pull opus-mt-en-hi");
  });

  test("test_TRANS_1_2_scr09_shows_the_estimate_and_starts_the_run", async () => {
    const calls = stubApi(routes());
    const router = renderAt(`/runs/new?version=${SPLIT}&kind=seq2seq`);
    expect(await screen.findByRole("heading", { name: "New translation fine-tune" })).toBeInTheDocument();
    const estimate = await screen.findByRole("complementary", { name: "Estimate" });
    await within(estimate).findByText(/3,073 steps/);
    expect(estimate).toHaveTextContent("Fits under the cap.");
    expect(estimate).toHaveTextContent("A translation report (base against this adapter on the 2,506 test pairs)");
    expect(screen.getByText("1.18 M")).toBeInTheDocument();
    expect(screen.getByText("en → hi")).toHaveClass("m15-lang");
    fireEvent.click(within(estimate).getByRole("button", { name: /Start run/ }));
    await waitFor(() => { expect(router.state.location.pathname).toBe("/jobs/job_0305"); });
    const posted = calls.find((c) => c.method === "POST" && c.url.pathname === "/api/v1/jobs");
    expect(posted?.body).toMatchObject({ kind: "train", dataset_version: SPLIT, seq2seq: { rank: 16, batch_size: 16, max_tokens: 128 } });
  });

  test("test_TRANS_1_2_scr04_reads_a_seq2seq_runs_events", () => {
    const event = (substage: string, metrics: Record<string, unknown>, step: number | null = null) =>
      ({ id: 1, ts: "2026-12-12T10:00:00Z", job_id: "job_0305", stage: "seq2seq", substage, level: "INFO", step, total: 3073, message: "", metrics }) as unknown as StreamEvent;
    const data = deriveLora([
      event("setup", { trainable_parameters: 1_179_648, total_steps: 3073 }),
      event("validate", { base_val_loss: 3.27 }),
      event("train", { loss: 3.1, learning_rate: 5e-4, step_s: 0.094 }, 100),
      event("validate", { val_loss: 2.91, base_val_loss: 3.27, step: 1000 }),
      event("finish", { adapter_bytes: 4_722_688, model_version_id: "mv_7c21a0e94b33" }),
    ], "seq2seq");
    expect(data.base).toBe(3.27);
    expect(data.val).toEqual([[0, 3.27], [1000, 2.91]]);
    expect(data.updateS).toEqual([0.094]);
    expect(data.versionId).toBe("mv_7c21a0e94b33");
    expect(deriveLora([event("train", { loss: 1 }, 1)], "lora").train).toEqual([]);
  });

  test("test_TRANS_1_2_the_report_shows_the_verdict_and_underlines_differences", async () => {
    expect(differing("आपकी कार में एक ब्लैक बॉक्स?", "अपनी कार में एक ब्लैक बॉक्स?").filter((w) => w.differs).map((w) => w.word)).toEqual(["आपकी"]);
    const report = {
      split_version_id: SPLIT, base: "opus-mt-en-hi", base_revision: "43211ff", source_lang: "en", target_lang: "hi", pairs: 2507, decoding: "beam 4, deterministic",
      systems: [
        { name: "base", label: "MarianMT en→hi (base)", version_id: null, bleu: 10.85, chrf: 32.9, bleu_vs_base: null, chrf_vs_base: null, better: 0, same: 0, worse: 0 },
        { name: "mv_7c21a0e94b33", label: "LoRA", version_id: "mv_7c21a0e94b33", bleu: 11.95, chrf: 35.9, bleu_vs_base: { difference: 1.1, low: 0.71, high: 1.52, verdict: "better" }, chrf_vs_base: null, better: 1104, same: 687, worse: 716 },
      ],
      bleu_signature: "nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0", chrf_signature: "",
      examples: [{ index: 0, row_key: "test#1", gain: 12, source: "A black box in your car?", reference: "आपकी कार में ब्लैक बॉक्स?", outputs: { base: "अपनी कार में एक ब्लैक बॉक्स?", mv_7c21a0e94b33: "आपकी कार में एक ब्लैक बॉक्स?" } }],
    };
    stubApi({
      "/api/v1/model-versions/mv_7c21a0e94b33/reports": { items: [{ id: 41, version_id: SPLIT, kind: "translate_compare", review_session_id: null, job_id: "job_0306", model_version_id: "mv_7c21a0e94b33", created_at: "2026-12-12T10:00:00Z", report }], building: null },
    });
    render(<QueryClientProvider client={new QueryClient()}><TranslateReport versionId="mv_7c21a0e94b33" canBuild /></QueryClientProvider>);
    const section = await screen.findByRole("region", { name: "Translation report" });
    expect(section).toHaveTextContent("2,507 test pairs · sacreBLEU · report 41");
    expect(within(section).getByText("clearly better")).toBeInTheDocument();
    expect(section).toHaveTextContent("+1.10 (+0.71 to +1.52)");
    expect(within(section).getByRole("img", { name: /zero is outside it/ })).toBeInTheDocument();
    expect(section).toHaveTextContent("better 1,104same 687worse 716");
    const underlined = [...section.querySelectorAll(".m15-ex u")].map((u) => u.textContent);
    expect(underlined).toEqual(["अपनी", "आपकी"]);
  });
});
