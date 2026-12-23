// SCR-09's fine-tune (SCREENS v11; mockup M15-finetune_v1 frames B–E, G2 2026-12-23;
// ADR-0028 Addendum C, ADR-0014 Addendum C; RUN-1.10.AC4, TRANS-1.2, LLM-5.1): the three
// steps, the refusals with their reasons, the settings with their defaults, continuing an
// adapter with its settings locked, and the start. ADR-0028 Addendum D: NLLB-200 as a LoRA
// base, and "Trained here" (a seq2seq model from scratch continued, a network sent to its page).
import type { RJSFSchema } from "@rjsf/utils";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, describe, expect, test, vi } from "vitest";

import { stubApi } from "../../test/api";
import { defaultsOf, requestOf } from "./FineTuneRun";
import { RunScreen } from "./RunScreen";
import { TrainDrawer } from "./TrainDrawer";

const PAIRS = "ds_9acf9ce02c78";
const KANNADA = "ds_b2944365c8cd";
const DOLLY = "ds_5f7730b1d682";
const ADAPTER = "mv_35a72544e8d0";
const SCRATCH = "mv_e1c4985e44c7";
const NETWORK = "mv_4b1f0c2d9a77";

const lora = (shape: string) => ({ method: "lora", allowed: true, shape, reason: null });
const BASES = {
  items: ([
    {
      name: "opus-mt-en-hi", display: "MarianMT English→Hindi", family: "marian", group: "translation", pulled: true,
      pull_command: "docker compose run --rm dev python -m stratal.cli models pull opus-mt-en-hi", weights_bytes: 305_801_816,
      data: "parallel_text", directions: [["en", "hi"]],
      methods: [lora("seq2seq"), { method: "qlora", allowed: false, shape: null, reason: "The base is 0.3 GB in fp32, so 4-bit saves almost nothing." }],
      lineages: [{ lineage_id: "ml_3722b6fa7e61", name: "MarianMT en→hi · LoRA · iitb50k", method: "lora", versions: [
        { version_id: ADAPTER, created_at: "2026-12-12T13:33:41Z", dataset_version_id: PAIRS, rank: 32, epochs: 1, metric: "val_loss", value: 3.99, parent_version_id: "mv_8b80c4b8b053" },
      ] }],
    },
    {
      name: "nllb-200-distilled-600m", display: "NLLB-200 distilled 600M", family: "nllb", group: "translation", pulled: true,
      pull_command: "x", weights_bytes: 2_460_355_912, data: "parallel_text", directions: [], languages: ["en", "hi", "kn", "ta"],
      note: "On IITB, LoRA lowered NLLB's BLEU from 23.46 to 22.55 (S-17b).",
      methods: [lora("seq2seq"), { method: "qlora", allowed: false, shape: null, reason: "S-17b: 4-bit saves 0.5 GB on the base but not at the peak." }],
      lineages: [],
    },
    {
      name: "qwen3-1.7b", display: "Qwen3-1.7B (bf16 safetensors)", family: "qwen", group: "language", pulled: true,
      pull_command: "x", weights_bytes: 4_063_515_592, data: "instruction_pairs", directions: [],
      methods: [{ method: "lora", allowed: false, shape: null, reason: "About 7.0 GB at the defaults: the 16-bit weights alone are 3.8 GB. Over the 5.1 GB cap." }, { method: "qlora", allowed: true, shape: "qlora", reason: null }],
      lineages: [],
    },
    {
      name: "sd-1.5", display: "Stable Diffusion 1.5 (fp16)", family: "sd", group: "images", pulled: false,
      pull_command: "docker compose run --rm dev python -m stratal.cli models pull sd-1.5", weights_bytes: 2_132_605_510, data: "image_caption", directions: [],
      methods: [{ method: "lora", allowed: false, shape: null, reason: "Download Stable Diffusion 1.5 (fp16) first." }, { method: "qlora", allowed: false, shape: null, reason: "Not offered." }],
      lineages: [],
    },
    {
      name: "ml_42b6a576c07b", display: "Seq2seq from scratch · iitb50k", family: "scratch", group: "trained", pulled: true,
      pull_command: "", weights_bytes: 0, data: "parallel_text", directions: [["en", "hi"]], task: "translation",
      methods: [{ method: "continue", allowed: true, shape: "scratch", reason: null }],
      lineages: [{ lineage_id: "ml_42b6a576c07b", name: "Seq2seq from scratch · iitb50k", method: "continue", versions: [
        { version_id: SCRATCH, created_at: "2026-12-20T10:00:00Z", dataset_version_id: PAIRS, rank: null, epochs: 5, metric: "val_loss", value: 4.12, parent_version_id: null },
      ] }],
    },
    {
      name: "ml_81bd4b2d4518", display: "tabular_mlp · bangalore-housing-prices", family: "network", group: "trained", pulled: true,
      pull_command: "", weights_bytes: 0, data: "", directions: [], task: "regression",
      methods: [{ method: "full", allowed: true, shape: "network", reason: null }],
      lineages: [{ lineage_id: "ml_81bd4b2d4518", name: "tabular_mlp · bangalore-housing-prices", method: "full", versions: [
        { version_id: NETWORK, created_at: "2026-12-01T10:00:00Z", dataset_version_id: "ds_1", rank: null, epochs: 20, metric: "val_rmse", value: 0.41, parent_version_id: null },
      ] }],
    },
  ] as Record<string, unknown>[]).map((b) => ({ languages: [], note: null, task: null, ...b })),
};
const split = (id: string, dataset: string, dtype: string, train: number, languages: { source: string; target: string } | null) => ({
  version_id: id, dataset, stage: "split", dtype, row_count: train + 20, created_at: "2026-12-11T13:46:17Z", languages,
  counts: { split: { splits: { train: { rows: train }, val: { rows: 10 }, test: { rows: 10 } } } },
});
const SEQ2SEQ_SCHEMA = {
  type: "object",
  properties: {
    method: { enum: ["lora", "scratch"], default: "lora" },
    rank: { type: "integer", minimum: 1, maximum: 64, default: 16 },
    alpha: { type: "integer", minimum: 1, maximum: 256, default: 16 },
    target_modules: { type: "array", items: { enum: ["self_attn", "cross_attn", "feed_forward"] }, default: ["self_attn", "cross_attn"] },
    epochs: { type: "integer", minimum: 1, maximum: 50, default: 1 },
    learning_rate: { type: "number", default: 0.0005 },
    batch_size: { type: "integer", minimum: 1, maximum: 64, default: 16 },
    schedule: { enum: ["constant", "linear", "cosine"], default: "constant" },
    seed: { anyOf: [{ type: "integer" }, { type: "null" }], default: null },
    layers: { type: "integer", default: 4 },
    width: { enum: [128, 256, 512], default: 256 },
    heads: { type: "integer", default: 4 },
  },
  scratch_defaults: { learning_rate: 0.0007, schedule: "cosine" },
  nllb_defaults: { batch_size: 4 },
};
const QLORA_SCHEMA = {
  type: "object",
  properties: {
    base: { type: "string", default: "qwen3-1.7b", readOnly: true },
    quant_type: { enum: ["nf4", "fp4"], default: "nf4" },
    double_quant: { type: "boolean", default: true },
    rank: { type: "integer", minimum: 1, maximum: 64, default: 8 },
    token_budget: { type: "integer", default: 512 },
  },
};
const SEQ_ESTIMATE = {
  parent_version_id: null, checks: [], lineage: null, freeze_problems: [], trainable_parameters: 1_179_648, frozen_parameters: 0, memory: null,
  seq2seq: { method: "lora", base: "opus-mt-en-hi", base_revision: "43211ff", family: "marian", source_lang: "en", target_lang: "hi", train_rows: 49_170, validation_rows: 500, test_rows: 2506,
    steps: 3073, trainable_parameters: 1_179_648, adapter_bytes: 4_722_688, step_seconds: 0.094, seconds: 340, vram_estimate_mb: 3260, report_seconds: 120 },
};
const QLORA_ESTIMATE = (vram: number) => ({
  parent_version_id: null, checks: [], lineage: null, freeze_problems: [], trainable_parameters: 8_716_288, frozen_parameters: 0, memory: null,
  qlora: { base: "qwen3-1.7b", base_revision: "70d244c", train_rows: 11_994, test_rows: 1499, trainable_parameters: 8_716_288, adapter_bytes: 34_869_248,
    vram_estimate_mb: vram, cap_mb: 5632, fits: vram <= 5632, steps: 3280, updates: 410, step_seconds: 0.39, seconds: 1310 },
});

function routes(extra: Record<string, unknown> = {}) {
  return {
    "/api/v1/fine-tune/bases": BASES,
    "/api/v1/datasets": { items: [{ slug: "iitb50k" }, { slug: "dolly15k" }], next_cursor: null },
    "/api/v1/datasets/iitb50k/versions": { items: [split(PAIRS, "iitb50k", "parallel_text", 49_170, { source: "en", target: "hi" }), split(KANNADA, "opus100-en-kn-test", "parallel_text", 400, { source: "en", target: "kn" })], next_cursor: null },
    "/api/v1/datasets/dolly15k/versions": { items: [split(DOLLY, "dolly15k", "instruction_pairs", 11_994, null)], next_cursor: null },
    "/api/v1/config/schemas/seq2seq": SEQ2SEQ_SCHEMA,
    "/api/v1/config/schemas/qlora": QLORA_SCHEMA,
    [`/api/v1/model-versions/${ADAPTER}`]: { id: ADAPTER, config: { rank: 32, alpha: 32, target_modules: ["self_attn", "cross_attn"] } },
    [`/api/v1/model-versions/${SCRATCH}`]: { id: SCRATCH, config: { method: "scratch", layers: 3, width: 256, heads: 4 } },
    "/api/v1/system": { vram_total_mb: 6141 },
    "/api/v1/jobs/validate": (_u: URL, body: unknown) => ((body as { qlora?: unknown }).qlora ? QLORA_ESTIMATE(4614) : SEQ_ESTIMATE),
    "/api/v1/jobs": { id: "job_0400" },
    ...extra,
  };
}

function renderAt(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([
    { path: "/runs/new", element: <RunScreen /> },
    { path: "/jobs/:id", element: <p>job page</p> },
    { path: "/datasets", element: <p>datasets</p> },
  ], { initialEntries: [path] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  return router;
}

const posted = (calls: { method: string; url: URL; body: unknown }[], path: string) =>
  calls.filter((c) => c.method === "POST" && c.url.pathname === path).map((c) => c.body as Record<string, Record<string, unknown>>);

afterEach(() => { vi.unstubAllGlobals(); });

describe("SCR-09, a fine-tune", () => {
  test("test_TRANS_1_2_C1_the_three_steps_a_changed_setting_and_the_start", async () => {
    const calls = stubApi(routes());
    const router = renderAt(`/runs/new?version=${PAIRS}&kind=finetune`);
    expect(await screen.findByRole("heading", { name: "New fine-tune" })).toBeInTheDocument();
    const models = await screen.findByRole("listbox", { name: "Models" });
    await waitFor(() => { expect(within(models).getByRole("option", { name: /MarianMT English→Hindi/ })).toHaveAttribute("aria-selected", "true"); });
    expect(within(models).getByRole("option", { name: /Qwen3/ })).toHaveTextContent("Learns from instruction pairs; this split is parallel text.");
    expect(within(models).getByRole("option", { name: /NLLB/ })).not.toHaveAttribute("aria-disabled");
    expect(screen.getByText("MarianMT en→hi · LoRA · iitb50k")).toBeInTheDocument();
    const step1 = screen.getByRole("region", { name: "Step 1: the model" });
    expect(within(step1).getByRole("radio", { name: /^LoRA/ })).toBeChecked(); // chosen with the model
    expect(within(step1).getByRole("radio", { name: /QLoRA/ })).toBeDisabled();
    expect(step1).toHaveTextContent("4-bit saves almost nothing");
    fireEvent.click(screen.getByRole("button", { name: /Use this model/ }));
    expect(step1).toHaveTextContent("LoRA");

    const step2 = await screen.findByRole("region", { name: "Step 2: the dataset" });
    await waitFor(() => { expect(step2).toHaveTextContent(PAIRS); });
    const step3 = await screen.findByRole("region", { name: "Step 3: settings" });
    expect(within(step3).queryByRole("radio")).not.toBeInTheDocument();
    expect(within(step3).queryByText("layers")).not.toBeInTheDocument(); // the scratch model's only
    const rank = await within(step3).findByRole("textbox", { name: /rank/ });
    expect(rank).toHaveValue("16");
    fireEvent.change(rank, { target: { value: "32" } });
    const back = within(step3).getByRole("button", { name: "reset to 16" });
    fireEvent.click(within(step3).getByRole("checkbox", { name: "feed forward" }));

    const estimate = screen.getByRole("complementary", { name: "Estimate" });
    await within(estimate).findByText(/3,073 steps/);
    expect(estimate).toHaveTextContent("Fits under the cap.");
    fireEvent.click(back);
    fireEvent.change(rank, { target: { value: "32" } });
    await waitFor(() => { expect(within(estimate).getByRole("button", { name: /Start run/ })).toBeEnabled(); });
    fireEvent.click(within(estimate).getByRole("button", { name: /Start run/ }));
    await waitFor(() => { expect(router.state.location.pathname).toBe("/jobs/job_0400"); });
    const [job] = posted(calls, "/api/v1/jobs");
    expect(job?.dataset_version).toBe(PAIRS);
    expect(job?.seq2seq).toMatchObject({ method: "lora", rank: 32, target_modules: ["self_attn", "cross_attn", "feed_forward"] });
    expect(job?.seq2seq).not.toHaveProperty("seed");
  });

  test("test_RUN_1_10_AC4_continuing_an_adapter_keeps_its_settings", async () => {
    const calls = stubApi(routes());
    renderAt(`/runs/new?kind=finetune&model=opus-mt-en-hi&from=${ADAPTER}&version=${PAIRS}`);
    const step1 = await screen.findByRole("region", { name: "Step 1: the model" });
    await waitFor(() => { expect(step1).toHaveTextContent(`continues ${ADAPTER}`); });
    const step3 = await screen.findByRole("region", { name: "Step 3: settings" });
    const rank = await within(step3).findByRole("textbox", { name: /rank/ });
    await waitFor(() => { expect(rank).toHaveValue("32"); });
    expect(rank).toBeDisabled();
    expect(step3).toHaveTextContent(`kept from ${ADAPTER}`);
    const estimate = screen.getByRole("complementary", { name: "Estimate" });
    await within(estimate).findByText(/3,073 steps/);
    const body = posted(calls, "/api/v1/jobs/validate").at(-1);
    expect(body?.seq2seq).toMatchObject({ init_from: ADAPTER });
    expect(body?.seq2seq).not.toHaveProperty("rank");
  });

  test("test_LLM_5_1_scr09_qlora_on_instruction_pairs", async () => {
    const calls = stubApi(routes());
    renderAt(`/runs/new?version=${DOLLY}&kind=finetune`);
    const models = await screen.findByRole("listbox", { name: "Models" });
    await waitFor(() => { expect(within(models).getByRole("option", { name: /Qwen3/ })).toHaveAttribute("aria-selected", "true"); });
    const step1 = screen.getByRole("region", { name: "Step 1: the model" });
    expect(within(step1).getByRole("radio", { name: /^LoRA/ })).toBeDisabled();
    expect(step1).toHaveTextContent("Over the 5.1 GB cap.");
    expect(within(step1).getByRole("radio", { name: /QLoRA/ })).toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: /Use this model/ }));
    const step3 = await screen.findByRole("region", { name: "Step 3: settings" });
    expect(await within(step3).findByRole("combobox", { name: /quant_type/ })).toHaveValue("nf4");
    expect(within(step3).getByText("Quantisation")).toBeInTheDocument();
    const estimate = screen.getByRole("complementary", { name: "Estimate" });
    await within(estimate).findByText(/3,280 steps/);
    expect(posted(calls, "/api/v1/jobs/validate").at(-1)).toHaveProperty("qlora");
  });

  test("test_TRANS_1_2_C4_refusals_misfits_and_a_base_not_downloaded", async () => {
    stubApi(routes());
    renderAt("/runs/new?kind=finetune");
    const models = await screen.findByRole("listbox", { name: "Models" });
    fireEvent.click(within(models).getByRole("option", { name: /Stable Diffusion/ }));
    expect(await screen.findByText(/is not downloaded/)).toBeInTheDocument();
    expect(screen.getByText(/models pull sd-1.5/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Use this model/ })).toBeDisabled();
    fireEvent.click(within(models).getByRole("option", { name: /MarianMT English→Hindi/ }));
    fireEvent.click(screen.getByRole("button", { name: /Use this model/ }));
    const step2 = await screen.findByRole("region", { name: "Step 2: the dataset" });
    const rows = await within(step2).findAllByRole("row");
    const kannada = rows.find((r) => r.textContent.includes(KANNADA));
    expect(kannada).toHaveAttribute("aria-disabled", "true");
    expect(kannada).toHaveTextContent("Translates en → hi; this split is en → kn.");
    expect(within(step2).queryByText(DOLLY)).not.toBeInTheDocument();
    fireEvent.click(rows.find((r) => r.textContent.includes(PAIRS)) as HTMLElement);
    expect(await screen.findByRole("region", { name: "Step 3: settings" })).toBeInTheDocument();
  });

  test("test_LLM_5_1_C8_over_the_cap_blocks_the_start", async () => {
    stubApi(routes({ "/api/v1/jobs/validate": QLORA_ESTIMATE(6200) }));
    renderAt(`/runs/new?version=${DOLLY}&kind=finetune&model=qwen3-1.7b`);
    const estimate = await screen.findByRole("complementary", { name: "Estimate" });
    expect(await within(estimate).findByText(/Over the/)).toBeInTheDocument();
    expect(within(estimate).getByRole("button", { name: /Start run/ })).toBeDisabled();
  });

  test("test_TRANS_1_2_C1_the_request_and_defaults_helpers", () => {
    expect(defaultsOf(SEQ2SEQ_SCHEMA as RJSFSchema, "seq2seq")).toEqual({ rank: 16, alpha: 16, target_modules: ["self_attn", "cross_attn"], epochs: 1, learning_rate: 0.0005, batch_size: 16, schedule: "constant" });
    expect(defaultsOf(SEQ2SEQ_SCHEMA as RJSFSchema, "seq2seq", "nllb")).toMatchObject({ batch_size: 4, rank: 16 });
    expect(defaultsOf(SEQ2SEQ_SCHEMA as RJSFSchema, "scratch")).toMatchObject({ layers: 4, width: 256, learning_rate: 0.0007, schedule: "cosine" });
    expect(requestOf("seq2seq", { rank: 8 }, null, "nllb")).toEqual({ rank: 8, method: "lora", family: "nllb" });
    expect(requestOf("scratch", { layers: 3, epochs: 2 }, SCRATCH)).toEqual({ epochs: 2, method: "scratch", init_from: SCRATCH });
    expect(requestOf("seq2seq", { rank: 32, seed: null, epochs: 2 }, null)).toEqual({ rank: 32, epochs: 2, method: "lora" });
    expect(requestOf("qlora", { rank: 32, quant_type: "nf4", epochs: 2 }, ADAPTER)).toEqual({ epochs: 2, init_from: ADAPTER });
  });

  test("test_TRANS_1_2_D1_an_nllb_lora_with_its_note_and_its_own_batch", async () => {
    const calls = stubApi(routes());
    const router = renderAt("/runs/new?kind=finetune");
    const models = await screen.findByRole("listbox", { name: "Models" });
    fireEvent.click(within(models).getByRole("option", { name: /NLLB/ }));
    expect(await screen.findByText(/23.46 to 22.55/)).toBeInTheDocument(); // D6
    const step1 = screen.getByRole("region", { name: "Step 1: the model" });
    expect(within(step1).getByRole("radio", { name: /^LoRA/ })).toBeChecked();
    expect(within(step1).getByRole("radio", { name: /QLoRA/ })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: /Use this model/ }));
    const step2 = await screen.findByRole("region", { name: "Step 2: the dataset" });
    const rows = await within(step2).findAllByRole("row");
    const kannada = rows.find((r) => r.textContent.includes(KANNADA)) as HTMLElement;
    expect(kannada).not.toHaveAttribute("aria-disabled"); // D2: any pair of NLLB's languages
    fireEvent.click(kannada);
    const step3 = await screen.findByRole("region", { name: "Step 3: settings" });
    expect(step3).toHaveTextContent("frozen base in bf16");
    expect(await within(step3).findByRole("textbox", { name: /batch_size/ })).toHaveValue("4");
    expect(step3).toHaveTextContent("at most 4 for NLLB"); // the family's limit, not MarianMT's 16
    expect(within(step3).queryByRole("button", { name: "reset to 16" })).not.toBeInTheDocument();
    const estimate = screen.getByRole("complementary", { name: "Estimate" });
    await waitFor(() => { expect(within(estimate).getByRole("button", { name: /Start run/ })).toBeEnabled(); });
    fireEvent.click(within(estimate).getByRole("button", { name: /Start run/ }));
    await waitFor(() => { expect(router.state.location.pathname).toBe("/jobs/job_0400"); });
    const [job] = posted(calls, "/api/v1/jobs");
    expect(job?.dataset_version).toBe(KANNADA);
    expect(job?.seq2seq).toMatchObject({ method: "lora", family: "nllb", batch_size: 4 });
  });

  test("test_RUN_1_10_AC4_D7_a_model_from_scratch_continues_with_its_structure", async () => {
    const calls = stubApi(routes());
    renderAt(`/runs/new?kind=finetune&version=${PAIRS}`);
    const models = await screen.findByRole("listbox", { name: "Models" });
    expect(within(models).getByText("Trained here")).toBeInTheDocument();
    fireEvent.click(within(models).getByRole("option", { name: /Seq2seq from scratch/ }));
    expect(screen.queryByText("The downloaded base")).not.toBeInTheDocument();
    expect(screen.getByRole("radio", { name: new RegExp(SCRATCH) })).toBeChecked();
    expect(screen.getByRole("radio", { name: /Continue training/ })).toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: /Use this model/ }));
    const step3 = await screen.findByRole("region", { name: "Step 3: settings" });
    const layers = await within(step3).findByRole("textbox", { name: /layers/ });
    await waitFor(() => { expect(layers).toHaveValue("3"); });
    expect(layers).toBeDisabled();
    const estimate = screen.getByRole("complementary", { name: "Estimate" });
    await within(estimate).findByText(/3,073 steps/);
    const body = posted(calls, "/api/v1/jobs/validate").at(-1);
    expect(body?.seq2seq).toMatchObject({ method: "scratch", init_from: SCRATCH });
    expect(body?.seq2seq).not.toHaveProperty("layers");
  });

  test("test_RUN_1_10_AC4_D7_a_network_goes_to_its_own_page", async () => {
    stubApi(routes());
    const router = renderAt("/runs/new?kind=finetune");
    const models = await screen.findByRole("listbox", { name: "Models" });
    fireEvent.click(within(models).getByRole("option", { name: /tabular_mlp/ }));
    expect(within(models).getByRole("option", { name: /tabular_mlp/ })).toHaveTextContent("builder network · regression · 1 version");
    fireEvent.click(screen.getByRole("button", { name: /Fine-tune on the network page/ }));
    await waitFor(() => { expect(router.state.location.search).toBe(`?init_from=${NETWORK}`); });
  });

  test("test_TRANS_1_2_C1_the_drawer_starts_a_fine_tune_from_a_model", async () => {
    stubApi(routes({ "/api/v1/dataset-types": [], "/api/v1/pretrained-models": { items: [], disk_bytes: 0 } }));
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const router = createMemoryRouter([
      { path: "/models", element: <TrainDrawer open onOpenChange={() => undefined} /> },
      { path: "/runs/new", element: <p>run setup</p> },
    ], { initialEntries: ["/models"] });
    render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
    const dialog = await screen.findByRole("dialog", { name: "Train a model" });
    expect(within(dialog).getByText("Fine-tune a model (LoRA, QLoRA)")).toBeInTheDocument();
    expect(within(dialog).getByLabelText("Or start from a dataset")).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: /Choose a model/ }));
    await waitFor(() => { expect(router.state.location.search).toBe("?kind=finetune"); });
  });
});
