// IMG-1.2 (M14-sheets_v1 frames A–D, G2 2026-12-04): the Train a model drawer's Image LoRA
// kind, and SCR-09's LoRA setup with its estimate, its start and its states.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import { stubApi } from "../../test/api";
import { FakeSource } from "../../test/eventsource";
import { advancedSummary, isLoraJob, loraDefaults, plain } from "./LoraRun";
import { RunScreen } from "./RunScreen";
import { TrainDrawer } from "./TrainDrawer";

const SPLIT = "ds_7d02e9b14c3a";
const TYPES = [{ name: "image_caption", title: "Image–caption pairs", input_kind: "image", families: [], default_metrics: [], trainable: false, note: "Captioned by the label stage; evaluated, not trained by the builder." }];
const ENDS = { version_id: SPLIT, dataset_type: "image_caption", input: null, input_text: null, output_size: null, classes: [], families: [], trainable: false, problem: null };
const SD = (pulled: boolean) => ({
  name: "sd-1.5", display: "Stable Diffusion 1.5 (fp16)", role: "image_gen", uses: "", stops: "", repo_id: "x", revision: "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
  licence: "CreativeML OpenRAIL-M", purpose: "", catalog_bytes: 2_150_000_000, weights_bytes: 2_000_000_000, files: 14, pulled, pulled_at: null, disk_bytes: 0,
  folder: "models/sd-1.5", pull_command: "docker compose run --rm dev python -m stratal.cli models pull sd-1.5", adapters: [],
});
const SCHEMA = {
  type: "object",
  properties: {
    base: { type: "string", default: "sd-1.5", readOnly: true }, rank: { enum: [4, 8, 16], default: 8 }, alpha: { type: "integer", default: 8 },
    size: { type: "integer", default: 512, readOnly: true }, batch_size: { type: "integer", minimum: 1, maximum: 4, default: 1 }, accumulate: { type: "integer", default: 1 },
    epochs: { type: "integer", default: 1 }, learning_rate: { type: "number", default: 0.0001 }, schedule: { enum: ["constant", "cosine"], default: "constant" },
    warmup_steps: { type: "integer", default: 0 }, weight_decay: { type: "number", default: 0.01 }, seed: { anyOf: [{ type: "integer" }, { type: "null" }], default: null },
    checkpoint_every_s: { type: "integer", default: 300 }, checkpoint_every_steps: { type: "integer", default: 500 }, validate_every_steps: { type: "integer", default: 250 }, sample_every_steps: { type: "integer", default: 500 },
  },
};
const ESTIMATE = {
  parent_version_id: null, checks: [], lineage: { id: "ml_1", name: "SD 1.5 · LoRA · coco10k", joins: false }, freeze_problems: [],
  trainable_parameters: 1_594_368, frozen_parameters: 0, memory: null,
  lora: {
    train_rows: 7893, validation_rows: 64, steps: 7893, updates: 7893, trainable_parameters: 1_594_368, adapter_bytes: 6_377_472,
    cache_hit: true, cache_bytes: 1_480_000_000, encode_seconds: 0, train_seconds: 4341, seconds: 4341, step_seconds: 0.55,
    vram: { unet_bytes: 1_719_125_304, lora_bytes: 15_943_680, rest_bytes: 1_830_000_000, total_bytes: 3_565_158_400, cap_bytes: 5_473_000_000, card_bytes: 6_439_000_000, fits: true },
  },
};

function routes(pulled = true, extra: Record<string, unknown> = {}) {
  return {
    "/api/v1/dataset-types": TYPES,
    "/api/v1/datasets": { items: [{ slug: "coco10k" }], next_cursor: null },
    "/api/v1/datasets/coco10k/versions": { items: [{ version_id: SPLIT, dataset: "coco10k", stage: "split", dtype: "image_caption", row_count: 9866, created_at: "2026-12-04T10:00:00Z" }], next_cursor: null },
    [`/api/v1/versions/${SPLIT}`]: { version_id: SPLIT, dataset: "coco10k", stage: "split", dtype: "image_caption", counts: {} },
    "/api/v1/model-specs/validate": { dataset: ENDS, report: null },
    "/api/v1/pretrained-models": { items: [SD(pulled)], disk_bytes: 0 },
    "/api/v1/config/schemas/lora": SCHEMA,
    "/api/v1/jobs/validate": ESTIMATE,
    "/api/v1/jobs": (u: URL) => (u.searchParams.size ? { items: [], next_cursor: null } : { id: "job_0241" }),
    ...extra,
  };
}

function renderAt(path: string, version: string | null = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter(
    [
      { path: "/models", element: <TrainDrawer open version={version} onOpenChange={() => undefined} /> },
      { path: "/runs/new", element: <RunScreen /> },
      { path: "/jobs/:id", element: <p>job page</p> },
    ],
    { initialEntries: [path] },
  );
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  return router;
}

beforeEach(() => { FakeSource.install(); sessionStorage.clear(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("Train a model drawer, Image LoRA", () => {
  test("test_IMG_1_2_a_captioned_split_offers_the_fine_tune_and_opens_its_setup", async () => {
    stubApi(routes());
    const router = renderAt("/models", SPLIT);
    const dialog = await screen.findByRole("dialog", { name: "Train a model" });
    const lora = await within(dialog).findByRole("radio", { name: /Fine-tune \(LoRA, QLoRA\)/ });
    await waitFor(() => { expect(lora).toBeEnabled(); });
    expect(within(dialog).getByRole("radio", { name: /Network/ })).toBeDisabled();
    expect(within(dialog).queryByText(/Nothing can be trained/)).toBeNull();
    fireEvent.click(lora);
    fireEvent.click(within(dialog).getByRole("button", { name: /Choose the model/ }));
    await waitFor(() => { expect(router.state.location.search).toBe(`?version=${SPLIT}&kind=finetune`); });
  });

  test("test_IMG_1_2_without_sd_1_5_the_kind_is_greyed_with_the_pull_command", async () => {
    stubApi(routes(false));
    renderAt("/models", SPLIT);
    const dialog = await screen.findByRole("dialog", { name: "Train a model" });
    expect(await within(dialog).findByText("base not downloaded")).toBeInTheDocument();
    expect(within(dialog).getByRole("radio", { name: /Fine-tune/ })).toBeDisabled();
    expect(within(dialog).getByText(/models pull sd-1.5/)).toBeInTheDocument();
    expect(within(dialog).getByText(/Nothing can be trained on this version yet/)).toBeInTheDocument();
  });
});

describe("SCR-09, an image LoRA", () => {
  test("test_IMG_1_2_the_setup_shows_the_estimate_and_starts_a_lora_run", async () => {
    const calls = stubApi(routes());
    const router = renderAt(`/runs/new?version=${SPLIT}&kind=lora`);
    expect(await screen.findByRole("heading", { name: "New LoRA run" })).toBeInTheDocument();
    expect(await screen.findByText(/cached already/)).toBeInTheDocument();
    expect(screen.getByText("Fits under the cap.")).toBeInTheDocument();
    expect(screen.getByText("1.59 M")).toBeInTheDocument();
    expect(screen.getByText(/warm-up 0 · weight decay 0.01/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Start run/ }));
    await waitFor(() => { expect(router.state.location.pathname).toBe("/jobs/job_0241"); });
    const post = calls.find((c) => c.method === "POST" && c.url.pathname === "/api/v1/jobs");
    expect(post?.body).toMatchObject({ kind: "train", dataset_version: SPLIT, lora: { rank: 8, batch_size: 1, epochs: 1 } });
  });

  test("test_IMG_1_4_the_bundle_mode_exports_the_same_settings", async () => {
    const calls = stubApi(routes(true, {
      "/api/v1/bundles": { id: "job_0246", kind: "export", stages: [] },
      "/api/v1/remote-runs": { items: [{ id: "rr_3c91d07a5e12", state: "exported", dataset: "coco10k", dataset_version_id: SPLIT, config: { rank: 8 }, created_at: "2026-12-04T15:20:00Z", bundle_bytes: 482_000_000 }] },
    }));
    const router = renderAt(`/runs/new?version=${SPLIT}&kind=lora`);
    await screen.findByText(/cached already/);
    fireEvent.click(screen.getByRole("button", { name: "Kaggle/Colab bundle" }));
    expect(screen.getByRole("heading", { name: "Bundle" })).toBeInTheDocument();
    expect(screen.getByText(/Nothing trains on this laptop/)).toBeInTheDocument();
    expect(await screen.findByText(/1 bundle exported, waiting for its result/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Export bundle/ }));
    await waitFor(() => { expect(router.state.location.pathname).toBe("/jobs/job_0246"); });
    const post = calls.find((c) => c.method === "POST" && c.url.pathname === "/api/v1/bundles");
    expect(post?.body).toMatchObject({ dataset_version: SPLIT, lora: { rank: 8 } });
  });

  test("test_IMG_1_4_AC2_the_bundle_card_names_the_notebook_and_a_pickup", async () => {
    stubApi(routes(true, {
      "/api/v1/remote-runs": {
        drop_folder: ".\\imports",
        items: [
          { id: "rr_f6a2f96a0761", state: "exported", dataset: "coco1k", dataset_version_id: SPLIT, config: { rank: 8 }, created_at: "2026-12-09T16:09:00Z", bundle_bytes: 72_579_992, importing: null },
          { id: "rr_5a0e7c21b9f4", state: "exported", dataset: "coco1k", dataset_version_id: SPLIT, config: { rank: 4 }, created_at: "2026-12-03T10:00:00Z", bundle_bytes: 51_000_000,
            importing: { job_id: "job_0290", source: "drop_folder", dropped: "rr_5a0e7c21b9f4-output.zip", step: 6, total: 8 } },
        ],
      },
    }));
    renderAt(`/runs/new?version=${SPLIT}&kind=lora`);
    await screen.findByText(/cached already/);
    fireEvent.click(screen.getByRole("button", { name: "Kaggle/Colab bundle" }));
    expect(screen.getByText(/with a Colab notebook that runs every step/)).toBeInTheDocument();
    expect(await screen.findByText(/Bring the result back through/)).toHaveTextContent("Bring the result back through .\\imports or Import LoRA…");
    expect(await screen.findByText(/one is being imported from the drop folder/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "job_0290" })).toHaveAttribute("href", "/jobs/job_0290");
  });

  test("test_IMG_1_2_a_refused_field_shows_at_the_field", async () => {
    stubApi(routes(true, {
      "/api/v1/jobs": () => Response.json({ code: "validation_failed", status: 422, title: "x", detail: "x", errors: [{ loc: ["lora", "batch_size"], msg: "more than the train rows", code: "invalid" }] }, { status: 422 }),
    }));
    renderAt(`/runs/new?version=${SPLIT}&kind=lora`);
    await screen.findByText(/cached already/);
    fireEvent.click(screen.getByRole("button", { name: /Start run/ }));
    expect(await screen.findByText(/more than the train rows/)).toBeInTheDocument();
  });

  test("test_IMG_1_2_an_out_of_memory_restart_sets_the_suggested_batch", async () => {
    stubApi(routes(true, {
      "/api/v1/jobs/job_0244": { id: "job_0244", kind: "train", state: "failed", stages: [{ name: "encode", input_version_id: SPLIT, config: {} }, { name: "lora", input_version_id: SPLIT, config: { rank: 16, batch_size: 2 } }] },
    }));
    renderAt("/runs/new?from=job_0244&batch_size=1");
    expect(await screen.findByText(/ran out of GPU memory/)).toBeInTheDocument();
    expect(screen.getByText(/it was 2/)).toBeInTheDocument();
  });

  test("test_IMG_1_2_helpers", () => {
    expect(isLoraJob({ kind: "train", stages: [{ name: "encode" }, { name: "lora" }] as never })).toBe(true);
    expect(isLoraJob({ kind: "train", stages: [{ name: "train" }] as never })).toBe(false);
    expect(loraDefaults(SCHEMA as never)).toMatchObject({ rank: 8, epochs: 1 });
    expect(loraDefaults(SCHEMA as never)).not.toHaveProperty("seed");
    expect(plain({ anyOf: [{ type: "integer", minimum: 0 }, { type: "null" }], default: null, description: "d" })).toEqual({ type: "integer", minimum: 0, description: "d" });
    expect(advancedSummary({ warmup_steps: 0, weight_decay: 0.01, checkpoint_every_s: 300, checkpoint_every_steps: 500, validate_every_steps: 250, sample_every_steps: 500 }))
      .toBe("warm-up 0 · weight decay 0.01 · checkpoint every 300 s or 500 steps · validate every 250 · samples every 500");
  });
});
