// SCR-11 (M8, mockup SCR-11_v1): lineages and versions with their states (REG-1.2), pins
// (REG-2.5), disk use (REG-2.11), the typed confirmation (REG-2.10) and Try it (REG-1.4).
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import type { DiskReport, LineageDetail, ModelVersion, RetentionPlan } from "../../api/registry";
import { stubApi } from "../../test/api";
import { FakeSource } from "../../test/eventsource";
import { diskName } from "./DiskCard";
import { filterVersions, LineageScreen } from "./LineageScreen";
import { ModelsScreen } from "./ModelsScreen";
import { ConfirmDeletion, confirms } from "./parts";
import { servedText } from "./TryIt";

function version(id: string, state: ModelVersion["state"], extra: Partial<ModelVersion> = {}): ModelVersion {
  return {
    id, lineage_id: "ml_319245b543d4", state, is_latest: false, weights_status: "present", weights_bytes: 1_163_901,
    pinned: false, parent_version_id: state === "base" ? null : "mv_3462e579d7dd", job_id: "job_0030", job_state: "completed",
    dataset_version_id: "ds_f8e67211dd94", config_hash: "ab".repeat(32), main_metric: state === "base" ? null : 0.84,
    note: null, created_at: "2026-11-18T05:30:00Z", trained_at: state === "base" ? null : "2026-11-18T05:31:00Z",
    weights_deleted_by_job_id: null, retention_action: "keep", retention_reason: "latest (REG-2.2)",
    weights_kind: "full", base_model: null, ...extra,
  };
}

const VERSIONS = [
  version("mv_e80834ce01b0", "trained", { is_latest: true }),
  version("mv_c52659b5bd12", "trained", { weights_status: "weights_deleted", retention_action: "none" }),
  version("mv_9a9a9a9a9a9a", "partial", { weights_bytes: null, job_state: "paused", main_metric: null }),
  version("mv_3462e579d7dd", "base"),
];

const LINEAGE: LineageDetail = {
  id: "ml_319245b543d4", name: "small_cnn · cifar10", task: "classification", model: { name: "small_cnn" },
  dataset: "cifar10", input_shape: [3, 32, 32], classes: Array.from({ length: 10 }, (_, i) => `c${String(i)}`),
  parameters: 288_746, counts: { base: 1, partial: 1, trained: 2 }, latest_version_id: "mv_e80834ce01b0",
  latest_state: "trained", main_metric: 0.84354, weights_bytes: 2_326_000, checkpoint_bytes: 9_800_000,
  created_at: "2026-11-18T05:30:00Z", updated_at: "2026-11-18T10:30:00Z", versions: VERSIONS,
  retention: { keep_intermediate: 0, source: "global", last_run: null },
};

const DISK: DiskReport = {
  lineage_id: LINEAGE.id, parts: { base: 1_162_386, latest: 1_165_396, intermediate: 0, pinned: 0, checkpoints: 0 },
  disk_bytes: 2_327_782, registry_bytes: 2_327_782, matches: true, orphans: [], missing: [],
};

function renderAt(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter(
    [
      { path: "/models", element: <ModelsScreen /> },
      { path: "/models/:lineageId", element: <LineageScreen /> },
    ],
    { initialEntries: [path] },
  );
  return render(
    <QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
}

beforeEach(() => { FakeSource.install(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("SCR-11", () => {
  test("test_REG_1_2_the_three_states_are_shown_and_filterable_on_a_lineage", async () => {
    stubApi({
      [`/api/v1/models/${LINEAGE.id}`]: LINEAGE,
      [`/api/v1/models/${LINEAGE.id}/disk`]: DISK,
      "/api/v1/settings": { sections: [] },
    });
    renderAt(`/models/${LINEAGE.id}`);
    const table = await screen.findByRole("table");

    expect(within(table).getAllByText("Trained")).toHaveLength(2);
    expect(within(table).getByText("Partial")).toBeTruthy();
    expect(within(table).getByText("Base")).toBeTruthy();
    expect(within(table).getByText("deleted")).toBeTruthy();
    expect(within(table).getByText("latest")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Base/ }));
    const rows = within(screen.getByRole("table")).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(1);
    expect(rows[0]?.textContent).toContain("mv_3462e579d7dd");
    fireEvent.click(screen.getByRole("button", { name: /^Partial/ }));
    expect(screen.getByRole("table").textContent).toContain("mv_9a9a9a9a9a9a");
    expect(screen.getByRole("table").textContent).not.toContain("mv_e80834ce01b0");
  });

  test("test_REG_1_2_versions_filter_by_state_and_by_weights", () => {
    expect(filterVersions(VERSIONS, "trained", null).map((v) => v.id)).toEqual(["mv_e80834ce01b0", "mv_c52659b5bd12"]);
    expect(filterVersions(VERSIONS, null, "deleted").map((v) => v.id)).toEqual(["mv_c52659b5bd12"]);
    expect(filterVersions(VERSIONS, "trained", "present").map((v) => v.id)).toEqual(["mv_e80834ce01b0"]);
  });

  test("test_REG_1_2_the_lineage_list_filters_by_state_through_the_api", async () => {
    const calls = stubApi({ "/api/v1/models": { items: [LINEAGE], next_cursor: null } });
    renderAt("/models");
    await screen.findByText("small_cnn · cifar10");

    fireEvent.click(screen.getByRole("button", { name: /^Partial/ }));

    expect(calls.some((c) => c.url.searchParams.get("state") === "partial")).toBe(true);
  });

  test("test_REG_2_5_the_pin_is_a_toggle_named_with_its_version", async () => {
    const calls = stubApi({
      [`/api/v1/models/${LINEAGE.id}`]: LINEAGE,
      [`/api/v1/models/${LINEAGE.id}/disk`]: DISK,
      "/api/v1/settings": { sections: [] },
      "/api/v1/model-versions/mv_e80834ce01b0/pin": { ...VERSIONS[0], pinned: true },
    });
    renderAt(`/models/${LINEAGE.id}`);
    const pin = await screen.findByRole("button", { name: "Pin mv_e80834ce01b0" });

    expect(pin.getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("button", { name: "Pin mv_c52659b5bd12" })).toHaveProperty("disabled", true);
    fireEvent.click(pin);
    await vi.waitFor(() => { expect(calls.some((c) => c.method === "POST" && c.url.pathname.endsWith("/pin"))).toBe(true); });
  });

  test("test_REG_2_11_the_disk_bar_is_named_with_its_five_parts", () => {
    expect(diskName(DISK)).toBe("base 1.1 MB, latest 1.1 MB, intermediate 0, pinned 0, checkpoints 0");
  });

  test("test_REG_1_4_try_it_says_which_device_served_it", () => {
    expect(
      servedText({ version_id: "mv_1", lineage_id: "ml_1", device: "cpu", fallback_reason: "job_0031/train holds the GPU", task: "classification", top: [], load_ms: null, total_ms: 38.4 }),
    ).toBe("Served on the CPU: job_0031/train holds the GPU · 38 ms");
  });
});

const PLAN: RetentionPlan = {
  lineages: [{
    lineage_id: LINEAGE.id, name: LINEAGE.name, keep_intermediate: 0, source: "lineage", latest_version_id: "mv_e80834ce01b0",
    delete: [
      { version_id: "mv_aaaaaaaaaaaa", reason: "beyond keep_intermediate", weights_bytes: 1_258_291, main_metric: 0.749, created_at: null },
      { version_id: "mv_bbbbbbbbbbbb", reason: "beyond keep_intermediate", weights_bytes: 1_258_291, main_metric: 0.712, created_at: null },
    ],
    keep: [], blocked: [], checkpoints: [], bytes_to_free: 2_516_582,
  }],
  versions_to_delete: 2, bytes_to_free: 2_516_582, token: "t0k", settings_version: "v1",
};

describe("SCR-11 frame D", () => {
  test("test_REG_2_10_the_confirmation_lists_versions_and_sizes_and_needs_the_name_typed", () => {
    const onConfirm = vi.fn();
    render(
      <ConfirmDeletion
        open
        onOpenChange={() => undefined}
        title="Keep 0 intermediate versions of small_cnn · cifar10?"
        plan={PLAN}
        phrase="small_cnn · cifar10"
        kept="Kept: the base and the latest."
        onConfirm={onConfirm}
      />,
    );
    const dialog = screen.getByRole("alertdialog");

    expect(dialog.textContent).toContain("2 versions, 2.4 MB");
    expect(within(dialog).getByText("mv_aaaaaaaaaaaa")).toBeTruthy();
    expect(within(dialog).getByText("74.9%")).toBeTruthy();
    expect(within(dialog).getAllByText("1.2 MB")).toHaveLength(2);
    expect(document.activeElement?.textContent).toBe("Keep them");
    const remove = within(dialog).getByRole("button", { name: "Delete 2 versions' weights" });
    expect(remove).toHaveProperty("disabled", true);
    const input = within(dialog).getByRole("textbox");
    fireEvent.change(input, { target: { value: "small_cnn · cif" } });
    expect(remove).toHaveProperty("disabled", true);
    fireEvent.change(input, { target: { value: "small_cnn · cifar10" } });
    expect(remove).toHaveProperty("disabled", false);
    fireEvent.click(remove);
    expect(onConfirm).toHaveBeenCalledOnce();
  });

  test("test_REG_2_10_only_the_exact_phrase_confirms", () => {
    expect(confirms("delete 2 versions", "delete 2 versions")).toBe(true);
    expect(confirms("Delete 2 versions", "delete 2 versions")).toBe(false);
    expect(confirms("delete 2 versions ", "delete 2 versions")).toBe(false);
  });
});

const EMPTY_PLAN = {
  datasets: [], versions: [], jobs: [], lineages: [], model_versions: [], pretrained: [], generations: [], encode_caches: [], bundles: [], blocked: [],
  counts: { datasets: 0, versions: 0, jobs: 0, lineages: 0, model_versions: 0, pretrained: 0, generations: 0, encode_caches: 0, bundles: 0, blocked: 0 },
  bytes_to_free: 0, blob_bytes_estimate: 0, sweep: false, token: "tok-aaaaaaaaaaaa",
};

function pretrained(name: string, role: string, extra: Record<string, unknown> = {}) {
  return {
    name, display: name.toUpperCase(), role, uses: `Used by ${role} (LABEL-1.1)`, stops: `${role} stages`,
    repo_id: `org/${name}`, revision: "353689b859fc0000", licence: "MIT", purpose: "", catalog_bytes: 1_879_963_278,
    weights_bytes: 1_879_963_278, files: 7, pulled: true, pulled_at: "2026-11-15T12:54:32Z", disk_bytes: 1_879_963_610,
    folder: `models/${name}`, pull_command: `docker compose run --rm dev python -m stratal.cli models pull ${name}`, adapters: [], ...extra,
  };
}

const PRETRAINED = {
  items: [
    pretrained("blip-large", "captioner"),
    pretrained("florence-2-base", "captioner", { disk_bytes: 468_554_580 }),
    pretrained("bge-small-en-v1.5", "embedding", { pulled: false, pulled_at: null, disk_bytes: 0, catalog_bytes: 134_411_157 }),
    pretrained("clip-vit-b-32-laion2b", "clip", { pulled: false, pulled_at: null, disk_bytes: 600_000_000 }),
  ],
  disk_bytes: 0,
};

function modelsRoutes(extra: Record<string, unknown> = {}) {
  return stubApi({
    "/api/v1/models": { items: [{ ...LINEAGE, versions: undefined }], next_cursor: null },
    "/api/v1/pretrained-models": PRETRAINED,
    "/api/v1/jobs": { items: [], next_cursor: null, counts: {} },
    ...extra,
  });
}

describe("SCR-11 v6 (M12c)", () => {
  test("test_REG_1_5_downloaded_models_are_listed_with_their_state", async () => {
    modelsRoutes();
    renderAt("/models");
    expect(await screen.findByText("BLIP-LARGE")).toBeInTheDocument();
    const row = (name: string) => screen.getByText(name).closest("tr") as HTMLElement;
    expect(row("BLIP-LARGE")).toHaveTextContent("Verified");
    expect(row("BLIP-LARGE")).toHaveTextContent("353689b · MIT");
    expect(row("BLIP-LARGE")).toHaveTextContent("1.8 GB");
    expect(row("BGE-SMALL-EN-V1.5")).toHaveTextContent("Not pulled · 128 MB to download");
    expect(row("CLIP-VIT-B-32-LAION2B")).toHaveTextContent("Files incomplete");
    expect(within(row("CLIP-VIT-B-32-LAION2B")).getByRole("button", { name: /Remove CLIP/ })).toBeEnabled();
  });

  test("test_REG_1_5_not_pulled_offers_the_pull_command", async () => {
    const write = vi.fn(() => Promise.resolve());
    Object.defineProperty(navigator, "clipboard", { value: { writeText: write }, configurable: true });
    modelsRoutes();
    renderAt("/models");
    fireEvent.click(await screen.findByRole("button", { name: "Copy the command that pulls BGE-SMALL-EN-V1.5" }));
    expect(write).toHaveBeenCalledWith("docker compose run --rm dev python -m stratal.cli models pull bge-small-en-v1.5");
  });

  test("test_REG_1_5_in_use_disables_remove", async () => {
    const labelling = {
      id: "job_0166", kind: "pipeline", state: "running", desired_state: null, attempt: 1, dataset: "coco10k", current_stage: "label",
      output_version_id: null, error: null, summary: null, created_at: "2026-11-29T08:00:00Z", started_at: "2026-11-29T08:00:00Z",
      finished_at: null, stages: [{ idx: 0, name: "label", queue: "gpu", status: "running" }],
    };
    modelsRoutes({ "/api/v1/jobs": { items: [labelling], next_cursor: null, counts: {} } });
    renderAt("/models");
    const remove = await screen.findByRole("button", { name: "Remove FLORENCE-2-BASE's files" });
    await vi.waitFor(() => { expect(remove).toBeDisabled(); });
    expect(remove.closest("tr")).toHaveTextContent("in use by job_0166 · label");
  });

  test("test_REG_1_5_removing_names_what_stops_working", async () => {
    const calls = modelsRoutes({
      "/api/v1/purge/plan": {
        ...EMPTY_PLAN,
        pretrained: [{ name: "blip-large", display: "BLIP-large", role: "captioner", bytes: 1_879_963_610, stops: "label stages that caption with it" }],
        counts: { ...EMPTY_PLAN.counts, pretrained: 1 }, bytes_to_free: 1_879_963_610,
      },
    });
    renderAt("/models");
    fireEvent.click(await screen.findByRole("button", { name: "Remove BLIP-LARGE's files" }));
    expect(await screen.findByText("Label stages that caption with it.")).toBeInTheDocument();
    expect(screen.getAllByText("docker compose run --rm dev python -m stratal.cli models pull blip-large").length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "Keep it" })).toHaveFocus();
    expect(screen.getByRole("button", { name: /Remove 1.8 GB/ })).toBeEnabled();
    expect(calls.find((c) => c.url.pathname === "/api/v1/purge/plan")?.body).toEqual({ pretrained: ["blip-large"] });
  });

  test("test_REG_3_1_an_esc_the_warning_took_keeps_the_selection", async () => {
    modelsRoutes();
    renderAt("/models");
    fireEvent.click(await screen.findByRole("checkbox", { name: `Select ${LINEAGE.name}` }));
    // A browser unmounts the warning before the selection hears the key; jsdom does not, so
    // what it leaves behind, a prevented event, is made here.
    const taken = (event: Event) => { event.preventDefault(); };
    document.addEventListener("keydown", taken, { capture: true });
    fireEvent.keyDown(document.body, { key: "Escape" });
    document.removeEventListener("keydown", taken, { capture: true });
    expect(screen.getByText("1 model selected")).toBeInTheDocument();
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(screen.queryByText("1 model selected")).not.toBeInTheDocument();
  });

  test("test_REG_3_1_lineages_can_be_selected_and_deleted", async () => {
    const calls = modelsRoutes({
      "/api/v1/purge/plan": {
        ...EMPTY_PLAN,
        lineages: [{ id: LINEAGE.id, name: LINEAGE.name, versions: 4, bytes: 2_327_782 }],
        counts: { ...EMPTY_PLAN.counts, lineages: 1, model_versions: 4 }, bytes_to_free: 2_327_782,
      },
    });
    renderAt("/models");
    fireEvent.click(await screen.findByRole("checkbox", { name: `Select ${LINEAGE.name}` }));
    fireEvent.click(screen.getByRole("button", { name: /Delete…/ }));
    expect(await screen.findByText("delete 4 versions")).toBeInTheDocument();
    const confirm = screen.getByRole("button", { name: /Delete the model/ });
    expect(confirm).toBeDisabled();
    fireEvent.change(screen.getByLabelText(/to confirm/), { target: { value: "delete 4 versions" } });
    expect(confirm).toBeEnabled();
    expect(calls.find((c) => c.url.pathname === "/api/v1/purge/plan")?.body).toEqual({ lineages: [LINEAGE.id] });
  });

  test("test_REG_1_5_disk_summary_sums_the_sections", async () => {
    modelsRoutes();
    renderAt("/models");
    const summary = await screen.findByLabelText("Disk use");
    await vi.waitFor(() => { expect(summary).toHaveTextContent("Downloaded2.7 GB2 of 4 pulled · verified"); });
    expect(summary).toHaveTextContent("Trained here2.2 MB1 models · 4 versions");
    expect(summary).toHaveTextContent("Checkpoints9.3 MB");
  });

  test("test_REG_3_1_the_base_cannot_be_selected", async () => {
    stubApi({
      [`/api/v1/models/${LINEAGE.id}`]: LINEAGE,
      [`/api/v1/models/${LINEAGE.id}/disk`]: DISK,
      "/api/v1/settings": { sections: [] },
    });
    renderAt(`/models/${LINEAGE.id}`);
    expect(await screen.findByRole("checkbox", { name: "The base goes with the whole model: Delete model…" })).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox", { name: "Select mv_c52659b5bd12" }));
    expect(screen.getByText("1 version selected")).toBeInTheDocument();
  });

  test("test_REG_3_1_deleting_the_model_needs_the_phrase", async () => {
    const calls = stubApi({
      [`/api/v1/models/${LINEAGE.id}`]: LINEAGE,
      [`/api/v1/models/${LINEAGE.id}/disk`]: DISK,
      "/api/v1/settings": { sections: [] },
      "/api/v1/models": { items: [], next_cursor: null },
      "/api/v1/purge/plan": {
        ...EMPTY_PLAN,
        lineages: [{ id: LINEAGE.id, name: LINEAGE.name, versions: 4, bytes: 2_327_782 }],
        counts: { ...EMPTY_PLAN.counts, lineages: 1, model_versions: 4 },
      },
    });
    renderAt(`/models/${LINEAGE.id}`);
    fireEvent.click(await screen.findByRole("button", { name: /Delete model…/ }));
    expect(await screen.findByText(/the whole model: 4 versions/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Delete the model/ })).toBeDisabled();
    expect(calls.find((c) => c.url.pathname === "/api/v1/purge/plan")?.body).toEqual({ lineages: [LINEAGE.id] });
  });
});

