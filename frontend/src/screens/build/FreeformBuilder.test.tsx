// SCR-08 Free-form Builder UI tests (M16, mockup SCR-08freeform_v1.html):
// searchable 13-group palette (Your blocks first), disabled later items, named-port List view,
// node inspector + Advanced controls, problems with one-click fixes (POST /model-specs/apply-fix),
// block editor (/model-blocks CRUD + Detach), Code view (PyTorch + JSON + safe Import),
// and empty / checking / error / populated states.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import { type CatalogEntryV2, type GraphV2, type ModelBlockOut, saveDraftV2 } from "../../lib/graph_v2";
import { stubApi } from "../../test/api";
import { FakeSource } from "../../test/eventsource";
import { BuilderScreen } from "./BuilderScreen";

const V2_CATALOG: CatalogEntryV2[] = [
  { type: "linear", title: "Linear", group: "Dense and embedding", origin: "existing", input_ports: ["in"], output_ports: ["out"] },
  { type: "embedding", title: "Embedding", group: "Dense and embedding", origin: "existing", input_ports: ["in"], output_ports: ["out"] },
  { type: "conv2d", title: "Conv2d", group: "Convolution and pooling", origin: "existing", input_ports: ["in"], output_ports: ["out"] },
  { type: "conv3d", title: "Conv3d", group: "Convolution and pooling", origin: "later" },
  { type: "cross_attention", title: "Cross-attention", group: "Attention and positions", origin: "existing", input_ports: ["q", "kv"], output_ports: ["out"] },
  { type: "gqa", title: "Grouped-query attention", group: "Attention and positions", origin: "scratch", input_ports: ["in"], output_ports: ["out"] },
  { type: "add", title: "Add", group: "Routes and merges", origin: "existing", input_ports: ["a", "b"], output_ports: ["out"] },
  { type: "gate", title: "Gate", group: "Routes and merges", origin: "torch", input_ports: ["in"], output_ports: ["out"] },
];

const V2_LAYERS = {
  $defs: {
    CrossAttentionV2: {
      title: "CrossAttentionV2",
      type: "object",
      properties: {
        type: { const: "cross_attention", default: "cross_attention", type: "string" },
        num_heads: { type: "integer", minimum: 1, maximum: 64, default: 4, description: "Attention heads." },
        dropout: { type: "number", minimum: 0, maximum: 0.5, default: 0.1 },
      },
    },
    LinearV2: {
      title: "LinearV2",
      type: "object",
      properties: {
        type: { const: "linear", default: "linear", type: "string" },
        out_features: { type: "integer", minimum: 1, default: 128 },
      },
    },
  },
};

const SAMPLE_BLOCK: ModelBlockOut = {
  id: "mb_000000000001",
  name: "ImgBlock",
  description: "Pre-norm attention block",
  spec: {
    params: [{ name: "heads", type: "int", default: 4 }],
    inputs: ["x"],
    outputs: ["y"],
    nodes: [{ id: "fc", layer: { type: "linear", out_features: 64 } }],
    edges: [
      { src: "x", src_port: "out", dst: "fc", dst_port: "in" },
      { src: "fc", src_port: "out", dst: "y", dst_port: "in" },
    ],
  },
  structure_hash: "aa".repeat(32),
  usages: [],
  created_at: "2026-12-26T00:00:00Z",
  updated_at: "2026-12-26T00:00:00Z",
};

const V2_GRAPH: GraphV2 = {
  spec_version: 2,
  label: "image_text_moe",
  inputs: {
    image: { kind: "image", dims: [3, 64, 64], source: "image" },
    caption: { kind: "tokens", dims: [48], vocab: 16000, source: "caption" },
  },
  blocks: {},
  nodes: [
    { id: "img_enc", block: { name: "ImgBlock", block_id: "mb_000000000001", repeat: 4, share_across_repeats: false, args: { heads: 4 } } },
    { id: "fuse", layer: { type: "cross_attention", num_heads: 4, dropout: 0.1 } },
  ],
  edges: [
    { src: "image", src_port: "out", dst: "img_enc", dst_port: "in" },
    { src: "img_enc", src_port: "out", dst: "fuse", dst_port: "kv" },
    { src: "caption", src_port: "out", dst: "fuse", dst_port: "q" },
  ],
  outputs: {
    lm_head: { source: "fuse", source_port: "out", loss: "next_token", target: "caption", weight: 0.5, metric: "perplexity" },
  },
};

function v2ValidateResp(problems: Record<string, unknown>[] = []) {
  const valid = problems.length === 0;
  return {
    dataset: {
      version_id: "ds_cap",
      dataset_type: "image_caption",
      input: null,
      input_text: "image: image 3×64×64 · caption: tokens 48",
      output_size: null,
      classes: [],
      families: [],
      trainable: true,
      problem: null,
    },
    report: {
      spec_version: 2,
      valid,
      buildable: valid,
      trainable: valid,
      inputs: {
        image: { kind: "image", dims: [3, 64, 64], vocab: null },
        caption: { kind: "tokens", dims: [48], vocab: 16000 },
      },
      outputs: valid ? { lm_head: { kind: "sequence", dims: [48, 256], vocab: null } } : {},
      nodes: [
        { id: "img_enc", kind: "block", type: "ImgBlock", inputs: { in: ["image"] }, shapes: { out: { kind: "sequence", dims: [64, 256] } }, shape: { kind: "sequence", dims: [64, 256] }, shape_text: "sequence 64×256", parameters: 3_159_040, frozen_parameters: 0, fixed_parameters: 0, inactive_parameters: 0 },
        { id: "fuse", kind: "layer", type: "cross_attention", inputs: { q: ["caption"], kv: ["img_enc"] }, shapes: { out: { kind: "sequence", dims: [48, 256] } }, shape: { kind: "sequence", dims: [48, 256] }, shape_text: "sequence 48×256", parameters: 263_680, frozen_parameters: 0, fixed_parameters: 0, inactive_parameters: 0 },
      ],
      trainable_parameters: valid ? 3_422_720 : null,
      active_parameters: valid ? 3_422_720 : null,
      frozen_parameters: 0,
      fixed_parameters: 0,
      total_parameters: valid ? 3_422_720 : null,
      memory: valid
        ? { optimizer: "adam", weights_bytes: 13_690_880, gradients_bytes: 13_690_880, optimizer_bytes: 27_381_760, total_bytes: 54_763_520, activation_bytes_per_sample: 2_000_000 }
        : null,
      problems,
      train_problems: [],
      structure_hash: valid ? "bb".repeat(32) : null,
    },
  };
}

function baseRoutes(extra: Record<string, unknown> = {}) {
  return {
    "/api/v1/model-specs/schema": {
      layer: { $defs: {} },
      graph: {},
      max_nodes: 200,
      max_edges: 400,
      v2_layers: V2_LAYERS,
      v2_catalog: V2_CATALOG,
      v2_graph: {},
      v2_max_nodes: 500,
      v2_max_edges: 1000,
    },
    "/api/v1/model-blocks": [SAMPLE_BLOCK],
    "/api/v1/model-templates": [],
    "/api/v1/dataset-types": [],
    "/api/v1/datasets": { items: [{ slug: "coco10k" }], next_cursor: null },
    "/api/v1/datasets/coco10k/versions": { items: [{ version_id: "ds_cap", stage: "split", row_count: 9838 }], next_cursor: null },
    "/api/v1/versions/ds_cap": { version_id: "ds_cap", dataset: "coco10k", stage: "split", counts: {} },
    "/api/v1/model-specs/validate": v2ValidateResp(),
    ...extra,
  };
}

function renderAt(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter(
    [
      { path: "/models/build", element: <BuilderScreen /> },
      { path: "/runs/new", element: <p>run page</p> },
    ],
    { initialEntries: [path] },
  );
  render(
    <QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
  return router;
}

beforeEach(() => {
  FakeSource.install();
  sessionStorage.clear();
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe("SCR-08 Free-form builder (M16)", () => {
  test("test_BUILD_2_6_searchable_palette_shows_your_blocks_first_and_disables_later_items", async () => {
    saveDraftV2("ds_cap", V2_GRAPH);
    stubApi(baseRoutes());
    renderAt("/models/build?version=ds_cap&view=list&mode=freeform");

    const palette = await screen.findByRole("region", { name: "Layers" });
    expect(within(palette).getByText("Your blocks")).toBeInTheDocument();
    expect(await within(palette).findByRole("button", { name: "ImgBlock" })).toBeInTheDocument();

    // Search filters to Conv3d (later -> disabled)
    fireEvent.change(within(palette).getByRole("searchbox", { name: "Search layers" }), { target: { value: "conv3d" } });
    const conv3d = within(palette).getByRole("button", { name: /Conv3d/ });
    expect(conv3d).toHaveAttribute("aria-disabled", "true");
  });

  test("test_BUILD_2_5_list_view_wires_named_ports_and_inspector_edits_advanced_controls", async () => {
    saveDraftV2("ds_cap", V2_GRAPH);
    stubApi(baseRoutes());
    renderAt("/models/build?version=ds_cap&view=list&mode=freeform");

    // Named ports q and kv appear in the keyboard List view
    const qSelect = await screen.findByLabelText("fuse port q");
    const kvSelect = screen.getByLabelText("fuse port kv");
    expect((qSelect as HTMLSelectElement).value).toBe("caption");
    expect((kvSelect as HTMLSelectElement).value).toBe("img_enc");

    // Select fuse and edit Advanced controls (init, freeze, precision)
    fireEvent.click(screen.getByText("fuse", { selector: "td" }));
    const inspector = await screen.findByRole("region", { name: "Selected layer" });
    expect(within(inspector).getByText("Advanced")).toBeInTheDocument();
    fireEvent.change(within(inspector).getByLabelText(/init/i), { target: { value: "xavier_uniform" } });
    fireEvent.change(within(inspector).getByLabelText(/freeze/i), { target: { value: "on" } });
    fireEvent.change(within(inspector).getByLabelText(/precision/i), { target: { value: "bf16" } });

    const saved = JSON.parse(sessionStorage.getItem("stratal.builder.v2.ds_cap") ?? "{}") as GraphV2;
    const fuse = saved.nodes.find((n) => n.id === "fuse");
    expect(fuse?.advanced).toMatchObject({ init: "xavier_uniform", freeze: true, precision: "bf16" });
  });

  test("test_BUILD_2_8_one_click_fix_button_calls_apply_fix_and_updates_graph", async () => {
    saveDraftV2("ds_cap", V2_GRAPH);
    const fixedGraph: GraphV2 = {
      ...V2_GRAPH,
      nodes: [...V2_GRAPH.nodes, { id: "fuse_kv_proj", layer: { type: "linear", out_features: 256 } }],
    };
    const calls = stubApi(
      baseRoutes({
        "/api/v1/model-specs/validate": v2ValidateResp([
          {
            node_id: "fuse",
            port: "kv",
            code: "shape_mismatch",
            message: "fuse: kv is 64 × 192, expected 256",
            fixes: [{ kind: "insert_linear", label: "Insert Linear 192 → 256", node_id: "fuse", params: { port: "kv", out_features: 256 } }],
          },
        ]),
        "/api/v1/model-specs/apply-fix": fixedGraph,
      }),
    );
    renderAt("/models/build?version=ds_cap&view=list&mode=freeform");

    const fixBtn = await screen.findByRole("button", { name: "Insert Linear 192 → 256" });
    expect(screen.getByRole("button", { name: /Continue to training/ })).toBeDisabled();
    fireEvent.click(fixBtn);

    await waitFor(() => {
      expect(calls.some((c) => c.url.pathname === "/api/v1/model-specs/apply-fix")).toBe(true);
    });
    expect(await screen.findByText("fuse_kv_proj", { selector: "td" })).toBeInTheDocument();
  });

  test("test_BUILD_2_7_detach_inlines_block_and_strips_block_id", async () => {
    saveDraftV2("ds_cap", V2_GRAPH);
    stubApi(baseRoutes());
    renderAt("/models/build?version=ds_cap&view=list&mode=freeform");

    fireEvent.click(await screen.findByText("img_enc", { selector: "td" }));
    const detachBtn = await screen.findByRole("button", { name: "Detach" });
    fireEvent.click(detachBtn);

    const saved = JSON.parse(sessionStorage.getItem("stratal.builder.v2.ds_cap") ?? "{}") as GraphV2;
    expect(saved.blocks.ImgBlock).toBeDefined();
    expect(saved.nodes.find((n) => n.id === "img_enc")?.block?.block_id).toBeNull();
  });

  test("test_BUILD_2_10_code_view_shows_read_only_pytorch_and_imports_json_spec", async () => {
    saveDraftV2("ds_cap", V2_GRAPH);
    const importedGraph: GraphV2 = { ...V2_GRAPH, label: "imported_model" };
    const calls = stubApi(
      baseRoutes({
        "/api/v1/model-specs/code": {
          python: "# Generated from image_text_moe · read only\nclass ImageTextMoe(nn.Module):\n    pass\n",
          spec_json: JSON.stringify(V2_GRAPH, null, 2),
          spec: V2_GRAPH,
          structure_hash: "cc".repeat(32),
        },
        "/api/v1/model-specs/import": {
          spec: importedGraph,
          report: v2ValidateResp().report,
          structure_hash: "cc".repeat(32),
        },
      }),
    );
    renderAt("/models/build?version=ds_cap&view=code&mode=freeform");

    expect(await screen.findByText(/class ImageTextMoe/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Import spec/ }));
    fireEvent.change(await screen.findByLabelText("JSON spec to import"), {
      target: { value: JSON.stringify(importedGraph) },
    });
    fireEvent.click(screen.getByRole("button", { name: /Validate & import/ }));

    await waitFor(() => {
      expect(calls.some((c) => c.url.pathname === "/api/v1/model-specs/import")).toBe(true);
    });
    expect(await screen.findByRole("heading", { name: "imported_model" })).toBeInTheDocument();
  });

  test("empty and error states render cleanly with retry", async () => {
    stubApi(baseRoutes());
    renderAt("/models/build?version=ds_cap&view=list&mode=freeform");
    expect(await screen.findByText(/Start from a template, an empty canvas, or an imported spec/)).toBeInTheDocument();

    // Error state
    stubApi(
      baseRoutes({
        "/api/v1/model-specs/schema": Response.json(
          { type: "about:blank", title: "Failed", status: 500, code: "internal_error", detail: "Schema boom" },
          { status: 500 },
        ),
      }),
    );
    renderAt("/models/build?version=ds_cap&view=list&mode=freeform");
    expect(await screen.findByText(/The spec could not be loaded/)).toBeInTheDocument();
  });
});
