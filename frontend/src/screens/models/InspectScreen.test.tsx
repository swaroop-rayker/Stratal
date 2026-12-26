// SCR-11 Inspect UI tests (REG-1.9, REG-1.10; SCR-08templates_v1 frames E, E2, E3).
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { InspectReport } from "../../api/inspect";
import { InspectScreen } from "./InspectScreen";

function BuilderEcho() {
  const loc = useLocation();
  const state = loc.state as { inspectConfig?: { d?: number } } | null;
  return <div>builder-opened:{loc.search}:d={String(state?.inspectConfig?.d ?? "")}</div>;
}

const QWEN_REPORT: InspectReport = {
  source_kind: "pretrained",
  source_id: "qwen3-1.7b",
  display_name: "Qwen3-1.7B",
  format: "safetensors",
  header_bytes_read: 35_768,
  disk_bytes: 4_080_000_000,
  file_count: 10,
  shard_count: 2,
  tensor_count: 311,
  dtypes: ["BF16"],
  architecture: "Qwen3ForCausalLM",
  metadata: { repo_id: "Qwen/Qwen3-1.7B", revision: "70d244c", licence: "Apache-2.0" },
  components: [],
  active_component: null,
  headers_total: 2_031_739_904,
  adjustments: [{ name: "lm_head.weight", delta: -311_164_928, reason: "tied to embedding" }],
  unique_parameters: 1_720_574_976,
  template_parameters: 1_720_574_976,
  template_match: true,
  template_delta: 0,
  config_mapping: [
    { key: "architectures", value: "Qwen3ForCausalLM", template_field: "→ Decoder-only LM" },
    { key: "hidden_size", value: 2048, template_field: "d" },
  ],
  tensor_groups: [
    { pattern: "model.embed_tokens.weight", count: 1, shape: [151936, 2048], dtype: "BF16", parameters: 311_164_928, index_range: null, tied: false, note: "" },
    { pattern: "lm_head.weight", count: 1, shape: [151936, 2048], dtype: "BF16", parameters: 311_164_928, index_range: null, tied: true, note: "tied: not counted" },
  ],
  diagram: {
    cols: [
      {
        key: "dec",
        title: "Decoder",
        items: [
          { group: false, id: "embed", ty: "Embedding", kv: "tied", out: "151,936 × 2048", parameters: 311_164_928, section: "global", lock: false, frozen: false, fixed: 0, res: false, link: "", once: false, row: null },
        ],
      },
    ],
    links: [],
    inactive: 0,
    parts: [],
  },
  module_tree: [],
  builder_template: {
    template_id: "decoder",
    template_name: "Decoder-only LM",
    params: { d: 2048, layers: 28 },
    total_parameters: 1_720_574_976,
    structure_hash: "abc123",
  },
};

const FLORENCE_REPORT: InspectReport = {
  ...QWEN_REPORT,
  source_id: "florence-2-base",
  display_name: "Florence-2-base",
  architecture: "Florence2ForConditionalGeneration",
  headers_total: 231_546_368,
  adjustments: [],
  unique_parameters: 231_546_368,
  template_parameters: null,
  template_match: null,
  template_delta: null,
  config_mapping: [],
  diagram: {
    cols: [
      {
        key: "vision_tower",
        title: "Vision Tower",
        items: [
          { group: false, id: "stem", ty: "Conv2d", kv: "3→96 · 7×7", out: "96 ch", parameters: 90_368_000, section: "vision_tower", lock: false, frozen: false, fixed: 0, res: false, link: "", once: false, row: null },
        ],
      },
      {
        key: "language_model",
        title: "Language Model",
        items: [
          { group: false, id: "layers", ty: "Attention", kv: "4 ops · d=768", out: "d=768", parameters: 141_178_368, section: "language_model", lock: false, frozen: false, fixed: 0, res: true, link: "", once: false, row: null },
        ],
      },
    ],
    links: [{ from_ref: ["vision_tower", "stem"], to_ref: ["language_model", "layers"], label: "features", skip: false }],
    inactive: 0,
    parts: [],
  },
  builder_template: null,
  module_tree: [
    { path: "vision_tower", label: "vision_tower", depth: 0, parameters: 90_368_000, share: 39.0, tensor_count: 100 },
    { path: "language_model", label: "language_model", depth: 0, parameters: 140_236_800, share: 60.6, tensor_count: 200 },
  ],
};

function renderInspect(url: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[url]}>
        <Routes>
          <Route path="/models/inspect/pretrained/:name" element={<InspectScreen kind="pretrained" />} />
          <Route path="/models/build" element={<BuilderEcho />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("SCR-11 Model Inspector (REG-1.9, REG-1.10)", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        const json = (data: unknown) =>
          Promise.resolve(new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } }));
        if (url.includes("/qwen3-1.7b/inspect")) return json(QWEN_REPORT);
        if (url.includes("/florence-2-base/inspect")) return json(FLORENCE_REPORT);
        return json({});
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("test_REG_1_9_and_1_10_mapped_model_shows_tied_check_and_opens_in_builder", async () => {
    renderInspect("/models/inspect/pretrained/qwen3-1.7b");

    expect(await screen.findByText(/Qwen3-1.7B \(safetensors\)/)).toBeInTheDocument();
    expect(screen.getByText(/The template and the files agree/)).toBeInTheDocument();
    expect(screen.getByText("tied: not counted")).toBeInTheDocument();

    const openBtn = screen.getByRole("button", { name: /Open in the builder/ });
    expect(openBtn).not.toBeDisabled();
    fireEvent.click(openBtn);

    expect(await screen.findByText(/builder-opened:\?mode=templates&template=decoder:d=2048/)).toBeInTheDocument();
  });

  it("test_REG_1_9_unmapped_model_shows_module_tree_and_disables_builder", async () => {
    renderInspect("/models/inspect/pretrained/florence-2-base");

    expect(await screen.findByText(/Florence-2-base \(safetensors\)/)).toBeInTheDocument();
    expect(screen.getByText("Architecture diagram")).toBeInTheDocument();
    expect(screen.getByText("Vision Tower")).toBeInTheDocument();
    expect(screen.getByText("Language Model")).toBeInTheDocument();
    expect(screen.getByText("Module tree")).toBeInTheDocument();
    expect(screen.getByText("vision_tower")).toBeInTheDocument();
    expect(screen.getByText("language_model")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Open in the builder/ })).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "List" }));
    expect(await screen.findByRole("columnheader", { name: "Repeats" })).toBeInTheDocument();
  });
});
