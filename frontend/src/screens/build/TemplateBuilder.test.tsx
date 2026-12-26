// SCR-08 Architecture templates gallery & interactive builder tests (BUILD-2.1, BUILD-2.2, BUILD-2.3).
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ArchTemplateBuildResponse, ArchTemplateSummary } from "../../api/builder";
import { BuilderScreen } from "./BuilderScreen";

const TEMPLATES: ArchTemplateSummary[] = [
  {
    id: "vit",
    name: "Vision Transformer (ViT)",
    group: "Vision",
    glyph: "▦",
    blurb: "An image cut into patches, each a token, through a Transformer encoder.",
    data: "labelled_images",
    data_label: "labelled images",
    objective: "classification",
    fields: [
      { key: "image", type: "int", section: "global", help: "Side of input.", min: 16, max: 1024 },
      { key: "patch", type: "int", section: "global", help: "Patch side.", min: 2, max: 64 },
      { key: "layers", type: "int", section: "block", help: "Repeats.", min: 1, max: 96 },
      { key: "classes", type: "int", section: "head", help: "Classes.", min: 2, max: 21843 },
    ],
    defaults: { image: 32, patch: 4, layers: 6, classes: 10 },
    presets: ["ViT-B/16"],
    sections: { global: "Patches and positions", block: "Encoder layer", head: "Head" },
    default_trainable: 2_698_186,
    default_frozen: 0,
    default_active: 2_698_186,
    compatible: true,
    incompatible_reason: null,
    recommended: true,
    recommended_reason: "Fits labelled images directly.",
  },
  {
    id: "decoder",
    name: "Decoder-only LM",
    group: "Language",
    glyph: "▤",
    blurb: "A GPT- or Llama-style language model: causal attention, next-token prediction.",
    data: "text_corpus",
    data_label: "a text corpus",
    objective: "next-token prediction",
    fields: [
      { key: "vocab", type: "int", section: "global", help: "Vocab.", min: 100, max: 262144 },
      { key: "tie", type: "bool", section: "global", help: "Tie output." },
      { key: "layers", type: "int", section: "block", help: "Repeats.", min: 1, max: 96 },
    ],
    defaults: { vocab: 16000, tie: true, layers: 6 },
    presets: ["GPT-2 small", "Qwen3-1.7B shape"],
    sections: { global: "Whole model", block: "Decoder layer" },
    default_trainable: 16_765_056,
    default_frozen: 0,
    default_active: 16_765_056,
    compatible: false,
    incompatible_reason: "Needs a text corpus; this split is labelled images.",
  },
];

function makeBuild(overrides?: Partial<ArchTemplateBuildResponse>): ArchTemplateBuildResponse {
  return {
    template_id: "vit",
    preset: null,
    config: { image: 32, patch: 4, layers: 6, classes: 10 },
    spec: {
      spec_version: 2,
      label: "vit",
      inputs: { image: { kind: "image", dims: [3, 32, 32], source: "image" } },
      blocks: {},
      nodes: [{ id: "head", layer: { type: "linear", out_features: 10, bias: true } }],
      edges: [{ src: "image", src_port: "out", dst: "head", dst_port: "in" }],
      outputs: { logits: { source: "head", source_port: "out", loss: "cross_entropy", target: "label", weight: 1, metric: "accuracy" } },
    },
    diagram: {
      cols: [
        {
          key: "v",
          title: "ViT",
          items: [
            { group: false, id: "image", ty: "", kv: "3 × 32 × 32", out: "pixels", parameters: 0, section: "", lock: true, frozen: false, fixed: 0, res: false, link: "", once: false, row: null },
            {
              group: true,
              id: "vblock",
              label: "Encoder layer",
              count: 6,
              nodes: [
                { group: false, id: "attn", ty: "Self-attention", kv: "3 heads", out: "65 × 192", parameters: 148224, section: "block", lock: false, frozen: false, fixed: 0, res: true, link: "", once: false, row: null },
              ],
              section: "block",
              note: "",
              ptotal: null,
              row: null,
            },
            { group: false, id: "head", ty: "Linear", kv: "", out: "10 classes", parameters: 1930, section: "head", lock: true, frozen: false, fixed: 0, res: false, link: "", once: false, row: null },
          ],
        },
      ],
      links: [],
      inactive: 0,
      parts: [],
    },
    problems: [],
    report: {
      spec_version: 2,
      valid: true,
      buildable: true,
      trainable: true,
      inputs: {},
      outputs: {},
      nodes: [],
      trainable_parameters: 2_698_186,
      active_parameters: 2_698_186,
      frozen_parameters: 0,
      fixed_parameters: 0,
      total_parameters: 2_698_186,
      memory: null,
      problems: [],
      train_problems: [],
      structure_hash: "abc",
    },
    compatible: true,
    incompatible_reason: null,
    trainable_parameters: 2_698_186,
    active_parameters: 2_698_186,
    frozen_parameters: 0,
    fixed_parameters: 0,
    ...overrides,
  };
}

function renderAt(url: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[url]}>
        <Routes>
          <Route path="/models/build" element={<BuilderScreen />} />
          <Route path="/runs/new" element={<div>new-run-page</div>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("SCR-08 Architecture Templates (BUILD-2.1–2.3)", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        const bodyText =
          input instanceof Request
            ? (await input.clone().text()) || "{}"
            : typeof init?.body === "string"
              ? init.body
              : "{}";
        const json = (data: unknown) =>
          Promise.resolve(new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } }));
        if (url.includes("/api/v1/model-specs/schema")) {
          return json({ v2_catalog: [{ type: "linear", title: "Linear", group: "Dense and embedding", origin: "existing", input_ports: ["in"], output_ports: ["out"] }], layer: { $defs: {}, oneOf: [] }, v2_layers: { $defs: {}, oneOf: [] } });
        }
        if (url.includes("/api/v1/model-specs/templates/vit/build")) {
          const body = JSON.parse(bodyText) as { config?: { patch?: number } };
          if (body.config?.patch === 5) {
            return json(
              makeBuild({
                spec: null,
                problems: [{ section: "global", field: "patch", code: "patch_does_not_divide", message: "A 5-pixel patch does not divide a 32-pixel image." }],
                report: null,
              }),
            );
          }
          return json(makeBuild());
        }
        if (url.includes("/api/v1/model-specs/templates/decoder/build")) {
          const body = JSON.parse(bodyText) as { preset?: string | null };
          if (body.preset === "Qwen3-1.7B shape") {
            const baseRep = makeBuild().report;
            return json(
              makeBuild({
                template_id: "decoder",
                preset: "Qwen3-1.7B shape",
                trainable_parameters: 1_720_574_976,
                active_parameters: 1_720_574_976,
                compatible: false,
                incompatible_reason: "Needs a text corpus; this split is labelled images.",
                report: baseRep
                  ? {
                      ...baseRep,
                      trainable: false,
                      trainable_parameters: 1_720_574_976,
                      train_problems: [{ node_id: null, port: null, edge: null, field: "layers", code: "over_param_limit", message: "1.72 B trainable parameters: over §5's 100 M limit.", fixes: [] }],
                    }
                  : null,
              }),
            );
          }
          return json(makeBuild({ template_id: "decoder" }));
        }
        if (url.includes("/api/v1/model-specs/templates")) return json(TEMPLATES);
        if (url.includes("/api/v1/datasets/")) return json({ items: [], next_cursor: null });
        if (url.includes("/api/v1/datasets")) return json({ items: [{ slug: "cifar10", modality: "image" }], next_cursor: null });
        if (url.includes("/api/v1/versions/")) return json({ version_id: "ds_abc", dataset: "cifar10", dtype: "labelled_images", stage: "split" });
        if (url.includes("/api/v1/model-blocks")) return json([]);
        return json({});
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("test_BUILD_2_1_gallery_shows_templates_and_opens_interactive_builder", async () => {
    renderAt("/models/build?mode=templates&version=ds_abc");

    expect(await screen.findByRole("heading", { name: "Choose an architecture" })).toBeInTheDocument();
    expect(screen.getByText("Eligible for this split")).toBeInTheDocument();
    expect(screen.getByText("Not eligible for this split")).toBeInTheDocument();
    expect(screen.getByText("Vision Transformer (ViT)")).toBeInTheDocument();
    expect(screen.getByText("★ Recommended")).toBeInTheDocument();
    expect(screen.getByText("Fits labelled images directly.")).toBeInTheDocument();
    expect(screen.getByText(/Needs a text corpus/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cannot train on this split" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Design only →" })).toBeEnabled();

    fireEvent.click(screen.getByRole("button", { name: /Customize & build/ }));

    expect(await screen.findByRole("heading", { name: "Vision Transformer (ViT)" })).toBeInTheDocument();
    expect(await screen.findByText("× 6")).toBeInTheDocument();
    expect(screen.getByText("No problems")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Continue to training/ })).not.toBeDisabled();
  });

  it("test_BUILD_2_2_field_edit_shows_cross_field_problem_and_disables_training", async () => {
    renderAt("/models/build?mode=templates&template=vit&version=ds_abc");

    const patchInput = await screen.findByLabelText(/patch/i);
    fireEvent.change(patchInput, { target: { value: "5" } });

    await waitFor(() => {
      expect(screen.getAllByText(/5-pixel patch does not divide/).length).toBeGreaterThan(0);
    });
    expect(screen.getByRole("button", { name: /Continue to training/ })).toBeDisabled();
  });

  it("test_BUILD_2_3_list_view_shows_blocks_and_over_limit_preset_blocks_training", async () => {
    renderAt("/models/build?mode=templates&template=decoder&preset=Qwen3-1.7B%20shape&version=ds_abc");

    await waitFor(() => {
      expect(screen.getByText(/1,720,574,976/)).toBeInTheDocument();
    });
    expect(screen.getByText(/over §5's 100 M limit/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Continue to training/ })).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: /^List$/ }));
    expect(await screen.findByRole("columnheader", { name: "Repeats" })).toBeInTheDocument();
    expect(screen.getByText("× 6")).toBeInTheDocument();
  });
});
