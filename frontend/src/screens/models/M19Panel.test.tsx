import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, expect, test, vi } from "vitest";

import { M19Panel } from "./M19Panel";

afterEach(() => {
  vi.restoreAllMocks();
});

function wrap(ui: React.ReactNode) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return (
    <MemoryRouter>
      <QueryClientProvider client={qc}>{ui}</QueryClientProvider>
    </MemoryRouter>
  );
}

test("test_EVAL_1_9_detection_panel_renders_map_per_class_and_comparison", async () => {
  vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (url.endsWith("/report-systems")) {
      return Promise.resolve(
        new Response(
          JSON.stringify([{ version_id: "mv_222222222222", kind: "scratch", label: "centernet-v1" }]),
          { status: 200 },
        ),
      );
    }
    if (url.endsWith("/reports")) {
      return Promise.resolve(
        new Response(
          JSON.stringify({
            building: null,
            items: [
              {
                id: 91,
                kind: "dense_eval",
                created_at: "2026-12-29T10:00:00Z",
                report: {
                  task: "detection",
                  map_50_95: 0.312,
                  map_50: 0.541,
                  map_75: 0.298,
                  ar_100: 0.422,
                  per_class_ap: { person: 0.612, dog: 0.47 },
                  grid: "reports/91/grid.jpg",
                  comparison: [
                    { model_version_id: "mv_111111111111", map_50_95: 0.312, map_50: 0.541 },
                    { model_version_id: "mv_222222222222", map_50_95: 0.281, map_50: 0.495 },
                  ],
                },
              },
            ],
          }),
          { status: 200 },
        ),
      );
    }
    return Promise.resolve(new Response("{}", { status: 200 }));
  });

  render(wrap(<M19Panel versionId="mv_111111111111" task="detection" />));

  await waitFor(() => {
    expect(screen.getAllByText("0.312").length).toBeGreaterThan(0);
  });
  expect(screen.getAllByText("0.541").length).toBeGreaterThan(0);
  expect(screen.getByText("person")).toBeInTheDocument();
  expect(screen.getByAltText("Held-out evaluation visual grid")).toHaveAttribute(
    "src",
    "/api/v1/reports/91/grid.jpg",
  );
  expect(screen.getByText("centernet-v1")).toBeInTheDocument();
});

test("test_EVAL_1_9_clip_dual_panel_retrieves_images_and_renders_recall_report", async () => {
  const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (url.endsWith("/report-systems")) {
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
    }
    if (url.endsWith("/reports")) {
      return Promise.resolve(
        new Response(
          JSON.stringify({
            building: null,
            items: [
              {
                id: 92,
                kind: "multimodal_eval",
                created_at: "2026-12-29T10:00:00Z",
                report: {
                  variant: "dual",
                  i2t_r1: 0.42,
                  i2t_r5: 0.78,
                  i2t_r10: 0.91,
                  t2i_r1: 0.39,
                  t2i_r5: 0.74,
                  t2i_r10: 0.88,
                  i2t_medr: 2.0,
                  t2i_medr: 2.5,
                  pos_sim_mean: 0.642,
                  neg_sim_mean: 0.081,
                  comparison: [{ model_version_id: "mv_333333333333", i2t_r1: 0.42, t2i_r1: 0.39 }],
                },
              },
            ],
          }),
          { status: 200 },
        ),
      );
    }
    if (url.endsWith("/m19-predict")) {
      return Promise.resolve(
        new Response(
          JSON.stringify({
            task: "multimodal_dual",
            mode: "retrieve",
            query: "a red bus",
            results: [
              { row_key: "img_09.jpg", sha256: "e".repeat(64), score: 0.812, caption: "red double decker bus" },
            ],
            device: "gpu",
            total_ms: 42.1,
          }),
          { status: 200 },
        ),
      );
    }
    return Promise.resolve(new Response("{}", { status: 200 }));
  });

  render(wrap(<M19Panel versionId="mv_333333333333" task="multimodal_dual" />));

  await waitFor(() => {
    expect(screen.getByText(/42\.0% \/ 78\.0% \/ 91\.0%/)).toBeInTheDocument();
  });

  fireEvent.click(screen.getByRole("button", { name: "Retrieve test images" }));
  fireEvent.change(screen.getByLabelText("Retrieval text query"), { target: { value: "a red bus" } });
  fireEvent.click(screen.getByRole("button", { name: "Search test split" }));

  await waitFor(() => {
    expect(screen.getByText("red double decker bus")).toBeInTheDocument();
  });
  expect(fetchMock).toHaveBeenCalledWith(
    "/api/v1/models/mv_333333333333/m19-predict",
    expect.objectContaining({ method: "POST" }),
  );
});

test("test_EVAL_1_9_segmentation_and_captioner_reports_render", async () => {
  vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (url.endsWith("/report-systems")) {
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
    }
    if (url.includes("mv_444444444444")) {
      return Promise.resolve(
        new Response(
          JSON.stringify({
            building: null,
            items: [
              {
                id: 93,
                kind: "dense_eval",
                created_at: "2026-12-29T10:00:00Z",
                report: {
                  task: "segmentation",
                  miou: 0.612,
                  pixel_accuracy: 0.893,
                  macro_dice: 0.724,
                  per_class_iou: { background: 0.88, cat: 0.52 },
                  comparison: [{ model_version_id: "mv_444444444444", miou: 0.612, macro_dice: 0.724 }],
                },
              },
            ],
          }),
          { status: 200 },
        ),
      );
    }
    return Promise.resolve(
      new Response(
        JSON.stringify({
          building: null,
          items: [
            {
              id: 94,
              kind: "multimodal_eval",
              created_at: "2026-12-29T10:00:00Z",
              report: {
                variant: "caption",
                bleu: 18.45,
                cider_d: 0.512,
                clip_score: 0.291,
                perplexity: 12.4,
                samples: [{ pred: "a cat sitting on grass", ref: "a small cat on green grass" }],
                comparison: [{ model_version_id: "mv_555555555555", bleu: 18.45, cider_d: 0.512 }],
              },
            },
          ],
        }),
        { status: 200 },
      ),
    );
  });

  const { unmount } = render(wrap(<M19Panel versionId="mv_444444444444" task="segmentation" />));
  await waitFor(() => {
    expect(screen.getAllByText("0.612").length).toBeGreaterThan(0);
  });
  expect(screen.getByText("89.3%")).toBeInTheDocument();
  unmount();

  render(wrap(<M19Panel versionId="mv_555555555555" task="multimodal_caption" />));
  await waitFor(() => {
    expect(screen.getAllByText("18.45").length).toBeGreaterThan(0);
  });
  expect(screen.getByText("a cat sitting on grass")).toBeInTheDocument();
});

test("test_EVAL_1_10_hybrid_vlm_panel_generates_and_renders_hybrid_eval_report", async () => {
  const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (url.endsWith("/report-systems")) {
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
    }
    if (url.endsWith("/reports")) {
      return Promise.resolve(
        new Response(
          JSON.stringify({
            building: null,
            items: [
              {
                id: 95,
                kind: "hybrid_eval",
                created_at: "2026-12-29T18:00:00Z",
                report: {
                  hybrid_mode: "scratch",
                  test_text_bpb: 1.491,
                  test_text_perplexity: 14.2,
                  baseline_text_bpb: 1.471,
                  bpb_delta: 0.02,
                  forgetting_status: "preserved",
                  bleu: 19.4,
                  cider_d: 0.548,
                  grid: "reports/95/grid.jpg",
                  samples: [{ pred: "a red bus on a road", ref: "a red bus driving on a street" }],
                  text_samples: [
                    { prompt: "How does Stratal hash versions?", completion: "It hashes parent, config, and manifest." },
                  ],
                  comparison: [
                    { model_version_id: "mv_666666666666", test_text_bpb: 1.491, bleu: 19.4, cider_d: 0.548 },
                  ],
                },
              },
            ],
          }),
          { status: 200 },
        ),
      );
    }
    if (url.endsWith("/m19-predict")) {
      return Promise.resolve(
        new Response(
          JSON.stringify({
            task: "multimodal_hybrid",
            hybrid_mode: "scratch",
            mode: "text",
            text: "Version IDs are content-addressed SHA-256 prefixes.",
            device: "gpu",
            total_ms: 64.2,
          }),
          { status: 200 },
        ),
      );
    }
    return Promise.resolve(new Response("{}", { status: 200 }));
  });

  render(wrap(<M19Panel versionId="mv_666666666666" task="multimodal_hybrid" />));

  await waitFor(() => {
    expect(screen.getAllByText("1.491").length).toBeGreaterThan(0);
  });
  expect(screen.getByText(/Retention: preserved/)).toBeInTheDocument();
  expect(screen.getByText("a red bus on a road")).toBeInTheDocument();
  expect(screen.getByText("It hashes parent, config, and manifest.")).toBeInTheDocument();

  fireEvent.change(screen.getByLabelText("Hybrid prompt"), {
    target: { value: "How does Stratal version datasets?" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Generate" }));

  await waitFor(() => {
    expect(screen.getByText("Version IDs are content-addressed SHA-256 prefixes.")).toBeInTheDocument();
  });
  expect(fetchMock).toHaveBeenCalledWith(
    "/api/v1/models/mv_666666666666/m19-predict",
    expect.objectContaining({ method: "POST" }),
  );
});
