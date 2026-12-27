import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";

import { GenPanel } from "./GenPanel";

afterEach(() => {
  vi.restoreAllMocks();
});

function wrap(ui: React.ReactNode) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return <QueryClientProvider client={qc}>{ui}</QueryClientProvider>;
}

test("test_IMG_1_5_gen_panel_submits_sample_request_and_renders_images", async () => {
  const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (url.endsWith("/reports")) {
      return Promise.resolve(new Response(JSON.stringify({ items: [], building: null }), { status: 200 }));
    }
    if (url.endsWith("/sample")) {
      return Promise.resolve(
        new Response(
          JSON.stringify({
            generation_id: "gen_abc123456789",
            job_id: "job_0500",
            state: "queued",
            seed: 42,
            images: 2,
            sampler: "euler",
            model_version_id: "mv_111111111111",
          }),
          { status: 202 },
        ),
      );
    }
    if (url.includes("/generations/gen_abc123456789")) {
      return Promise.resolve(
        new Response(
          JSON.stringify({
            id: "gen_abc123456789",
            job_state: "completed",
            images: [
              { n: 0, seed: 42, url: "/api/v1/generations/gen_abc123456789/images/0" },
              { n: 1, seed: 43, url: "/api/v1/generations/gen_abc123456789/images/1" },
            ],
            seconds: 3.2,
            peak_vram_reserved_mb: 2100,
          }),
          { status: 200 },
        ),
      );
    }
    return Promise.resolve(new Response("{}", { status: 200 }));
  });

  render(wrap(<GenPanel versionId="mv_111111111111" />));
  fireEvent.click(screen.getByRole("button", { name: /Generate 4 samples/i }));

  await waitFor(() => {
    expect(screen.getByAltText("Sample seed 42")).toBeInTheDocument();
  });
  expect(screen.getByAltText("Sample seed 43")).toBeInTheDocument();
  expect(fetchMock).toHaveBeenCalledWith(
    "/api/v1/models/mv_111111111111/sample",
    expect.objectContaining({ method: "POST" }),
  );
});

test("test_EVAL_1_8_gen_panel_renders_clip_fid_diversity_memorization_and_comparison", async () => {
  vi.spyOn(globalThis, "fetch").mockResolvedValue(
    new Response(
      JSON.stringify({
        items: [
          {
            id: 77,
            kind: "gen_eval",
            created_at: "2026-12-27T10:00:00Z",
            report: {
              gen_family: "unet",
              sampler: "euler",
              num_samples: 500,
              clip_fid: 18.42,
              inception_fid: 74.15,
              diversity: 0.412,
              memorization: { mean_nn_sim: 0.61, p95_nn_sim: 0.718, max_nn_sim: 0.81 },
              systems: [
                {
                  version_id: "mv_111111111111",
                  gen_family: "unet",
                  sampler: "euler",
                  num_samples: 500,
                  clip_fid: 18.42,
                  inception_fid: 74.15,
                  diversity: 0.412,
                  memorization: { mean_nn_sim: 0.61, p95_nn_sim: 0.718, max_nn_sim: 0.81 },
                },
              ],
            },
          },
        ],
        building: null,
      }),
      { status: 200 },
    ),
  );

  render(wrap(<GenPanel versionId="mv_111111111111" />));
  await waitFor(() => {
    expect(screen.getAllByText("18.42").length).toBeGreaterThanOrEqual(1);
  });
  expect(screen.getByText("74.15")).toBeInTheDocument();
  expect(screen.getAllByText("0.412").length).toBeGreaterThanOrEqual(1);
  expect(screen.getByText("0.718")).toBeInTheDocument();
});
