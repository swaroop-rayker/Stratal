// LABEL-1.6 on SCR-03 (M13-sheets_v1 frames A and C): a refine version's facts, both captions
// in the table and in the drawer, and why a row has no refined one.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import type { Schemas } from "../../api/client";
import { emptyList, stubApi } from "../../test/api";
import { FakeSource } from "../../test/eventsource";
import { RefinedCell } from "./Refined";
import { VersionScreen } from "./VersionScreen";

type Version = Schemas["Version"];
type Row = Schemas["Row"];

function version(id: string, stage: string, parent: string | null, extra: Partial<Version> = {}): Version {
  return {
    version_id: id, dataset: "coco1k", stage, parent_version_id: parent, content_hash: "a".repeat(64),
    config_hash: "b".repeat(64), config: {}, dtype: "image_caption", row_count: 994, counts: { accepted: 985, filtered: 9 },
    manifest_path: `manifests/${id}.parquet`, manifest_bytes: 10_000, new_blob_bytes: 0, schema_version: 1, code_version: null,
    created_by_job_id: "job_0181", created_by_job_state: "completed", created_at: "2026-12-01T14:01:00Z", ...extra,
  };
}

const REFINE = version("ds_5c0b7e91d2aa", "refine", "ds_893b69f5905b", {
  config: { model: "qwen3-1.7b-q4km", prompt_version: 1 },
  counts: { accepted: 985, filtered: 9, refine: { captions: 941, rows_refined: 983, rows_not_refined: 2 } },
});
const FILTER = version("ds_893b69f5905b", "filter", "ds_65fe3cd66a1a", { config: { clip_threshold: 0.2 } });
const SPLIT = version("ds_0000000000aa", "split", REFINE.version_id);

const row = (key: string, extra: Partial<Row>): Row =>
  ({
    row_key: key, status: "accepted", sha256: "c".repeat(64), derived_sha256: "d".repeat(64), reason_code: null, width: 640, height: 480,
    caption: "A black and white photo of a train at a station.", caption_model: "florence-2-base", caption_model_revision: "00921df00000",
    clip_score: 0.312, clip_model: "clip-vit-b-32-laion2b", refine_model: "qwen3-1.7b-q4km", refine_model_revision: "d7f544e0000", ...extra,
  });

const GOOD = row("000000000328.jpg", {
  refined_subject: "train", refined_attributes: ["old", "steam"], refined_setting: "at a station", refined_style: "",
  refined_caption: "train, old, steam, at a station",
});
const BAD = row("000000000502.jpg", { caption: "A clock on a building.", refine_reason: "invalid_output: attributes: at most 8 items" });
const OUT = row("000000000999.jpg", { status: "filtered", reason_code: "clip_below_threshold", refine_model: null, refine_model_revision: null });

const STATS = {
  version_id: REFINE.version_id, row_count: 994, by_status: { accepted: 985, filtered: 9 }, reasons: [], by_stage: {}, by_split: null,
  clip_score: { count: 985, mean: 0.3, std: 0.04, minimum: 0.2, maximum: 0.4, quantiles: {}, edges: [0, 1], histogram: [985], below: 0, above: 0 },
  size_bytes: { count: 0, mean: null, std: null, minimum: null, maximum: null, quantiles: {}, edges: [1, 2], histogram: [0], below: 0, above: 0 },
};
const JOB = (metrics: Record<string, unknown>) => ({
  id: "job_0181", state: "completed", stages: [{ name: "refine", output_version_id: REFINE.version_id, metrics }],
});

function show(v: Version, ancestors: Version[], extra: Record<string, unknown> = {}, path = "") {
  stubApi({
    [`/api/v1/versions/${v.version_id}`]: v,
    [`/api/v1/versions/${v.version_id}/lineage`]: { version_id: v.version_id, ancestors, descendants: [], in_progress: [] },
    [`/api/v1/versions/${v.version_id}/stats`]: { ...STATS, version_id: v.version_id },
    [`/api/v1/versions/${v.version_id}/rows`]: { items: [GOOD, BAD, OUT], matched: 3, next_cursor: null },
    "/api/v1/jobs/job_0181": JOB({ captions_per_s: 2.857, refine_cache_hits: 40 }),
    "/api/v1/jobs": emptyList,
    ...extra,
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter(
    [{ path: "/versions/:versionId", element: <VersionScreen /> }, { path: "/versions/:versionId/report", element: <p>the report</p> }],
    { initialEntries: [`/versions/${v.version_id}${path}`] },
  );
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  return router;
}

beforeEach(() => { FakeSource.install(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("SCR-03, refined captions", () => {
  test("test_LABEL_1_6_a_refine_versions_facts", async () => {
    show(REFINE, [FILTER]);
    const tile = async (name: string) => within((await screen.findByText(name, { selector: ".k" })).closest(".stile") as HTMLElement);
    expect((await tile("Refined")).getByText("983")).toBeInTheDocument();
    expect((await tile("Refined")).getByText("of 985 accepted rows")).toBeInTheDocument();
    expect((await tile("Not refined")).getByText("2")).toBeInTheDocument();
    expect(await (await tile("Distinct captions")).findByText("40 from the cache")).toBeInTheDocument();
    expect(await (await tile("Speed")).findByText("0.35 s")).toBeInTheDocument();
    expect((await tile("Model")).getByText("Qwen3-1.7B (Q4_K_M)")).toBeInTheDocument();
    expect(await (await tile("Model")).findByText("revision d7f544e · prompt 1")).toBeInTheDocument();
    expect(screen.getByText("983 refined · 2 not")).toBeInTheDocument();
  });

  test("test_LABEL_1_6_the_tiles_do_without_the_job", async () => {
    show({ ...REFINE, created_by_job_id: null, created_by_job_state: null }, [FILTER]);
    const speed = within((await screen.findByText("Speed", { selector: ".k" })).closest(".stile") as HTMLElement);
    expect(speed.getByText("–")).toBeInTheDocument();
    expect(speed.getByText("not recorded")).toBeInTheDocument();
  });

  test("test_LABEL_1_6_the_refined_caption_is_the_column_after_the_caption", async () => {
    show(REFINE, [FILTER]);
    const table = await screen.findByRole("table", { name: "Rows, 3" });
    await waitFor(() => {
      const heads = within(table).getAllByRole("columnheader").map((h) => h.textContent);
      expect(heads).toContain("Refined caption");
      expect(heads.indexOf("Refined caption")).toBe(heads.indexOf("Caption") + 1);
    });
  });

  test("test_LABEL_1_6_a_row_without_a_refined_caption_says_so_and_one_never_tried_does_not", () => {
    // The rows are virtualised and have no height here, so the cell is drawn by itself.
    render(<table><tbody>{[GOOD, BAD, OUT].map((r) => <tr key={r.row_key}><RefinedCell row={r} /></tr>)}</tbody></table>);
    expect(screen.getAllByRole("cell").map((c) => c.textContent)).toEqual(["train, old, steam, at a station", "not refined", "–"]);
  });

  test("test_LABEL_1_6_the_drawer_shows_both_captions_then_the_fields", async () => {
    show(REFINE, [FILTER], {}, `?row=${GOOD.row_key}`);
    const drawer = within(await screen.findByRole("dialog"));
    const raw = within(drawer.getByRole("region", { name: "Caption" }));
    expect(raw.getByText("A black and white photo of a train at a station.")).toBeInTheDocument();
    expect(raw.getByText("Florence-2-base · 00921df")).toBeInTheDocument();
    expect(raw.getByText("CLIP 0.312 · clip-vit-b-32-laion2b")).toBeInTheDocument();
    const refined = within(drawer.getByRole("region", { name: "Refined caption" }));
    expect(refined.getByText("train, old, steam, at a station")).toBeInTheDocument();
    expect(refined.getByText("Qwen3-1.7B (Q4_K_M) · d7f544e")).toBeInTheDocument();
    expect(drawer.getByText("old")).toHaveClass("rf-tag");
    expect(drawer.getByText("steam")).toHaveClass("rf-tag");
    expect(drawer.getByText("none")).toHaveClass("rf-empty"); // the style
    expect(drawer.getAllByText("A black and white photo of a train at a station.")).toHaveLength(1);
  });

  test("test_LABEL_1_6_the_drawer_gives_the_reason_word_for_word", async () => {
    show(REFINE, [FILTER], {}, `?row=${BAD.row_key}`);
    const drawer = within(await screen.findByRole("dialog"));
    const refined = within(drawer.getByRole("region", { name: "Refined caption" }));
    expect(refined.getByText("not refined")).toBeInTheDocument();
    expect(refined.getByText("invalid_output: attributes: at most 8 items")).toBeInTheDocument();
    expect(within(drawer.getByRole("region", { name: "Caption" })).getByText("A clock on a building.")).toBeInTheDocument();
    expect(drawer.queryByText("Subject")).toBeNull();
  });

  test("test_LABEL_1_6_versions_after_refine_show_them_and_versions_before_do_not", async () => {
    show(SPLIT, [REFINE, FILTER], { [`/api/v1/versions/${SPLIT.version_id}/models`]: { items: [] } });
    expect(await screen.findByRole("columnheader", { name: "Refined caption" })).toBeInTheDocument();
    expect(screen.queryByText("Distinct captions")).toBeNull();
  });

  test("test_LABEL_1_6_a_filter_version_has_no_such_column", async () => {
    show(FILTER, []);
    await screen.findByRole("columnheader", { name: "Caption" });
    expect(screen.queryByRole("columnheader", { name: "Refined caption" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Compare the captions" })).toBeNull();
  });

  test("test_LABEL_1_7_the_comparison_opens_from_a_refine_version", async () => {
    const router = show(REFINE, [FILTER]);
    fireEvent.click(await screen.findByRole("button", { name: "Compare the captions" }));
    expect(await screen.findByText("the report")).toBeInTheDocument();
    expect(router.state.location.search).toBe("?kind=caption_compare");
  });
});
