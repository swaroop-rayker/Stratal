// DATA-3.7: versions grouped by the run that made them; DATA-3.6: a version's later
// versions go with it (INV-03).
import { describe, expect, test } from "vitest";

import type { Schemas } from "../../api/client";
import { groupByRun, laterVersions } from "./runs";

type Version = Schemas["Version"];

function v(id: string, stage: string, parent: string | null, job: string | null, at: string, bytes = 1000): Version {
  return {
    version_id: id, dataset: "coco1k", stage, parent_version_id: parent, content_hash: "", config_hash: "", config: {},
    dtype: "image_caption", row_count: 1000, counts: {}, manifest_path: "", manifest_bytes: bytes, new_blob_bytes: 0,
    schema_version: 1, code_version: null, created_by_job_id: job, created_by_job_state: job ? "completed" : null, created_at: at,
  };
}

// coco1k's real tree (2026-11-29).
const VERSIONS = [
  v("ds_65fe3cd66a1a", "label", "ds_acf73ab0758b", "job_0012", "2026-11-16T13:42:00Z"),
  v("ds_7ffe080f799f", "split", "ds_893b69f5905b", "job_0010", "2026-11-16T13:33:00Z"),
  v("ds_28027327ad3f", "split", "ds_893b69f5905b", "job_0008", "2026-11-16T12:18:30Z"),
  v("ds_893b69f5905b", "filter", "ds_fdc77e3cc586", "job_0008", "2026-11-16T12:18:00Z"),
  v("ds_ef5728d21725", "filter", "ds_fdc77e3cc586", "job_0006", "2026-11-15T16:22:30Z"),
  v("ds_fdc77e3cc586", "label", "ds_acf73ab0758b", "job_0006", "2026-11-15T16:22:00Z"),
  v("ds_acf73ab0758b", "preprocess", "ds_c54a93e02774", "job_0006", "2026-11-15T16:20:00Z"),
  v("ds_c54a93e02774", "clean", "ds_cfaae641e743", "job_0006", "2026-11-15T16:19:30Z"),
  v("ds_cfaae641e743", "ingest", null, "job_0006", "2026-11-15T16:19:00Z"),
  v("ds_0000000000aa", "ingest", null, null, "2026-11-14T10:00:00Z"),
];

describe("runs", () => {
  test("test_DATA_3_7_versions_are_grouped_by_their_run", () => {
    const runs = groupByRun(VERSIONS);
    expect(runs.map((r) => r.jobId)).toEqual(["job_0012", "job_0010", "job_0008", "job_0006", null]);
    const first = runs[3];
    expect(first?.chain).toEqual(["ingest", "clean", "preprocess", "label", "filter"]);
    expect(first?.versions.map((x) => x.stage)).toEqual(["filter", "label", "preprocess", "clean", "ingest"]);
    expect(first?.manifestBytes).toBe(5000);
    expect(runs[2]?.chain).toEqual(["filter", "split"]);
  });

  test("test_DATA_3_6_selecting_a_version_checks_its_later_versions", () => {
    const goes = laterVersions(new Set(["ds_893b69f5905b"]), VERSIONS);
    expect(Object.fromEntries(goes)).toEqual({
      ds_28027327ad3f: "ds_893b69f5905b",
      ds_7ffe080f799f: "ds_893b69f5905b", // made by another run
    });
    const fromRaw = laterVersions(new Set(["ds_cfaae641e743"]), VERSIONS);
    expect(fromRaw.size).toBe(8);
    expect(fromRaw.has("ds_0000000000aa")).toBe(false);
    // A selected descendant is selected, not "goes with".
    const both = laterVersions(new Set(["ds_fdc77e3cc586", "ds_893b69f5905b"]), VERSIONS);
    expect(both.has("ds_893b69f5905b")).toBe(false);
    expect(both.get("ds_ef5728d21725")).toBe("ds_fdc77e3cc586");
  });
});
