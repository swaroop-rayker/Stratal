// SCR-02 v6 (DATA-3.7, DATA-3.6): a dataset's versions grouped by the run that made them,
// and the later versions a selection takes with it (INV-03).
import type { Schemas } from "../../api/client";

type Version = Schemas["Version"];

export interface Run {
  /** The creating job, or null for versions with no job recorded. */
  jobId: string | null;
  state: Version["created_by_job_state"];
  /** Newest first, as the table lists them. */
  versions: Version[];
  /** The stages it made, in the order they ran. */
  chain: string[];
  manifestBytes: number;
  newBytes: number;
  startedAt: string;
}

/** Runs newest first (by their newest version); versions with no job last. */
export function groupByRun(versions: readonly Version[]): Run[] {
  const runs = new Map<string, Version[]>();
  for (const v of versions) {
    const key = v.created_by_job_id ?? "";
    const list = runs.get(key) ?? [];
    list.push(v);
    runs.set(key, list);
  }
  const out: Run[] = [...runs.entries()].map(([key, list]) => {
    const sorted = [...list].sort((a, b) => b.created_at.localeCompare(a.created_at));
    const oldest = sorted[sorted.length - 1] ?? sorted[0];
    return {
      jobId: key === "" ? null : key,
      state: sorted[0]?.created_by_job_state ?? null,
      versions: sorted,
      chain: [...sorted].reverse().map((v) => v.stage),
      manifestBytes: sorted.reduce((sum, v) => sum + v.manifest_bytes, 0),
      newBytes: sorted.reduce((sum, v) => sum + v.new_blob_bytes, 0),
      startedAt: oldest?.created_at ?? "",
    };
  });
  return out.sort((a, b) => {
    if ((a.jobId === null) !== (b.jobId === null)) return a.jobId === null ? 1 : -1;
    return (b.versions[0]?.created_at ?? "").localeCompare(a.versions[0]?.created_at ?? "");
  });
}

/** Each later version of the selected ones → the selected ancestor it goes with. */
export function laterVersions(selected: ReadonlySet<string>, versions: readonly Version[]): Map<string, string> {
  const children = new Map<string, string[]>();
  for (const v of versions) {
    if (v.parent_version_id === null) continue;
    const list = children.get(v.parent_version_id) ?? [];
    list.push(v.version_id);
    children.set(v.parent_version_id, list);
  }
  const goesWith = new Map<string, string>();
  for (const root of selected) {
    const stack = [...(children.get(root) ?? [])];
    while (stack.length > 0) {
      const id = stack.pop() ?? "";
      if (selected.has(id) || goesWith.has(id)) continue;
      goesWith.set(id, root);
      stack.push(...(children.get(id) ?? []));
    }
  }
  return goesWith;
}
