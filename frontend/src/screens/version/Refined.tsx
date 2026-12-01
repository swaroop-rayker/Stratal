// SCR-03 on a refined version (M13; mockup M13-sheets_v1, G2 2026-12-01; LABEL-1.6): the facts
// of a refine version, the refined caption in the rows table, and both captions side by side in
// the row drawer. Neither caption is highlighted: which is better is the report's question.
import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";

import { api, call } from "../../api/client";
import { Icon } from "../../components/ui";
import { count } from "../../lib/format";
import type { Row, Version } from "./rows";

interface RefineCounts {
  captions: number;
  rows_refined: number;
  rows_not_refined: number;
}

function countsOf(version: Version): RefineCounts | null {
  const own = (version.counts as Record<string, unknown>)["refine"];
  return own && typeof own === "object" ? (own as RefineCounts) : null;
}

/** What the version's job recorded: cache hits and speed. None when the job is gone. */
function useRefineMetrics(version: Version) {
  const job = version.created_by_job_id;
  return useQuery({
    queryKey: ["jobs", job, "refine", version.version_id],
    queryFn: async () => {
      const found = await call(() => api.GET("/api/v1/jobs/{job_id}", { params: { path: { job_id: job ?? "" } } }));
      return found.stages.find((s) => s.name === "refine" && s.output_version_id === version.version_id)?.metrics ?? null;
    },
    enabled: Boolean(job),
    retry: false,
    staleTime: Infinity,
  });
}

/** Catalog names as people write them, for the tile and the drawer. */
const MODEL_NAMES: Record<string, string> = { "qwen3-1.7b-q4km": "Qwen3-1.7B (Q4_K_M)", "florence-2-base": "Florence-2-base", "blip-large": "BLIP-large" };
export const modelName = (name: string | null | undefined) => (name ? (MODEL_NAMES[name] ?? name) : "–");

function Fact({ k, v, d, small }: { k: string; v: ReactNode; d: ReactNode; small?: boolean }) {
  return (
    <div className="stile static">
      <span className="k">{k}</span>
      <span className={small ? "v sm" : "v"}>{v}</span>
      <span className="d">{d}</span>
    </div>
  );
}

const number = (x: unknown) => (typeof x === "number" ? x : null);

/** The LLM's revision, from the first accepted row: the version's config does not hold it. */
function useRevision(version: Version) {
  return useQuery({
    queryKey: ["versions", version.version_id, "refine-revision"],
    queryFn: async () => {
      const page = await call(() =>
        api.GET("/api/v1/versions/{version_id}/rows", { params: { path: { version_id: version.version_id }, query: { status: "accepted", limit: 1 } } }),
      );
      return page.items[0]?.refine_model_revision ?? null;
    },
    retry: false,
    staleTime: Infinity,
  });
}

export function RefineTiles({ version }: { version: Version }) {
  const counts = countsOf(version);
  const metrics = useRefineMetrics(version);
  const revision = useRevision(version).data ?? null;
  const prompt = number((version.config as Record<string, unknown>).prompt_version);
  const rate = number(metrics.data?.captions_per_s);
  const hits = number(metrics.data?.refine_cache_hits);
  const config = version.config as Record<string, unknown>;
  const wait = metrics.isPending && Boolean(version.created_by_job_id);
  const accepted = counts ? counts.rows_refined + counts.rows_not_refined : null;
  return (
    <div className="tiles co-six" aria-busy={wait || undefined}>
      <Fact k="Refined" v={counts ? count(counts.rows_refined) : "–"} d={accepted === null ? "not recorded" : `of ${count(accepted)} accepted rows`} />
      <Fact
        k="Not refined"
        v={counts ? count(counts.rows_not_refined) : "–"}
        d={counts?.rows_not_refined ? "invalid output twice; caption kept" : "every caption has one"}
      />
      <Fact k="Distinct captions" v={counts ? count(counts.captions) : "–"} d={hits === null ? "" : `${count(hits)} from the cache`} />
      <Fact
        k="Speed"
        v={rate ? `${(1 / rate).toFixed(2)} s` : "–"}
        d={rate ? "per caption, on the GPU" : hits !== null && counts && hits === counts.captions ? "all from the cache" : "not recorded"}
      />
      <Fact
        k="Model"
        small
        v={modelName(typeof config.model === "string" ? config.model : null)}
        d={`${revision ? `revision ${revision.slice(0, 7)} · ` : ""}prompt ${prompt ?? "–"}`}
      />
    </div>
  );
}

const NotRefined = () => (
  <span className="rf-none">
    <Icon name="alert" />
    not refined
  </span>
);

/** The rows table's cell: the refined caption, or that an accepted row has none. */
export function RefinedCell({ row }: { row: Row }) {
  if (row.refined_caption) {
    return (
      <td className="caption" title={row.refined_caption}>
        {row.refined_caption}
      </td>
    );
  }
  return <td>{row.refine_reason ? <NotRefined /> : <span className="muted">–</span>}</td>;
}

function Field({ name, value }: { name: string; value: string | null | undefined }) {
  return (
    <>
      <span>{name}</span>
      {value ? <span>{value}</span> : <span className="rf-empty">none</span>}
    </>
  );
}

/** Both captions with their models, then the four fields; or why there is no refined one. */
export function RefinedCaptions({ row }: { row: Row }) {
  if (!row.refined_caption && !row.refine_reason) return null;
  const tags = row.refined_attributes ?? [];
  return (
    <>
      <div className="rf-two">
        <section className="rf-box" aria-label="Caption">
          <h3>Caption</h3>
          <p>{row.caption}</p>
          <small>
            {modelName(row.caption_model)} · {row.caption_model_revision?.slice(0, 7)}
          </small>
          {row.clip_score !== null && row.clip_score !== undefined ? <small>CLIP {row.clip_score.toFixed(3)} · {row.clip_model}</small> : null}
        </section>
        <section className="rf-box" aria-label="Refined caption">
          <h3>Refined caption</h3>
          {row.refined_caption ? (
            <>
              <p>{row.refined_caption}</p>
              <small>
                {modelName(row.refine_model)} · {row.refine_model_revision?.slice(0, 7)}
              </small>
            </>
          ) : (
            <>
              <p>
                <NotRefined />
              </p>
              <small>{row.refine_reason}</small>
            </>
          )}
        </section>
      </div>
      {row.refined_caption ? (
        <div className="kv">
          <Field name="Subject" value={row.refined_subject} />
          <span>Attributes</span>
          {tags.length ? (
            <span className="rf-tags">
              {tags.map((tag, i) => (
                <span key={`${tag}-${String(i)}`} className="rf-tag">{tag}</span>
              ))}
            </span>
          ) : (
            <span className="rf-empty">none</span>
          )}
          <Field name="Setting" value={row.refined_setting} />
          <Field name="Style" value={row.refined_style} />
        </div>
      ) : null}
    </>
  );
}
