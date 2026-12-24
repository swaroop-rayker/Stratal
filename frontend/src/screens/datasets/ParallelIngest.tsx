// The Start pipeline drawer's ingest for Parallel text (DATA-5.4; SCREENS.md v9 §3f; approved
// hi-fi M15-sheets_v1 frame A): the columns and languages as a two-column form, the file's own
// split as a switch, Sample under Advanced, and a five-pair preview that follows the fields
// (POST /pipelines/preview). A column whose script does not fit its language is flagged here,
// before Start, as the ingest would refuse it.
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";

import { ApiError, api, call, type Schemas } from "../../api/client";
import { Button, Icon, Skeleton } from "../../components/ui";
import { bytes, count } from "../../lib/format";
import { isLang, type Lang, LANG_NAMES, LANGS, scriptFont } from "../../lib/languages";

type Preview = Schemas["PipelinePreview"];

/** ``stages.ingest.pairs_text`` as the drawer holds it (ADR-0028 rule 9). */
export interface PairsText {
  source_column?: string;
  target_column?: string;
  source_lang?: Lang;
  target_lang?: Lang;
  own_split?: boolean;
  sample_train?: number | null;
  sample_seed?: number;
}

/** The pair checks clean_text runs (ADR-0028 rule 10), shown with Advanced's summary. */
const CHECKS = "length ratio ≤ 3 · at most 1,000 characters";
const SPLIT_WORD: Record<string, string> = { train: "train", val: "validation", test: "test" };

/** Why Start cannot go yet, from the parallel-text fields, or null. */
export function pairsWhy(pairs: PairsText, problem: string | null): string | null {
  if (!pairs.source_column || !pairs.target_column) return "Choose the source and target columns";
  if (!pairs.source_lang || !pairs.target_lang) return "Choose the two languages";
  if (pairs.source_lang === pairs.target_lang) return "The two languages must differ";
  return problem;
}

export function usePairsPreview(path: string, pairs: PairsText) {
  const [key, setKey] = useState({ path, pairs: pick(pairs) });
  // Typing in a field should not send a request per key: follow the fields after a pause.
  useEffect(() => {
    const next = { path, pairs: pick(pairs) };
    const timer = window.setTimeout(() => { setKey(next); }, 250);
    return () => { window.clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the picked fields are the key
  }, [path, pairs.source_column, pairs.target_column, pairs.source_lang, pairs.target_lang]);
  return useQuery({
    queryKey: ["pipelines", "preview", key],
    queryFn: () =>
      call(() =>
        api.POST("/api/v1/pipelines/preview", {
          body: { dataset_type: "parallel_text", source: { kind: "folder", path: key.path }, pairs_text: key.pairs },
        }),
      ),
    enabled: key.path !== "",
    placeholderData: keepPreviousData,
    staleTime: 60_000,
    retry: false,
  });
}

function pick(pairs: PairsText) {
  return {
    source_column: pairs.source_column ?? null,
    target_column: pairs.target_column ?? null,
    source_lang: pairs.source_lang ?? null,
    target_lang: pairs.target_lang ?? null,
  };
}

function ownSplitNote(preview: Preview): string {
  const kept = preview.files.filter((f) => f.split === "val" || f.split === "test");
  const parts = kept.map((f) => `${SPLIT_WORD[f.split ?? ""] ?? f.split ?? ""} (${count(f.rows)})`);
  const train = preview.files.some((f) => f.split === "train");
  return `${parts.length ? `The ${kept.map((f) => SPLIT_WORD[f.split ?? ""]).join(" and ")} files in this folder are kept as ${parts.join(" and ")}` : "Each file keeps its split"}${train ? "; the training file fills train." : "."}`;
}

function Pill({ lang, warn }: { lang: string | null | undefined; warn?: boolean }) {
  return lang ? <span className={warn ? "m15-lang warn" : "m15-lang"}>{lang}</span> : null;
}

export function ParallelFields({ path, pairs, onChange, preview, error }: {
  path: string;
  pairs: PairsText;
  onChange: (pairs: PairsText) => void;
  preview: ReturnType<typeof usePairsPreview>;
  error?: string;
}) {
  const [advanced, setAdvanced] = useState(false);
  const found = preview.data;
  // The folder's defaults fill the fields once, before the person changes them.
  useEffect(() => {
    if (!found || found.path !== path) return;
    const filled: PairsText = { ...pairs };
    let changed = false;
    for (const k of ["source_column", "target_column"] as const) {
      if (!filled[k] && found[k]) { filled[k] = found[k] ?? undefined; changed = true; }
    }
    for (const k of ["source_lang", "target_lang"] as const) {
      const v = found[k];
      if (!filled[k] && isLang(v)) { filled[k] = v; changed = true; }
    }
    if (filled.own_split === undefined && found.own_split) { filled.own_split = true; changed = true; }
    if (changed) onChange(filled);
  }, [found, path, pairs, onChange]);

  if (!path) return <div className="m15-frm"><span className="m15-note full">Choose the source folder first.</span></div>;
  const columns = found?.columns ?? [];
  const set = (patch: Partial<PairsText>) => { onChange({ ...pairs, ...patch }); };
  const sample = pairs.sample_train ?? null;
  const summary = `${sample ? `sample ${count(sample)} training pairs · seed ${String(pairs.sample_seed ?? 0)}` : "every training pair"} · ${CHECKS}`;
  const failed = preview.error instanceof ApiError ? preview.error.problem : null;

  const columnSelect = (id: string, label: string, key: "source_column" | "target_column") => (
    <div className="field">
      <label htmlFor={id}>{label} <span className="type">{key}</span></label>
      <select id={id} className="select mono" value={pairs[key] ?? ""} onChange={(e) => { set({ [key]: e.target.value }); }}>
        <option value="" disabled>{found ? "Choose a column" : "Reading the folder…"}</option>
        {columns.map((c) => <option key={c} value={c}>{c}</option>)}
        {pairs[key] && !columns.includes(pairs[key] ?? "") ? <option value={pairs[key]}>{pairs[key]}</option> : null}
      </select>
    </div>
  );
  const langSelect = (id: string, label: string, key: "source_lang" | "target_lang") => (
    <div className="field">
      <label htmlFor={id}>{label} <span className="type">{key}</span></label>
      <select id={id} className="select" value={pairs[key] ?? ""} onChange={(e) => { if (isLang(e.target.value)) set({ [key]: e.target.value }); }}>
        <option value="" disabled>Choose a language</option>
        {LANGS.map((l) => <option key={l} value={l}>{LANG_NAMES[l]}</option>)}
      </select>
    </div>
  );

  return (
    <>
      <div className="m15-frm">
        <div className="field full">
          <label>Files <span className="type">pairs_text</span></label>
          {found ? (
            <div className="m15-files">
              {found.files.map((f) => (
                <span key={f.path}>
                  <b>{f.path}</b> · {bytes(f.bytes)} · {count(f.rows)} rows{f.split ? ` · ${SPLIT_WORD[f.split] ?? f.split}` : ""}
                </span>
              ))}
            </div>
          ) : failed ? null : (
            <Skeleton width={300} />
          )}
          <small>TSV, CSV, JSONL or Parquet; every such file in the folder is read. A <span className="mono">translation</span> column of language codes is read as pairs.</small>
        </div>
        {columnSelect("pt-src-col", "Source column", "source_column")}
        {columnSelect("pt-tgt-col", "Target column", "target_column")}
        {langSelect("pt-src-lang", "Source language", "source_lang")}
        {langSelect("pt-tgt-lang", "Target language", "target_lang")}
        <div className="field full">
          <label className="m15-sw">
            <input
              type="checkbox"
              checked={pairs.own_split ?? false}
              disabled={found ? !found.own_split && !pairs.own_split : true}
              onChange={(e) => { set({ own_split: e.target.checked }); }}
            />
            Use the file&apos;s own split
          </label>
          <small>
            {found && !found.own_split
              ? "Not every file's name starts with train, validation (or dev) or test, so the split stage draws the splits."
              : found && pairs.own_split
                ? ownSplitNote(found)
                : "Off: the split stage draws train, validation and test by seed."}
          </small>
        </div>
        <div className="field full">
          <div className="m15-fold">
            <Button size="sm" variant="ghost" aria-expanded={advanced} onClick={() => { setAdvanced(!advanced); }}>
              <Icon name={advanced ? "down" : "chevron"} />
              Advanced
            </Button>
            {advanced ? null : <span className="sum">{summary}</span>}
          </div>
        </div>
        {advanced ? (
          <>
            <div className="field">
              <label htmlFor="pt-sample">Sample <span className="type">sample_train</span></label>
              <input
                id="pt-sample"
                className="input mono"
                inputMode="numeric"
                placeholder="every pair"
                value={sample ?? ""}
                onChange={(e) => {
                  const digits = e.target.value.replace(/\D/g, "");
                  set({ sample_train: digits ? Number(digits) : null });
                }}
              />
              <small>Training pairs drawn from those that pass the checks; validation and test are all kept.</small>
            </div>
            <div className="field">
              <label htmlFor="pt-seed">Seed <span className="type">sample_seed</span></label>
              <input
                id="pt-seed"
                className="input mono"
                inputMode="numeric"
                value={pairs.sample_seed ?? 0}
                onChange={(e) => { set({ sample_seed: Number(e.target.value.replace(/\D/g, "") || "0") }); }}
              />
              <small>The same seed draws the same pairs. The checks: {CHECKS}.</small>
            </div>
          </>
        ) : null}
        {error ? <small className="err full" role="alert">{error}</small> : null}
      </div>
      <PairsPreview preview={preview} pairs={pairs} />
    </>
  );
}

function PairsPreview({ preview, pairs }: { preview: ReturnType<typeof usePairsPreview>; pairs: PairsText }) {
  const found = preview.data;
  const failed = preview.error instanceof ApiError ? preview.error.problem : null;
  const problem = found?.problem ?? null;
  const src = pairs.source_lang;
  const tgt = pairs.target_lang;
  const low = (side: "source" | "target") => {
    const share = found?.script[side].share;
    return share !== null && share !== undefined && share < 0.5;
  };
  return (
    <div>
      <div className="m15-prevhead">
        <b>Preview</b>
        <span className="m15-note">first 5 pairs, before cleaning</span>
        <span className="spacer" />
        {preview.isFetching ? <span className="spinner" aria-label="Reading the folder" /> : null}
        {src && tgt ? <span className="m15-lang">{src} → {tgt}</span> : null}
      </div>
      {failed ? (
        <div className="m15-warn" role="alert">
          <Icon name="alert" />
          <span><b>{failed.title}</b> {failed.detail}</span>
        </div>
      ) : problem ? (
        <div className="m15-warn" role="alert" style={{ marginBottom: "var(--sp-2)" }}>
          <Icon name="alert" />
          <span><b>{problem.title}</b> {problem.detail} The ingest would stop before writing a version.</span>
        </div>
      ) : null}
      {failed ? null : !found ? (
        <div className="m15-wrap" aria-busy="true" style={{ padding: "var(--sp-2)" }}>
          <Skeleton width={360} />
        </div>
      ) : found.pairs.length === 0 ? (
        <div className="m15-wrap" style={{ padding: "var(--sp-2) var(--sp-3)" }}>
          <span className="m15-note">Choose the two columns to see pairs.</span>
        </div>
      ) : (
        <div className="m15-wrap">
          <table className="m15-prev" aria-label="The first 5 pairs">
            <thead>
              <tr>
                <th style={{ width: "44%" }}>Source <Pill lang={src} warn={low("source")} /></th>
                <th>Target <Pill lang={tgt} warn={low("target")} /></th>
              </tr>
            </thead>
            <tbody>
              {found.pairs.map((p, i) => (
                <tr key={i}>
                  <td className={scriptFont(src)} lang={src} title={p.source ?? undefined}>{p.source ?? <span className="muted">missing</span>}</td>
                  <td className={scriptFont(tgt)} lang={tgt} title={p.target ?? undefined}>{p.target ?? <span className="muted">missing</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
