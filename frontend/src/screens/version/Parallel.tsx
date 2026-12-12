// SCR-03 for parallel text (DATA-5.4; SCREENS.md v9 §3f; approved hi-fi M15-sheets_v1 frame B):
// the tiles (pairs per split, mean length per side, the length-ratio histogram, the share
// rejected), the pairs side by side, the pair checks with examples, the row drawer's two sides,
// and the header's actions (Translate a sample, Train a model…). The header, lineage, tabs and
// rows table are SCR-03's own; this file holds only what parallel text adds.
import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { useNavigate } from "react-router";

import { api, call, type Schemas } from "../../api/client";
import { ErrorState } from "../../components/states";
import { Button, Icon, Skeleton } from "../../components/ui";
import { count } from "../../lib/format";
import { langName, rowLabel, scriptFont } from "../../lib/languages";
import { count as versionCount, type Row, type Status, type Version } from "./rows";
import { RowStatus } from "./RowsPanel";

type Stats = Schemas["Stats"];
type Languages = { source: string; target: string } | null | undefined;

export function usePairFacts(id: string, enabled: boolean) {
  return useQuery({
    queryKey: ["versions", id, "pairs"],
    queryFn: () => call(() => api.GET("/api/v1/versions/{version_id}/pairs", { params: { path: { version_id: id } } })),
    enabled,
    staleTime: Infinity,
  });
}

/** A record's two sides, or null when the row holds none (a rejected file, a missing field). */
export function sides(row: Row): { source: string; target: string } | null {
  if (!row.record) return null;
  try {
    const value = JSON.parse(row.record) as Record<string, unknown>;
    return typeof value.source === "string" && typeof value.target === "string" ? { source: value.source, target: value.target } : null;
  } catch {
    return null;
  }
}

const SPLIT_WORD: Record<string, string> = { train: "train", val: "validation", test: "test" };
const SPLIT_ORDER = ["train", "val", "test"];

// ---------------------------------------------------------------------------- region 2, tiles

function Tile({ k, v, s, children }: { k: string; v?: string; s: string; children?: ReactNode }) {
  return (
    <div className="m15-tile">
      <span className="k">{k}</span>
      {children ?? <span className="v">{v}</span>}
      <span className="s" title={s}>{s}</span>
    </div>
  );
}

export function ParallelTiles({ version, stats, pressed, onPress }: {
  version: Version;
  stats: Stats | undefined;
  pressed: Status | null;
  onPress: (s: Status | null) => void;
}) {
  const facts = usePairFacts(version.version_id, true);
  const f = facts.data;
  const languages = f?.languages ?? version.languages;
  const left = versionCount(version, "rejected") + versionCount(version, "duplicate");
  const share = version.row_count ? (left / version.row_count) * 100 : 0;
  const reasons = (stats?.reasons ?? []).filter((r) => r.status !== "accepted").length;
  if (facts.isError) {
    return <ErrorState error={facts.error} title="The pairs' figures could not be loaded" onRetry={() => void facts.refetch()} />;
  }
  const wait = <Skeleton width={64} height={18} />;
  const max = Math.max(1, ...(f?.ratio.counts ?? [0]));
  const splits = f?.by_split
    ? SPLIT_ORDER.filter((s) => f.by_split?.[s] !== undefined).map((s) => `${SPLIT_WORD[s] ?? s} ${count(f.by_split?.[s])}`).join(" · ")
    : "not split yet";
  return (
    <div className="m15-tiles" aria-busy={facts.isPending || undefined}>
      <Tile k="Pairs" s={f ? splits : ""}>{f ? <span className="v">{count(f.pairs)}</span> : wait}</Tile>
      <Tile
        k="Mean length"
        s={languages ? `characters, ${langName(languages.source)} · ${langName(languages.target)}` : "characters, source · target"}
      >
        {f ? <span className="v">{count(Math.round(f.mean_chars.source ?? 0))} · {count(Math.round(f.mean_chars.target ?? 0))}</span> : wait}
      </Tile>
      <Tile k="Length ratio" s={f ? `1.0 … 3.0 · median ${f.ratio.median?.toFixed(2) ?? "–"}` : ""}>
        {f ? (
          <div
            className="m15-spark"
            role="img"
            aria-label={`Length-ratio histogram from 1 to 3 in steps of 0.25: ${f.ratio.counts.map((c) => count(c)).join(", ")} pairs; median ${f.ratio.median?.toFixed(2) ?? "none"}`}
          >
            {f.ratio.counts.map((c, i) => (
              <i key={i} style={{ height: `${String(Math.max(2, (c / max) * 100))}%` }} />
            ))}
          </div>
        ) : (
          wait
        )}
      </Tile>
      <button
        type="button"
        className="m15-tile"
        aria-pressed={pressed === "rejected"}
        aria-label={`Rejected, ${share.toFixed(1)} percent, ${count(left)} pairs${pressed === "rejected" ? ", filtering the rows" : ""}`}
        onClick={() => { onPress(pressed === "rejected" ? null : "rejected"); }}
      >
        <span className="k">Rejected</span>
        <span className="v">{share.toFixed(1)} %</span>
        <span className="s">
          {count(left)} pairs · {reasons} {reasons === 1 ? "reason" : "reasons"}
        </span>
      </button>
    </div>
  );
}

// ---------------------------------------------------------------------------- region 3, rows

export function parallelColumns(languages: Languages): { name: string; lang?: string; width?: number }[] {
  return [
    { name: "Row", width: 112 },
    { name: "Source", lang: languages?.source },
    { name: "Target", lang: languages?.target },
    { name: "Split", width: 96 },
  ];
}

function Side({ text, lang, cls }: { text: string | undefined; lang: string | undefined; cls: string }) {
  return (
    <td className={`${cls} ${scriptFont(lang)}`} lang={lang} title={text}>
      {text ? <span className="m15-clip">{text}</span> : <span className="muted">–</span>}
    </td>
  );
}

export function ParallelCells({ row, languages }: { row: Row; languages: Languages }) {
  const p = sides(row);
  return (
    <>
      <td className="m15-row">
        {rowLabel(row.row_key)}
        {row.status !== "accepted" ? (
          <div>
            <RowStatus status={row.status} />
            {row.reason_code ? <span className="reason"> {row.reason_code}</span> : null}
          </div>
        ) : null}
      </td>
      <Side text={p?.source} lang={languages?.source} cls="m15-src" />
      <Side text={p?.target} lang={languages?.target} cls="m15-tgt" />
      <td>{row.split ? <span className="badge">{SPLIT_WORD[row.split] ?? row.split}</span> : <span className="muted">–</span>}</td>
    </>
  );
}

// ---------------------------------------------------------------------------- region 5, the row drawer

export function ParallelBody({ row, languages }: { row: Row; languages: Languages }) {
  const p = sides(row);
  return (
    <>
      <div className="m15-sides">
        {(["source", "target"] as const).map((side) => {
          const lang = languages?.[side];
          const text = p?.[side] ?? "";
          return (
            <div key={side} style={{ display: "contents" }}>
              <span className="lbl">
                {side === "source" ? "Source" : "Target"}
                {lang ? <span className="m15-lang">{lang}</span> : null}
              </span>
              <span className={`val ${scriptFont(lang)}`} lang={lang}>{text || <span className="muted">empty</span>}</span>
              <span className="len">{count(text.length)} characters{lang ? ` · ${langName(lang)}` : ""}</span>
            </div>
          );
        })}
      </div>
      <div className="kv">
        <span>Row in the file</span>
        <span className="mono">{rowLabel(row.row_key)}</span>
        <span>Split</span>
        <span>{row.split ? SPLIT_WORD[row.split] ?? row.split : "not split yet"}</span>
        {row.dup_of ? (
          <>
            <span>Duplicate of</span>
            <span className="mono">{row.dup_of}</span>
          </>
        ) : null}
      </div>
      {row.status === "rejected" || row.status === "duplicate" ? (
        <p className="foot-note">
          {row.status === "duplicate" ? "Marked a duplicate" : "Rejected"} as <span className="mono">{row.reason_code}</span>
          {row.reason_detail ? ` · ${row.reason_detail}` : ""}: it is not trained on.
        </p>
      ) : null}
    </>
  );
}

// ---------------------------------------------------------------------------- the Reasons tab

/** Each pair check's words (ADR-0028 rule 10; M15-sheets_v1 frame B). */
const REASON_WORDS: Record<string, string> = {
  empty_side: "a side empty after normalisation",
  length_ratio: "longer side over 3 × the shorter",
  script_mismatch: "under half the letters in the language's script",
  too_long: "a side over 1,000 characters",
  exact_duplicate: "the same normalised pair again",
  missing_field: "no string source or target in the record",
  unsupported_format: "not a TSV, CSV, JSONL or Parquet file",
};
const DETAILED = new Set(["length_ratio", "script_mismatch", "too_long"]);

function useExamples(versionId: string, reason: string) {
  return useQuery({
    queryKey: ["versions", versionId, "examples", reason],
    queryFn: () =>
      call(() =>
        api.GET("/api/v1/versions/{version_id}/rows", {
          params: { path: { version_id: versionId }, query: { reason_code: reason, limit: 2 } },
        }),
      ),
    staleTime: Infinity,
  });
}

function short(text: string, n = 60): string {
  return text.length > n ? `${text.slice(0, n - 1)}…` : text;
}

function Example({ row, languages, reason }: { row: Row; languages: Languages; reason: string }) {
  const p = sides(row);
  const src = languages?.source;
  const tgt = languages?.target;
  return (
    <span>
      {DETAILED.has(reason) && row.reason_detail ? <>{row.reason_detail}: </> : null}
      {p ? (
        <>
          <b className={scriptFont(src)} lang={src}>&ldquo;{short(p.source)}&rdquo;</b> →{" "}
          <b className={scriptFont(tgt)} lang={tgt}>&ldquo;{short(p.target)}&rdquo;</b>
        </>
      ) : (
        <span className="mono">{row.row_key}</span>
      )}
      {reason === "exact_duplicate" && row.dup_of ? <> · same as <span className="mono">{rowLabel(row.dup_of)}</span></> : null}
    </span>
  );
}

function ReasonLine({ versionId, code, rows, share, languages, onShow }: {
  versionId: string;
  code: string;
  rows: number;
  share: number;
  languages: Languages;
  onShow: (code: string) => void;
}) {
  const examples = useExamples(versionId, code);
  return (
    <div className="m15-rej" role="listitem">
      <span className="why">
        {code}
        <small>{REASON_WORDS[code] ?? ""}</small>
      </span>
      <span className="cnt">{count(rows)}</span>
      <span className="ex">
        {examples.isPending ? (
          <Skeleton width={240} />
        ) : examples.isError ? (
          <span className="muted">examples could not be loaded</span>
        ) : (
          examples.data.items.map((r) => <Example key={r.row_key} row={r} languages={languages} reason={code} />)
        )}
        <div className="m15-bar" aria-hidden="true">
          <i style={{ width: `${String(Math.max(1, share * 100))}%` }} />
        </div>
      </span>
      <span>
        <Button size="sm" variant="ghost" onClick={() => { onShow(code); }}>
          Show rows
          <Icon name="chevron" />
        </Button>
      </span>
    </div>
  );
}

export function ParallelReasons({ version, stats, onShow }: { version: Version; stats: Stats; onShow: (code: string) => void }) {
  const left = stats.reasons.filter((r) => r.status !== "accepted");
  const total = left.reduce((n, r) => n + r.rows, 0);
  if (left.length === 0) return <p className="foot-note">Every pair is accepted: no reasons to show.</p>;
  return (
    <div className="m15-wrap" role="list" aria-label="Reasons" style={{ maxWidth: 1100 }}>
      {left.map((r) => (
        <ReasonLine
          key={`${r.reason_code}-${r.decided_at_stage}`}
          versionId={version.version_id}
          code={r.reason_code}
          rows={r.rows}
          share={total ? r.rows / total : 0}
          languages={version.languages}
          onShow={onShow}
        />
      ))}
    </div>
  );
}

// ---------------------------------------------------------------------------- region 1, actions

export function ParallelActions({ version, onContinue }: { version: Version; onContinue: () => void }) {
  const navigate = useNavigate();
  const allRejected = versionCount(version, "accepted") === 0;
  const trainWhy = "The translation kinds (MarianMT fine-tune, seq2seq from scratch) come with TRANS-1.2, the next part of M15.";
  return (
    <span className="co-acts">
      <Button
        aria-disabled={allRejected || undefined}
        className={allRejected ? "is-disabled" : undefined}
        title={allRejected ? "No pair was accepted: there is nothing to translate." : "Open Chat in Translate with a random test pair and its reference"}
        onClick={() => { if (!allRejected) void navigate(`/chat?sample=${version.version_id}`); }}
      >
        <Icon name="translate" />
        Translate a sample
      </Button>
      {version.stage === "split" ? (
        <>
          <Button variant="primary" aria-disabled className="is-disabled" title={trainWhy} aria-describedby="why-train-pairs">
            <Icon name="plus" />
            Train a model…
          </Button>
          <span id="why-train-pairs" className="sr-only">{trainWhy}</span>
        </>
      ) : null}
      <Button
        variant={version.stage === "split" ? "secondary" : "primary"}
        aria-disabled={allRejected || undefined}
        className={allRejected ? "is-disabled" : undefined}
        title={allRejected ? "No pair was accepted: there is nothing to continue from." : undefined}
        onClick={() => { if (!allRejected) onContinue(); }}
      >
        <Icon name="branch" />
        Continue the pipeline
      </Button>
    </span>
  );
}
