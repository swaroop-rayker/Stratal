// SCR-03 regions 6 and 7: the rows toolbar and the rows themselves, as a virtualised table
// or a grid of images. Filters live in the URL (status, reason, split, q, view).
import * as Menu from "@radix-ui/react-dropdown-menu";
import { useVirtualizer } from "@tanstack/react-virtual";
import { type CSSProperties, useEffect, useMemo, useRef } from "react";

import { type RowFilters, useRows } from "../../api/queries";
import { EmptyState, ErrorState } from "../../components/states";
import { Button, Icon, Kbd, Skeleton } from "../../components/ui";
import { bytes } from "../../lib/format";
import { useShortcuts } from "../../shell/hooks";
import { type CorpusKind, CorpusCells, corpusColumns } from "./Corpus";
import { dims, imageHash, type Row, STATUS_CLASS, type Status, thumbUrl } from "./rows";
import { RefinedCell } from "./Refined";
import { clusterName } from "./RowDrawer";

export const STATUSES: Status[] = ["accepted", "rejected", "duplicate", "filtered"];
const ROW_HEIGHT = 44;

export function RowStatus({ status }: { status: Status }) {
  return (
    <span className={`rs ${STATUS_CLASS[status]}`}>
      <i />
      {status}
    </span>
  );
}

function Thumb({ row }: { row: Row }) {
  const sha = imageHash(row);
  if (!sha) return <span className="thumb" style={{ "--a": "var(--surface-raised)", "--b": "var(--surface-raised)" } as CSSProperties} />;
  return <img className="thumb" src={thumbUrl(sha, 64)} alt="" loading="lazy" decoding="async" />;
}

const dash = <span className="muted">–</span>;

function Cells({ row, labelled, refined, split, details }: { row: Row; labelled: boolean; refined: boolean; split: boolean; details: boolean }) {
  const reason = row.reason_code ? (
    <td className="reason">
      {row.reason_code}
      {details && row.reason_detail ? ` · ${row.reason_detail}` : ""}
    </td>
  ) : (
    <td className="muted">–</td>
  );
  if (labelled) {
    return (
      <>
        {reason}
        <td className="caption" title={row.caption ?? undefined}>
          {row.caption ?? dash}
        </td>
        {refined ? <RefinedCell row={row} /> : null}
        <td className="r">{row.clip_score === null || row.clip_score === undefined ? dash : row.clip_score.toFixed(3)}</td>
        {split ? <td>{row.split ?? dash}</td> : null}
      </>
    );
  }
  return (
    <>
      {reason}
      <td className="r">{bytes(row.size_bytes)}</td>
      <td className="r">{dims(row.width, row.height) ?? dash}</td>
      <td className="r">{dims(row.derived_width, row.derived_height) ?? dash}</td>
      <td className={row.dup_of ? "id" : "muted"}>{row.dup_of ?? "–"}</td>
      <td className="hash">{row.phash ?? dash}</td>
    </>
  );
}

/** A table's rows: no image, so no thumbnail, dimensions or pHash (SCR-03, DATA-7.5). */
function TableCells({ row, split, dups, details }: { row: Row; split: boolean; dups: boolean; details: boolean }) {
  return (
    <>
      {row.reason_code ? (
        <td className="reason">
          {row.reason_code}
          {details && row.reason_detail ? ` · ${row.reason_detail}` : ""}
        </td>
      ) : (
        <td className="muted">–</td>
      )}
      <td className="r">{bytes(row.size_bytes)}</td>
      {split ? <td>{row.split ?? dash}</td> : null}
      {dups ? <td className={row.dup_of ? "id" : "muted"}>{row.dup_of ?? "–"}</td> : null}
    </>
  );
}

export function RowsPanel({ versionId, filters, setFilter, reasons, splits, labelled, refined = false, view, selected, onSelect, onOpen, corpus = null, tabular = false, documents = [], drawerOpen = false, languages = null }: {
  versionId: string;
  filters: RowFilters;
  setFilter: (patch: Partial<Record<"status" | "reason" | "split" | "q" | "view" | "document" | "text", string | null>>) => void;
  reasons: string[];
  splits: string[];
  labelled: boolean;
  /** Made by the refine stage or after it: the refined caption is a column (LABEL-1.6). */
  refined?: boolean;
  view: "table" | "grid";
  selected: number;
  onSelect: (index: number) => void;
  onOpen: (index: number, rows: Row[]) => void;
  /** A corpus's rows (SCR-03 for corpora): their own columns, no thumbnails or grid. */
  corpus?: CorpusKind | null;
  /** A version without images (tables, texts): its own columns, no thumbnails or grid. */
  tabular?: boolean;
  /** A chunk version's documents, for the document filter. */
  documents?: string[];
  /** The chunk drawer is open: the Document column is dropped to make room. */
  drawerOpen?: boolean;
  /** Parallel text's language pair (M15): pills on the Source and Target headers. */
  languages?: { source: string; target: string } | null;
}) {
  const rows = useRows(versionId, filters);
  const items = useMemo(() => rows.data?.pages.flatMap((p) => p.items) ?? [], [rows.data]);
  const matched = rows.data?.pages[0]?.matched ?? 0;
  const scroller = useRef<HTMLDivElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const split = splits.length > 0;

  const virtual = useVirtualizer({
    count: items.length,
    getScrollElement: () => scroller.current,
    estimateSize: () => ROW_HEIGHT,
    overscan: 12,
    // Before the first measurement (and in tests, which have no layout) assume a window's worth.
    initialRect: { width: 1000, height: 600 },
  });
  const visible = virtual.getVirtualItems();
  const lastVisible = visible[visible.length - 1]?.index ?? 0;
  const { hasNextPage, isFetchingNextPage, fetchNextPage } = rows;
  useEffect(() => {
    if (view === "table" && hasNextPage && !isFetchingNextPage && lastVisible >= items.length - 20) {
      void fetchNextPage();
    }
  }, [view, lastVisible, items.length, hasNextPage, isFetchingNextPage, fetchNextPage]);

  const bindings = useMemo(
    () => ({
      "/": () => search.current?.focus(),
      j: () => {
        const next = Math.min(items.length - 1, selected + 1);
        onSelect(next);
        virtual.scrollToIndex(next);
      },
      k: () => {
        const next = Math.max(0, selected - 1);
        onSelect(next);
        virtual.scrollToIndex(next);
      },
      Enter: () => {
        // Only when no control has focus or a row has it: Enter on a button is the button's.
        const active = document.activeElement;
        if (active && active !== document.body && active.tagName !== "TR") return;
        if (items[selected]) onOpen(selected, items);
      },
    }),
    [items, selected, onSelect, onOpen, virtual],
  );
  useShortcuts(bindings);

  const status = filters.status ?? null;
  const top = visible[0]?.start ?? 0;
  const bottom = virtual.getTotalSize() - (visible[visible.length - 1]?.end ?? 0);
  const withDocument = !drawerOpen;
  // A table's Duplicate-of column only when this page holds a duplicate row.
  const dups = tabular && items.some((r) => r.dup_of);
  const parallel = corpus === "parallel";
  const heads = corpus ? corpusColumns(corpus, withDocument, languages) : null;
  const columns = heads
    ? heads.map((c) => c.name)
    : tabular
      ? ["Row key", "Status", "Reason", "Size", ...(split ? ["Split"] : []), ...(dups ? ["Duplicate of"] : [])]
      : labelled
      ? ["", "Row key", "Status", "Reason", "Caption", ...(refined ? ["Refined caption"] : []), "CLIP", ...(split ? ["Split"] : [])]
      : ["", "Row key", "Status", "Reason", "Size", "Original", "Copy", "Duplicate of", "pHash"];
  const right = new Set(["Size", "Original", "Copy", "pHash", "CLIP", "Tokens", "Characters"]);
  const shownView = corpus || tabular ? "table" : view;

  return (
    <>
      {corpus === "chunks" ? (
        <div className="toolbar co-tools">
          <select
            className="select co-docsel"
            aria-label="Document"
            value={filters.document ?? ""}
            onChange={(e) => { setFilter({ document: e.target.value || null }); }}
          >
            <option value="">Document: all {documents.length || ""}</option>
            {documents.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
          <span className="search">
            <Icon name="search" />
            <input
              ref={search}
              className="input"
              placeholder="Search the text"
              aria-label="Search the text"
              defaultValue={filters.text ?? ""}
              onKeyDown={(e) => {
                if (e.key === "Enter") setFilter({ text: e.currentTarget.value.trim() || null });
                if (e.key === "Escape") e.currentTarget.blur();
              }}
              onBlur={(e) => {
                setFilter({ text: e.currentTarget.value.trim() || null });
              }}
            />
            <Kbd>/</Kbd>
          </span>
          <span className="aside">{rows.data ? `${matched.toLocaleString("en-US")} ${matched === 1 ? "chunk" : "chunks"}` : ""}</span>
        </div>
      ) : (
      <div className="toolbar">
        <span className="group-btns" role="group" aria-label="Status">
          {[null, ...STATUSES].map((s) => (
            <button
              key={s ?? "all"}
              type="button"
              className="btn sm"
              aria-pressed={status === s}
              onClick={() => {
                setFilter({ status: s });
              }}
            >
              {s ? s.charAt(0).toUpperCase() + s.slice(1) : "All"}
            </button>
          ))}
        </span>
        <Menu.Root>
          <Menu.Trigger asChild>
            <Button size="sm" aria-pressed={filters.reason_code !== undefined}>
              {filters.reason_code ?? "Reason"}
              <Icon name="down" />
            </Button>
          </Menu.Trigger>
          <Menu.Portal>
            <Menu.Content className="menu-pop" align="start" sideOffset={4}>
              <Menu.Item onSelect={() => { setFilter({ reason: null }); }}>Any reason</Menu.Item>
              {reasons.map((r) => (
                <Menu.Item key={r} onSelect={() => { setFilter({ reason: r }); }}>
                  <span className="mono">{r}</span>
                </Menu.Item>
              ))}
            </Menu.Content>
          </Menu.Portal>
        </Menu.Root>
        {split && parallel ? (
          <span className="group-btns" role="group" aria-label="Split">
            {[null, ...splits].map((s) => (
              <button key={s ?? "all"} type="button" className="btn sm" aria-pressed={(filters.split ?? null) === s} onClick={() => { setFilter({ split: s }); }}>
                {s === null ? "All" : s === "val" ? "validation" : s}
              </button>
            ))}
          </span>
        ) : split ? (
          <Menu.Root>
            <Menu.Trigger asChild>
              <Button size="sm" aria-pressed={filters.split !== undefined}>
                {filters.split ?? "Split"}
                <Icon name="down" />
              </Button>
            </Menu.Trigger>
            <Menu.Portal>
              <Menu.Content className="menu-pop" align="start" sideOffset={4}>
                <Menu.Item onSelect={() => { setFilter({ split: null }); }}>Any split</Menu.Item>
                {splits.map((s) => (
                  <Menu.Item key={s} onSelect={() => { setFilter({ split: s }); }}>
                    <span className="mono">{s}</span>
                  </Menu.Item>
                ))}
              </Menu.Content>
            </Menu.Portal>
          </Menu.Root>
        ) : null}
        <span className="spacer" />
        <span className="search">
          <Icon name="search" />
          <input
            ref={search}
            className="input"
            placeholder={parallel ? "Find in either language…" : "Row key"}
            aria-label={parallel ? "Find text in either language" : "Filter by row key"}
            defaultValue={(parallel ? filters.text : filters.q) ?? ""}
            onKeyDown={(e) => {
              if (e.key === "Enter") setFilter({ [parallel ? "text" : "q"]: e.currentTarget.value.trim() || null });
              if (e.key === "Escape") e.currentTarget.blur();
            }}
            onBlur={(e) => {
              setFilter({ [parallel ? "text" : "q"]: e.currentTarget.value.trim() || null });
            }}
          />
          <Kbd>/</Kbd>
        </span>
        {corpus || tabular ? null : (
          <span className="group-btns" role="group" aria-label="View">
            <button type="button" className="btn sm" aria-pressed={view === "table"} onClick={() => { setFilter({ view: null }); }}>
              <Icon name="list" />
              Table
            </button>
            <button type="button" className="btn sm" aria-pressed={view === "grid"} onClick={() => { setFilter({ view: "grid" }); }}>
              <Icon name="grid" />
              Grid
            </button>
          </span>
        )}
      </div>
      )}

      {rows.isPending ? (
        <div className="table-wrap" aria-busy="true">
          {[0, 1, 2, 3].map((i) => (
            <div key={i} style={{ display: "flex", gap: "var(--sp-3)", padding: "var(--sp-2)" }}>
              <Skeleton width={32} height={32} />
              <Skeleton width={220} />
              <Skeleton width={80} />
            </div>
          ))}
        </div>
      ) : rows.isError ? (
        <ErrorState error={rows.error} title="Rows could not be loaded" onRetry={() => void rows.refetch()} />
      ) : items.length === 0 ? (
        <EmptyState icon="search" title="No rows match">
          Clear a filter to see more rows.
        </EmptyState>
      ) : shownView === "grid" ? (
        <div className="rows-wrap" ref={scroller}>
          <div className="grid-view" role="listbox" aria-label={`Rows, ${String(matched)}`}>
            {items.map((row, i) => {
              const sha = imageHash(row);
              return (
                <button
                  key={row.row_key}
                  type="button"
                  role="option"
                  className="gcard"
                  aria-selected={i === selected}
                  tabIndex={i === selected ? 0 : -1}
                  onClick={() => { onOpen(i, items); }}
                  onFocus={() => { onSelect(i); }}
                >
                  {sha ? <img src={thumbUrl(sha, 256)} alt="" loading="lazy" /> : <span className="noimg">no image</span>}
                  <span>{row.row_key}</span>
                  <RowStatus status={row.status} />
                </button>
              );
            })}
          </div>
          {rows.hasNextPage ? (
            <p style={{ textAlign: "center" }}>
              <Button size="sm" onClick={() => void rows.fetchNextPage()} disabled={rows.isFetchingNextPage}>
                {rows.isFetchingNextPage ? "Loading…" : `Show more (${String(items.length)} of ${String(matched)})`}
              </Button>
            </p>
          ) : null}
        </div>
      ) : (
        <div className="table-wrap rows-wrap" ref={scroller}>
          <table className="t" aria-label={`Rows, ${String(matched)}`} aria-rowcount={matched + 1}>
            <thead>
              <tr>
                {columns.map((c, i) => (
                  <th key={`${c}-${String(i)}`} className={right.has(c) ? "r" : undefined} style={heads?.[i]?.width ? { width: heads[i].width } : undefined}>
                    {c || <span className="sr-only">Image</span>}
                    {heads?.[i]?.lang ? <> <span className="m15-lang">{heads[i].lang}</span></> : null}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {top > 0 ? <tr aria-hidden="true" style={{ height: top }} /> : null}
              {visible.map((v) => {
                const row = items[v.index] as Row;
                return (
                  <tr
                    key={row.row_key}
                    data-key={row.row_key}
                    aria-rowindex={v.index + 2}
                    aria-selected={v.index === selected}
                    tabIndex={v.index === selected ? 0 : -1}
                    onClick={() => { onSelect(v.index); onOpen(v.index, items); }}
                  >
                    {corpus ? (
                      <CorpusCells kind={corpus} row={row} withDocument={withDocument} languages={languages} />
                    ) : tabular ? (
                      <>
                        <td className="id">{row.row_key}</td>
                        <td>
                          <RowStatus status={row.status} />
                        </td>
                        <TableCells row={row} split={split} dups={dups} details={status === "rejected"} />
                      </>
                    ) : (
                      <>
                        <td>
                          <Thumb row={row} />
                        </td>
                        <td className="id">
                          {row.row_key}
                          {row.semantic_cluster_id ? <span className="scchip" title="Semantic cluster (DATA-2.3)">{clusterName(row.semantic_cluster_id)}</span> : null}
                        </td>
                        <td>
                          <RowStatus status={row.status} />
                        </td>
                        <Cells row={row} labelled={labelled} refined={refined} split={split} details={status === "rejected"} />
                      </>
                    )}
                  </tr>
                );
              })}
              {bottom > 0 ? <tr aria-hidden="true" style={{ height: bottom }} /> : null}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
