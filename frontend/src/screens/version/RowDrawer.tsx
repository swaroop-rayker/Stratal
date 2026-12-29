// SCR-03 regions 8 and 9 (frame B): one row, every manifest field; for a duplicate, its
// group side by side with the kept row marked and the pHash differences highlighted.
// j / k move to the next row without closing; Esc closes.
import { useState } from "react";

import { useCluster, useRows } from "../../api/queries";
import { copy } from "../../components/states";
import { Drawer } from "../../components/Drawer";
import { Badge, Button, Icon, Kbd, StatePill } from "../../components/ui";
import { bytes } from "../../lib/format";
import { dims, hexDiff, imageHash, phashDistance, type Row } from "./rows";
import { RefinedCaptions } from "./Refined";
import { RowStatus } from "./RowsPanel";

const BOX_CAT_COLORS = [
  "var(--cat-1)",
  "var(--cat-2)",
  "var(--cat-3)",
  "var(--cat-4)",
  "var(--cat-5)",
  "var(--cat-6)",
  "var(--cat-7)",
  "var(--cat-8)",
] as const;

export interface ParsedBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  class_id: number;
  iscrowd?: boolean;
}

export function parseRowBoxes(raw: unknown): ParsedBox[] {
  if (typeof raw !== "string" || !raw.trim()) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (b): b is ParsedBox =>
        typeof b === "object" &&
        b !== null &&
        typeof (b as ParsedBox).x1 === "number" &&
        typeof (b as ParsedBox).y1 === "number" &&
        typeof (b as ParsedBox).x2 === "number" &&
        typeof (b as ParsedBox).y2 === "number" &&
        typeof (b as ParsedBox).class_id === "number",
    );
  } catch {
    return [];
  }
}

export function BoxesMasksOverlay({
  row,
  classes,
}: {
  row: Row;
  classes?: string[];
}) {
  const [showBoxes, setShowBoxes] = useState(true);
  const [showMask, setShowMask] = useState(true);
  const [maskOpacity, setMaskOpacity] = useState(55);
  const sha = imageHash(row);
  const maskSha =
    (typeof row.derived_mask_sha256 === "string" && row.derived_mask_sha256) ||
    (typeof row.mask_sha256 === "string" && row.mask_sha256) ||
    null;
  const boxes = parseRowBoxes(row.annotations);

  if (!sha) return null;
  return (
    <div style={{ display: "grid", gap: "var(--sp-2)" }}>
      <div
        style={{
          position: "relative",
          width: "100%",
          borderRadius: "var(--r-md)",
          overflow: "hidden",
          border: "var(--bw) solid var(--border)",
          background: "var(--surface-sunken)",
        }}
      >
        <img
          src={`/api/v1/blobs/${sha}?w=512`}
          alt={`Image of ${row.row_key}`}
          style={{ width: "100%", display: "block" }}
        />
        {maskSha && showMask ? (
          <img
            src={`/api/v1/blobs/${maskSha}?colorize_mask=true`}
            alt={`Semantic mask overlay for ${row.row_key}`}
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              objectFit: "fill",
              opacity: maskOpacity / 100,
              pointerEvents: "none",
            }}
          />
        ) : null}
        {showBoxes && boxes.length > 0 ? (
          <svg
            aria-label={`Bounding box overlay (${String(boxes.length)} boxes)`}
            viewBox="0 0 1000 1000"
            preserveAspectRatio="none"
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              pointerEvents: "none",
            }}
          >
            {boxes.map((b, idx) => {
              const color = BOX_CAT_COLORS[b.class_id % BOX_CAT_COLORS.length] ?? "var(--cat-1)";
              const label = classes?.[b.class_id] ?? `class_${String(b.class_id)}`;
              const x = b.x1 * 1000;
              const y = b.y1 * 1000;
              const w = Math.max(2, (b.x2 - b.x1) * 1000);
              const h = Math.max(2, (b.y2 - b.y1) * 1000);
              return (
                <g key={idx}>
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    fill="none"
                    stroke={color}
                    strokeWidth={3}
                    vectorEffect="non-scaling-stroke"
                  />
                  <rect x={x} y={Math.max(0, y - 24)} width={Math.min(260, label.length * 14 + 16)} height={24} fill="var(--bg)" fillOpacity={0.85} />
                  <text
                    x={x + 6}
                    y={Math.max(17, y - 6)}
                    fill={color}
                    fontSize={16}
                    fontFamily="var(--font-mono)"
                  >
                    {label}
                  </text>
                </g>
              );
            })}
          </svg>
        ) : null}
      </div>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          gap: "var(--sp-3)",
          fontSize: "var(--fs-12)",
        }}
      >
        <label style={{ display: "inline-flex", alignItems: "center", gap: "var(--sp-1)" }}>
          <input
            type="checkbox"
            checked={showBoxes}
            onChange={(e) => { setShowBoxes(e.target.checked); }}
          />
          <span>Show boxes ({boxes.length})</span>
        </label>
        {maskSha ? (
          <>
            <label style={{ display: "inline-flex", alignItems: "center", gap: "var(--sp-1)" }}>
              <input
                type="checkbox"
                checked={showMask}
                onChange={(e) => { setShowMask(e.target.checked); }}
              />
              <span>Show mask</span>
            </label>
            <label style={{ display: "inline-flex", alignItems: "center", gap: "var(--sp-1)" }}>
              <span className="sub">Mask opacity</span>
              <input
                type="range"
                aria-label="Mask opacity"
                min={0}
                max={100}
                value={maskOpacity}
                disabled={!showMask}
                onChange={(e) => { setMaskOpacity(Number(e.target.value)); }}
              />
              <span className="mono sub">{maskOpacity}%</span>
            </label>
          </>
        ) : null}
      </div>
      {boxes.length > 0 ? (
        <div style={{ display: "flex", flexWrap: "wrap", gap: "var(--sp-1)" }}>
          {Array.from(new Set(boxes.map((b) => b.class_id))).map((cid) => (
            <Badge key={cid}>
              {classes?.[cid] ?? `class_${String(cid)}`} × {boxes.filter((b) => b.class_id === cid).length}
            </Badge>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function Hash({ hex, other }: { hex: string; other: string | null | undefined }) {
  return (
    <span className="hash">
      {hexDiff(hex, other).map((part, i) =>
        part.differs ? <mark key={i}>{part.text}</mark> : <span key={i}>{part.text}</span>,
      )}
    </span>
  );
}

function Photo({ row, kept, images }: { row: Row; kept?: boolean; images: boolean }) {
  // A table's or a text's row has a content hash too, but no image to show (owner, 2026-12-09).
  if (!images) return null;
  const sha = imageHash(row);
  return (
    <div className={kept ? "photo kept" : "photo"}>
      {sha ? <img src={`/api/v1/blobs/${sha}?w=512`} alt={`Image of ${row.row_key}`} /> : null}
      {kept ? (
        <span className="tag">
          <StatePill state="completed" label="kept" />
        </span>
      ) : null}
    </div>
  );
}

function short(sha: string | null | undefined): string {
  return sha ? `${sha.slice(0, 8)}…${sha.slice(-8)}` : "–";
}

function Group({ versionId, row, threshold, onOpenRow, images }: {
  versionId: string;
  row: Row;
  threshold: number | null;
  onOpenRow: (key: string) => void;
  images: boolean;
}) {
  const group = useRows(versionId, { dup_group_id: row.dup_group_id ?? "" }, Boolean(row.dup_group_id));
  const members = group.data?.pages.flatMap((p) => p.items) ?? [];
  const kept = members.find((m) => m.dup_of === null) ?? null;
  const others = members.filter((m) => m !== kept);
  const shown = kept ? [kept, ...others.filter((m) => m.row_key === row.row_key), ...others.filter((m) => m.row_key !== row.row_key)] : members;
  const pair = shown.slice(0, 2);
  const distance = phashDistance(pair[0]?.phash, pair[1]?.phash);
  return (
    <>
      <div className="group-head">
        <b>{row.dup_kind === "exact" ? "Exact-duplicate group" : "Near-duplicate group"}</b>
        <span className="mono">{row.dup_group_id}</span>· {members.length || "…"} rows
        {distance !== null ? (
          <>
            {" · pHash distance "}
            <span className="dist">
              {distance}
              {threshold !== null ? ` / ${String(threshold)}` : ""}
            </span>
            {threshold !== null ? <span className="muted">(threshold)</span> : null}
          </>
        ) : null}
      </div>
      <div className="pair">
        {pair.map((m, i) => (
          <div key={m.row_key} className="card-img">
            <Photo row={m} kept={m === kept} images={images} />
            <span className="mono">{m.row_key}</span>
            <span>
              {m.status}
              {m.dup_kind && m !== kept ? ` · ${m.dup_kind}` : ""} · {dims(m.width, m.height) ?? "–"} · {bytes(m.size_bytes)}
            </span>
            {m.phash ? <Hash hex={m.phash} other={pair[1 - i]?.phash} /> : null}
          </div>
        ))}
      </div>
      {members.length > 2 ? (
        <p className="foot-note">
          {members.length - 2} more in this group:{" "}
          {shown.slice(2).map((m) => (
            <span key={m.row_key} className="mono">
              {m.row_key}{" "}
            </span>
          ))}
        </p>
      ) : null}
      {kept && kept.row_key !== row.row_key ? (
        <div style={{ display: "flex", gap: "var(--sp-2)" }}>
          <Button size="sm" onClick={() => { onOpenRow(kept.row_key); }}>
            <Icon name="chevron" />
            Open kept row
          </Button>
        </div>
      ) : null}
    </>
  );
}

/** "sc 1e4b": a semantic cluster's short name, from its ID (DATA-2.3). */
export function clusterName(id: string): string {
  return `sc ${id.slice(0, 4)}`;
}

function Cluster({ versionId, row, onOpenRow, images }: { versionId: string; row: Row; onOpenRow: (key: string) => void; images: boolean }) {
  const cluster = useCluster(versionId, row.semantic_cluster_id ?? null);
  const members = cluster.data?.rows ?? [];
  const shown = [row, ...members.filter((m) => m.row_key !== row.row_key)].slice(0, 2);
  const pair = cluster.data?.pairs.find((p) => shown.length === 2 && [p.a, p.b].includes(shown[0]?.row_key ?? "") && [p.a, p.b].includes(shown[1]?.row_key ?? ""));
  const oneGroup = (cluster.data?.split_groups.length ?? 0) === 1;
  return (
    <>
      <div className="group-head">
        <b>Semantic cluster</b>
        <span className="scchip">{clusterName(row.semantic_cluster_id ?? "")}</span>· {members.length || "…"} rows
      </div>
      <div className="pair">
        {shown.map((m) => (
          <div key={m.row_key} className="card-img">
            <Photo row={m} images={images} />
            <span className="mono">{m.row_key}</span>
            <span>{m.status}{m.split ? ` · ${m.split}` : ""}</span>
          </div>
        ))}
      </div>
      {pair ? (
        <div className="simline">
          similarity <span className="dist">{pair.similarity === null ? "–" : pair.similarity.toFixed(3)}</span>
          {pair.phash_distance !== null ? ` · pHash ${String(pair.phash_distance)} bits apart` : ""}
          {oneGroup && members.some((m) => m.split_group) ? <> · <b style={{ color: "var(--text-primary)" }}>one split group</b> (DATA-4.8)</> : null}
        </div>
      ) : null}
      {members.length > 2 ? (
        <p className="foot-note">
          {members.length - 2} more in this cluster:{" "}
          {members.filter((m) => !shown.includes(m)).map((m) => (
            <button type="button" key={m.row_key} className="linkish mono" onClick={() => { onOpenRow(m.row_key); }}>
              {m.row_key}{" "}
            </button>
          ))}
        </p>
      ) : null}
      <p className="foot-note">
        {row.status === "accepted"
          ? "Every member stays accepted: a semantic cluster is detected, not removed (ADR-0013 rule 3)."
          : "This member was removed as a semantic duplicate (semantic_action: remove)."}
      </p>
    </>
  );
}

export function RowDrawer({ versionId, row, threshold, onClose, onMove, onOpenRow, images = true, classes }: {
  versionId: string;
  row: Row;
  threshold: number | null;
  onClose: () => void;
  onMove: (delta: number) => void;
  onOpenRow: (key: string) => void;
  /** The version holds images; false for tables, texts and pairs: no picture is shown. */
  images?: boolean;
  /** Class list for boxes_masks versions (DATA-5.7). */
  classes?: string[];
}) {
  const hasBoxesOrMask =
    typeof row.annotations === "string" ||
    typeof row.mask_sha256 === "string" ||
    typeof row.derived_mask_sha256 === "string";
  const reason = row.reason_code
    ? `${row.reason_code}${row.dup_of ? ` · ${row.dup_kind ?? ""} duplicate of ${row.dup_of}` : row.reason_detail ? ` · ${row.reason_detail}` : ""}`
    : null;
  return (
    <Drawer
      open
      className="row-drawer"
      title={`Row ${row.row_key}`}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
      heading={
        <span style={{ display: "inline-flex", gap: "var(--sp-2)", alignItems: "center" }}>
          <b>{row.row_key}</b>
          <RowStatus status={row.status} />
        </span>
      }
      keys={
        <>
          <Kbd>j</Kbd>
          <Kbd>k</Kbd>
        </>
      }
      onKeyDown={(e) => {
        if (e.key === "j" || e.key === "k") {
          e.preventDefault();
          onMove(e.key === "j" ? 1 : -1);
        }
      }}
    >
      <span className="sr-only" aria-live="polite">
        {row.row_key}, {row.status}
      </span>
      {row.semantic_cluster_id && row.dup_kind !== "exact" && row.dup_kind !== "near" ? (
        <Cluster versionId={versionId} row={row} onOpenRow={onOpenRow} images={images} />
      ) : row.dup_group_id ? (
        <Group versionId={versionId} row={row} threshold={threshold} onOpenRow={onOpenRow} images={images} />
      ) : images && hasBoxesOrMask ? (
        <BoxesMasksOverlay row={row} classes={classes} />
      ) : images ? (
        <div className="card-img single">
          <Photo row={row} images />
        </div>
      ) : null}
      <RefinedCaptions row={row} />
      <div className="kv">
        <span>Status · decided at</span>
        <span>
          <RowStatus status={row.status} />
          {row.decided_at_stage ? ` · ${row.decided_at_stage}` : ""}
        </span>
        <span>Reason</span>
        <span>{reason ? <span className="mono">{reason}</span> : <span className="muted">–</span>}</span>
        <span>Original</span>
        <span>
          {row.format ?? "–"} · {dims(row.width, row.height) ?? "–"} · {bytes(row.size_bytes)}
        </span>
        <span>SHA-256</span>
        <span className="mono" title={row.sha256 ?? undefined}>{short(row.sha256)}</span>
        <span>Copy</span>
        <span>
          {row.derived_sha256 ? (
            <>
              <span className="mono" title={row.derived_sha256}>{short(row.derived_sha256)}</span> ·{" "}
              {dims(row.derived_width, row.derived_height)}
            </>
          ) : (
            <span className="muted">none: only accepted rows get one</span>
          )}
        </span>
        {row.phash ? (
          <>
            <span>pHash</span>
            <span className="mono">{row.phash}</span>
          </>
        ) : null}
        {row.caption && !row.refined_caption && !row.refine_reason ? (
          <>
            <span>Caption</span>
            <span>{row.caption}</span>
            <span>Caption model</span>
            <span className="mono">
              {row.caption_model} · {row.caption_model_revision?.slice(0, 7)}
            </span>
            <span>CLIP score</span>
            <span className="mono">
              {row.clip_score?.toFixed(3)} · {row.clip_model}
            </span>
          </>
        ) : null}
        {row.split ? (
          <>
            <span>Split · stratum</span>
            <span className="mono">
              {row.split} · {row.split_stratum}
            </span>
          </>
        ) : null}
      </div>
      <div style={{ display: "flex", gap: "var(--sp-2)" }}>
        <Button size="sm" variant="ghost" onClick={() => void copy(row.row_key)}>
          <Icon name="copy" />
          Copy row key
        </Button>
      </div>
    </Drawer>
  );
}
