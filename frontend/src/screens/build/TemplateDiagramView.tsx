// Generated structure diagram & keyboard-accessible List view for architecture templates
// (BUILD-2.3, SCR-08templates_v1 frames B/C/D). Layout mirrors the approved mockup's FT.render.
import type { DiagramItem, DiagramNode, TemplateDiagram } from "../../api/builder";
import { Icon } from "../../components/ui";
import { count } from "../../lib/format";

const W = 250;
const H = 44;
const GAP = 10;
const GH = 28;
const GP = 8;
const COLGAP = 90;

interface Positioned {
  item: DiagramItem;
  colIndex: number;
  x: number;
  y: number;
  h: number;
}

function heightOf(it: DiagramItem): number {
  return it.group ? GH + it.nodes.length * (H + GP) + GP : H;
}

function layoutDiagram(diagram: TemplateDiagram) {
  const rows = new Map<number, { colIndex: number; item: DiagramItem }[]>();
  const cursor = diagram.cols.map(() => 34);
  diagram.cols.forEach((col, ci) => {
    let r = 0;
    for (const it of col.items) {
      if (it.row !== null) r = it.row;
      const list = rows.get(r) ?? [];
      list.push({ colIndex: ci, item: it });
      rows.set(r, list);
      r += 1;
    }
  });

  const placed = new Map<DiagramItem, Positioned>();
  const sortedRows = [...rows.keys()].sort((a, b) => a - b);
  for (const r of sortedRows) {
    const entries = rows.get(r) ?? [];
    const y = Math.max(...entries.map((e) => cursor[e.colIndex] ?? 34));
    const used = new Map<number, number>();
    for (const e of entries) {
      const yy = used.get(e.colIndex) ?? y;
      const h = heightOf(e.item);
      const x = 12 + e.colIndex * (W + 24 + COLGAP);
      placed.set(e.item, { item: e.item, colIndex: e.colIndex, x, y: yy, h });
      const nextY = yy + h + GAP + 6;
      used.set(e.colIndex, nextY);
      cursor[e.colIndex] = nextY;
    }
  }
  const height = Math.max(240, ...cursor) + 16;
  const width = Math.max(320, 12 + diagram.cols.length * (W + 24 + COLGAP) - COLGAP + 20);
  return { width, height, placed };
}

function paramLabel(n: DiagramNode, show: boolean): string {
  if (!show) return "";
  if (n.frozen) return `frozen · ${count(n.parameters)}`;
  if (n.fixed > 0) return `fixed · ${count(n.fixed)}`;
  return count(n.parameters);
}

export function TemplateDiagramView({
  diagram,
  selectedSection,
  badSections,
  onSelectSection,
}: {
  diagram: TemplateDiagram;
  selectedSection: string | null;
  badSections: Set<string>;
  onSelectSection?: (section: string) => void;
}) {
  const { width, height, placed } = layoutDiagram(diagram);
  const posByRef = new Map<string, { x: number; y: number; h: number; w: number }>();
  const paths: { d: string; cls?: string }[] = [];
  const labels: { x: number; y: number; text: string }[] = [];

  for (const col of diagram.cols) {
    let prev: { y: number; h: number } | null = null;
    for (const it of col.items) {
      const p = placed.get(it);
      if (!p) continue;
      posByRef.set(`${col.key}.${it.id}`, { x: p.x, y: p.y, h: p.h, w: W + 24 });
      if (prev) {
        paths.push({ d: `M${String(p.x + (W + 24) / 2)} ${String(prev.y + prev.h)} V${String(p.y)}` });
      }
      if (it.group) {
        let cy = p.y + GH;
        it.nodes.forEach((n, idx) => {
          if (idx > 0) {
            paths.push({
              d: `M${String(p.x + 14 + (W - 4) / 2)} ${String(cy - GP)} V${String(cy)}`,
            });
          }
          if (n.res) {
            paths.push({
              cls: "res",
              d: `M${String(p.x + 10 + W)} ${String(cy + 4)} h8 V${String(cy + H - 4)} h-8`,
            });
          }
          cy += H + GP;
        });
      }
      prev = { y: p.y, h: p.h };
    }
  }

  for (const link of diagram.links) {
    const a = posByRef.get(`${link.from_ref[0]}.${link.from_ref[1]}`);
    const z = posByRef.get(`${link.to_ref[0]}.${link.to_ref[1]}`);
    if (!a || !z) continue;
    const ay = link.skip ? a.y + 14 : a.y + Math.min(22, a.h / 2);
    const zy = link.skip ? z.y + 14 : z.y + Math.min(14, z.h / 2);
    const right = a.x < z.x;
    const ax = right ? a.x + a.w : a.x;
    const zx = right ? z.x : z.x + z.w;
    const mx = link.skip ? ax + (zx - ax) / 2 : ax + (right ? 30 : -30);
    paths.push({
      cls: link.skip ? "skip2" : "mem2",
      d: `M${String(ax)} ${String(ay)} H${String(mx)} V${String(zy)} H${String(zx)}`,
    });
    if (link.label) {
      labels.push({ x: Math.min(ax, mx) + 4, y: ay - 5, text: link.label });
    }
  }

  function pick(sec: string) {
    if (sec && onSelectSection) onSelectSection(sec);
  }

  return (
    <div className="ft-canvas-scroll" role="region" aria-label="Architecture structure diagram">
      <div className="ft-canvas2" style={{ width, height }}>
        <svg className="ft-edges" width={width} height={height} aria-hidden="true">
          {paths.map((p, i) => (
            <path key={i} className={p.cls} d={p.d} />
          ))}
          {labels.map((l, i) => (
            <text key={i} x={l.x} y={l.y}>
              {l.text}
            </text>
          ))}
        </svg>

        {diagram.cols.map((col, ci) => (
          <div
            key={col.key}
            className="ft-coltitle"
            style={{ left: 12 + ci * (W + 24 + COLGAP), width: W + 24 }}
          >
            {col.title}
          </div>
        ))}

        {diagram.cols.flatMap((col) =>
          col.items.map((it) => {
            const p = placed.get(it);
            if (!p) return null;
            const isSel = selectedSection !== null && it.section === selectedSection;
            const isBad = badSections.has(it.section);

            if (it.group) {
              const each =
                it.ptotal === null
                  ? it.nodes.reduce((sum, n) => sum + n.parameters, 0)
                  : null;
              return (
                <div key={`${col.key}.${it.id}`}>
                  <div
                    className={`ft-stack${isSel ? " on" : ""}${isBad ? " bad" : ""}`}
                    tabIndex={0}
                    role="button"
                    aria-label={`${it.label} repeated ${String(it.count)} times`}
                    style={{ left: p.x, top: p.y, width: W + 24, height: p.h }}
                    onClick={() => { pick(it.section); }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        pick(it.section);
                      }
                    }}
                  >
                    <div className="t">
                      <span>{it.label}</span>
                      <span className="x">× {it.count}</span>
                      {isBad ? <Icon name="alert" /> : null}
                      {it.note ? <span className="nt">{it.note}</span> : null}
                      <span className="p">
                        {each !== null
                          ? `${count(each)} each`
                          : `${count(it.ptotal ?? 0)} in all`}
                      </span>
                    </div>
                  </div>
                  {it.nodes.map((n, idx) => {
                    const ny = p.y + GH + idx * (H + GP);
                    return (
                      <div
                        key={`${col.key}.${it.id}.${n.id}`}
                        className={`gn${n.lock ? " lock" : ""}${n.frozen ? " muted" : ""}`}
                        tabIndex={0}
                        role="button"
                        style={{ left: p.x + 14, top: ny, width: W - 4 }}
                        onClick={() => { pick(n.section || it.section); }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            pick(n.section || it.section);
                          }
                        }}
                      >
                        <div className="h">
                          {n.lock ? <Icon name="db" /> : null}
                          <span className="id">{n.id}</span>
                          <span className="ty">{n.ty}</span>
                          <span className="kv">{n.kv}</span>
                        </div>
                        <div className="f">
                          <span>{n.out}</span>
                          <span className="p">{paramLabel(n, it.ptotal === null)}</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              );
            }

            return (
              <div
                key={`${col.key}.${it.id}`}
                className={`gn${it.lock ? " lock" : ""}${it.frozen ? " muted" : ""}${isSel ? " on" : ""}${isBad ? " bad" : ""}`}
                tabIndex={0}
                role="button"
                style={{ left: p.x, top: p.y, width: W + 24 }}
                onClick={() => { pick(it.section); }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    pick(it.section);
                  }
                }}
              >
                <div className="h">
                  {it.lock ? <Icon name="db" /> : null}
                  <span className="id">{it.id}</span>
                  <span className="ty">{it.ty}</span>
                  <span className="kv">{it.kv}</span>
                </div>
                <div className="f">
                  <span>{it.out}</span>
                  <span className="p">{paramLabel(it, true)}</span>
                </div>
              </div>
            );
          }),
        )}
      </div>
    </div>
  );
}

export function TemplateListView({
  diagram,
  onSelectSection,
}: {
  diagram: TemplateDiagram;
  onSelectSection?: (section: string) => void;
}) {
  return (
    <div className="ff-list-wrap">
      <div className="table-wrap">
        <table className="t dense">
          <thead>
            <tr>
              <th>Column</th>
              <th>Block / layer</th>
              <th>Repeats</th>
              <th>Details</th>
              <th className="r">Parameters</th>
            </tr>
          </thead>
          <tbody>
            {diagram.cols.flatMap((col) =>
              col.items.map((it) => {
                const total = it.group
                  ? (it.ptotal ??
                    it.nodes.reduce((sum, n) => sum + n.parameters, 0) * it.count)
                  : it.parameters;
                const label = it.group ? it.label : `${it.id}${it.ty ? ` · ${it.ty}` : ""}`;
                const details = it.group
                  ? it.nodes.map((n) => n.ty || n.id).join(" → ")
                  : [it.kv, it.out].filter(Boolean).join(" · ");
                return (
                  <tr
                    key={`${col.key}.${it.id}`}
                    onClick={() => {
                      if (it.section && onSelectSection) onSelectSection(it.section);
                    }}
                  >
                    <td>{col.title}</td>
                    <td className="mono">{label}</td>
                    <td className="mono">{it.group ? `× ${String(it.count)}` : "× 1"}</td>
                    <td>{details}</td>
                    <td className="r">
                      {!it.group && it.frozen
                        ? `frozen · ${count(total)}`
                        : count(total)}
                    </td>
                  </tr>
                );
              }),
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
