// SCR-12, the suite assistant (LLM-4.1; mockup SCR-12auto_v1 frame B, G2 2026-12-01): its
// look-ups as folded rows under the answer, the answer's IDs as links, and what in the answer
// is in no look-up marked "unverified" with an icon and the word, never by colour alone.
import { type ReactNode, useId, useState } from "react";
import { Link } from "react-router";

import type { LookUp } from "../../api/chat";
import { Icon } from "../../components/ui";

const ID = /\b(?:ds|mv|ml|job|st)_[0-9a-z]+\b/gi;
/** Not shown: they are there to link a row to its screen. */
const LINK_ONLY = new Set(["lineage"]);

/** The screen an ID opens, when the ID alone says which. A model version needs its lineage. */
function target(written: string, row?: Record<string, unknown>): string | null {
  const id = written.toLowerCase(); // "Job_0140", at the start of a sentence
  if (id.startsWith("ds_")) return `/versions/${id}`;
  if (id.startsWith("job_")) return `/jobs/${id}`;
  if (id.startsWith("st_")) return `/studies/${id}`;
  if (id.startsWith("ml_")) return `/models/${id}`;
  if (id.startsWith("mv_") && typeof row?.lineage === "string") return `/models/${row.lineage}?version=${id}`;
  return null;
}

function IdLink({ id, row }: { id: string; row?: Record<string, unknown> }) {
  const to = target(id, row);
  return to ? (
    <Link className="ch-link mono" to={to}>
      {id}
    </Link>
  ) : (
    <span className="mono">{id}</span>
  );
}

function escape(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** The answer, with its unverified numbers and IDs marked and its other IDs linked. */
export function CheckedText({ text: said, unverified }: { text: string; unverified: string[] }) {
  const text = said.replaceAll("`", ""); // the model's code marks: an ID is drawn as one anyway
  const marked = new Set(unverified);
  // Longest first, and never inside a longer number: "2" is not marked in "0.2" or "12".
  const tokens = [...unverified].sort((a, b) => b.length - a.length).map((t) => `(?<![\\w.])${escape(t)}(?![\\w]|\\.\\d)`);
  const pattern = new RegExp([...tokens, ID.source].join("|"), "gi");
  const parts: ReactNode[] = [];
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    parts.push(text.slice(last, match.index));
    const found = match[0];
    parts.push(
      marked.has(found) ? (
        <span key={match.index} className="au-unv" title="Not in any look-up: check it before you rely on it.">
          <Icon name="alert" />
          {found} · unverified
        </span>
      ) : (
        <IdLink key={match.index} id={found} />
      ),
    );
    last = match.index + found.length;
  }
  parts.push(text.slice(last));
  return <>{parts}</>;
}

function argumentsOf(tool: LookUp): string {
  return Object.entries(tool.arguments)
    .filter(([, value]) => value !== null && value !== "")
    .map(([name, value]) => `${name} ${typeof value === "string" ? `"${value}"` : JSON.stringify(value)}`)
    .join(", ");
}

/** "2 rows", or why there are none: "not looked up · 2 candidates". */
function outcome(tool: LookUp): string {
  if (tool.note?.startsWith("Not looked up")) return `not looked up · ${String(tool.found)} ${tool.found === 1 ? "candidate" : "candidates"}`;
  return `${String(tool.found)} ${tool.found === 1 ? "row" : "rows"}`;
}

function Cell({ value, row }: { value: unknown; row: Record<string, unknown> }) {
  if (value === null || value === undefined || value === "") return <td className="muted">–</td>;
  if (typeof value === "number") return <td className="r">{value.toLocaleString("en-US", { maximumFractionDigits: 6 })}</td>;
  if (typeof value === "object") {
    const text = Array.isArray(value)
      ? value.map(String).join(", ")
      : Object.entries(value).map(([k, v]) => `${k} ${typeof v === "string" ? v : JSON.stringify(v)}`).join(", ");
    return <td className="wrap">{text}</td>;
  }
  const text = typeof value === "string" ? value : JSON.stringify(value);
  if (text.match(ID)?.[0] === text) {
    return (
      <td className="id">
        <IdLink id={text} row={row} />
      </td>
    );
  }
  return <td>{text}</td>;
}

function LookUpRow({ tool }: { tool: LookUp }) {
  const [open, setOpen] = useState(false);
  const body = useId();
  const columns = (tool.columns ?? [...new Set(tool.rows.flatMap((r) => Object.keys(r)))]).filter((c) => !LINK_ONLY.has(c));
  const numeric = new Set(columns.filter((c) => tool.rows.some((r) => typeof r[c] === "number")));
  return (
    <div className="au-tool">
      <button
        type="button"
        className="h"
        aria-label={[tool.name, argumentsOf(tool), outcome(tool)].filter(Boolean).join(", ")}
        aria-expanded={open} aria-controls={body} onClick={() => { setOpen((o) => !o); }}>
        <Icon name={open ? "down" : "chevron"} />
        <b>{tool.name}</b>
        <span className="args">{argumentsOf(tool)}</span>
        <span className="rows">{outcome(tool)}</span>
      </button>
      {open ? (
        <div id={body}>
          {tool.note ? <p className="sub">{tool.note}</p> : null}
          {tool.rows.length ? (
            <div className="table-wrap">
              <table className="t dense" aria-label={`${tool.name}, ${outcome(tool)}`}>
                <thead>
                  <tr>
                    {columns.map((c) => (
                      <th key={c} className={numeric.has(c) ? "r" : undefined}>{c.replace(/_/g, " ")}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {tool.rows.map((row, i) => (
                    <tr key={i}>
                      {columns.map((c) => (
                        <Cell key={c} value={row[c]} row={row} />
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
          {tool.rows.length < tool.found ? <p className="sub">The first {tool.rows.length} of {tool.found} are shown.</p> : null}
        </div>
      ) : null}
    </div>
  );
}

/** What the assistant looked up, each folded, in the order it asked. */
export function LookUps({ tools }: { tools: LookUp[] }) {
  return (
    <section className="au-tools" aria-label="Looked up">
      <h3>Looked up</h3>
      {tools.map((tool, i) => (
        <LookUpRow key={i} tool={tool} />
      ))}
    </section>
  );
}
