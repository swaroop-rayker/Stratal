// Selecting and deleting permanently (DATA-3.6, RUN-1.11, REG-3.1, REG-1.5, LLM-1.2;
// approved sheet docs/design/screens/M12c-controls_v1.html, G2 2026-11-29): the row
// checkbox, a selection, the bulk bar, the group header row, and the deletion warning,
// the approved ConfirmDeletion generalised to any purge plan (ADR-0024).
import { useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router";

import type { Job } from "../api/client";
import { changedPlan, type PurgePlan, type PurgeRequest, usePurgePlan, usePurgeRun } from "../api/purge";
import { useLineages } from "../api/registry";
import { useFeedMessage } from "../api/stream";
import { bytes, stamp } from "../lib/format";
import { Modal } from "./Modal";
import { ErrorState } from "./states";
import { Button, Icon, Kbd, Skeleton } from "./ui";

// ---------------------------------------------------------------------------- checkbox

/** The row checkbox: native, in the accent colour; ``mixed`` is the indeterminate state; a
 * disabled one says why, as its tooltip and its accessible name. */
export function Check({ checked, mixed = false, disabled = false, label, reason, onChange }: {
  checked: boolean;
  mixed?: boolean;
  disabled?: boolean;
  label: string;
  reason?: string;
  onChange?: (checked: boolean) => void;
}) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (ref.current) ref.current.indeterminate = mixed && !checked;
  }, [mixed, checked]);
  return (
    <input
      ref={ref}
      type="checkbox"
      className="cb"
      checked={checked}
      disabled={disabled}
      aria-label={disabled && reason ? reason : label}
      title={disabled ? reason : undefined}
      onClick={(event) => { event.stopPropagation(); }}
      onKeyDown={(event) => { event.stopPropagation(); }}
      onChange={(event) => onChange?.(event.target.checked)}
    />
  );
}

// ---------------------------------------------------------------------------- selection

export interface Selection {
  ids: ReadonlySet<string>;
  has: (id: string) => boolean;
  toggle: (id: string, on: boolean) => void;
  setMany: (ids: readonly string[], on: boolean) => void;
  clear: () => void;
  size: number;
}

/** A set of selected IDs; ``Esc`` clears it while it is not empty. */
export function useSelection(): Selection {
  const [ids, setIds] = useState<ReadonlySet<string>>(new Set());
  const toggle = useCallback((id: string, on: boolean) => {
    setIds((current) => {
      const next = new Set(current);
      if (on) next.add(id);
      else next.delete(id);
      return next;
    });
  }, []);
  const setMany = useCallback((list: readonly string[], on: boolean) => {
    setIds((current) => {
      const next = new Set(current);
      for (const id of list) {
        if (on) next.add(id);
        else next.delete(id);
      }
      return next;
    });
  }, []);
  const clear = useCallback(() => { setIds(new Set()); }, []);
  useEffect(() => {
    if (ids.size === 0) return;
    function onKey(event: KeyboardEvent) {
      // An Esc a dialog took to close itself is prevented by then: it must not also clear.
      if (event.key !== "Escape" || event.defaultPrevented) return;
      if (!document.querySelector("[role=dialog], [role=alertdialog]")) clear();
    }
    window.addEventListener("keydown", onKey);
    return () => { window.removeEventListener("keydown", onKey); };
  }, [ids, clear]);
  return useMemo(
    () => ({ ids, has: (id: string) => ids.has(id), toggle, setMany, clear, size: ids.size }),
    [ids, toggle, setMany, clear],
  );
}

/** A group's checkbox state from its selectable members. */
export function groupState(members: readonly string[], selection: Selection): { checked: boolean; mixed: boolean } {
  const chosen = members.filter((id) => selection.has(id)).length;
  return { checked: members.length > 0 && chosen === members.length, mixed: chosen > 0 && chosen < members.length };
}

// ---------------------------------------------------------------------------- the purge job

/** The purge this screen queued, until its job ends: one deletion at a time. */
export function usePurgeJob(): { jobId: string | null; start: (job: Job) => void } {
  const [jobId, setJobId] = useState<string | null>(null);
  const onJob = useCallback(
    (job: Job) => {
      if (job.id === jobId && ["completed", "failed", "cancelled", "stalled"].includes(job.state)) setJobId(null);
    },
    [jobId],
  );
  useFeedMessage("job", onJob);
  return { jobId, start: (job: Job) => { setJobId(job.id); } };
}

// ---------------------------------------------------------------------------- bulk bar

/** Replaces the toolbar's right side while anything is selected (a polite live region). */
export function BulkBar({ count, noun, size, busyJob, onClear, onDelete }: {
  count: number;
  noun: [string, string];
  size?: number | null;
  busyJob: string | null;
  onClear: () => void;
  onDelete: () => void;
}) {
  const navigate = useNavigate();
  if (busyJob !== null) {
    return (
      <span className="k-bulk busy" role="status">
        <span className="k-spin" aria-hidden="true" />
        Deleting…{" "}
        <button type="button" className="k-link" onClick={() => void navigate(`/jobs/${busyJob}`)}>{busyJob}</button>
        <Button size="sm" variant="danger" disabled>Delete…</Button>
      </span>
    );
  }
  if (count === 0) return <span className="sr-only" role="status" />;
  return (
    <span className="k-bulk" role="status">
      <b>{count} {count === 1 ? noun[0] : noun[1]} selected</b>
      {size ? <span className="num">· {bytes(size)}</span> : null}
      <Button size="sm" variant="ghost" onClick={onClear}>Clear <Kbd>Esc</Kbd></Button>
      <Button size="sm" variant="danger" onClick={onDelete}><Icon name="ban" />Delete…</Button>
    </span>
  );
}

// ---------------------------------------------------------------------------- group header

/** A section row with a checkbox for the whole group and *Delete all…* (SCR-07's ``sec`` row). */
export function GroupRow({ colSpan, label, members, selection, disabledReason, comesWith = false, children, onDeleteAll }: {
  colSpan: number;
  label: string;
  members: readonly string[];
  selection: Selection;
  disabledReason?: string;
  /** Every row goes with a selection elsewhere: shown checked and disabled. */
  comesWith?: boolean;
  children: ReactNode;
  onDeleteAll?: () => void;
}) {
  const state = groupState(members, selection);
  const checked = comesWith || state.checked;
  const mixed = !comesWith && state.mixed;
  const none = members.length === 0;
  return (
    <tr className="k-grp">
      <td className="k-c">
        <Check
          checked={checked}
          mixed={mixed}
          disabled={none}
          label={`Select every one of ${label}`}
          reason={comesWith ? `Every one of ${label} goes with a selected version` : (disabledReason ?? `Nothing in ${label} can be deleted now`)}
          onChange={(on) => { selection.setMany(members, on); }}
        />
      </td>
      <td colSpan={colSpan - 1}>
        <div className="k-gh">
          {children}
          <span className="spacer" />
          {onDeleteAll ? (
            <Button size="sm" className="k-dangerghost" disabled={none} onClick={onDeleteAll}>Delete all…</Button>
          ) : null}
        </div>
      </td>
    </tr>
  );
}

// ---------------------------------------------------------------------------- the warning

const ROUTES: [string, string][] = [["job_", "/jobs/"], ["ml_", "/models/"], ["ds_", "/versions/"], ["st_", "/studies/"]];

function IdLink({ id, names }: { id: string; names: Map<string, string> }) {
  const navigate = useNavigate();
  const route = ROUTES.find(([prefix]) => id.startsWith(prefix));
  const text = names.get(id) ?? id;
  if (!route) return <span className="mono">{text}</span>;
  return <button type="button" className="k-link" onClick={() => void navigate(`${route[1]}${id}`)}>{text}</button>;
}

function plural(n: number, one: string, many: string): string {
  return `${String(n)} ${n === 1 ? one : many}`;
}

/** The typed phrase, for whole datasets and whole models only (open point 9d). */
export function phraseFor(plan: PurgePlan): string | null {
  if (plan.counts.datasets > 0) return `delete ${plural(plan.counts.datasets, "dataset", "datasets")}`;
  if (plan.counts.lineages > 0) return `delete ${plural(plan.counts.model_versions, "version", "versions")}`;
  return null;
}

function idsOf(plan: PurgePlan): Set<string> {
  return new Set([
    ...plan.datasets.map((d) => d.slug),
    ...plan.versions.map((v) => v.version_id),
    ...plan.jobs.map((j) => j.id),
    ...plan.lineages.map((l) => l.id),
    ...plan.model_versions.map((m) => m.id),
    ...plan.pretrained.map((p) => p.name),
  ]);
}

function Goes({ plan, fresh }: { plan: PurgePlan; fresh: Set<string> | null }) {
  const isNew = (id: string) => (fresh !== null && fresh.has(id) ? " · new" : "");
  const row = (id: string) => (fresh !== null && fresh.has(id) ? "is-checked" : undefined);
  const inDataset = new Set(plan.datasets.map((d) => `in ${d.slug}`));
  const versions = plan.versions.filter((v) => !inDataset.has(v.why));
  return (
    <div className="k-sec">
      <h4>What goes</h4>
      {plan.datasets.length > 0 ? (
        <div className="table-wrap"><table className="t">
          <thead><tr><th>Dataset</th><th className="r">Versions</th><th className="r">Manifests</th></tr></thead>
          <tbody>{plan.datasets.map((d) => (
            <tr key={d.slug} className={row(d.slug)}><td className="id">{d.slug}{isNew(d.slug)}</td><td className="r">{d.versions}</td><td className="r">{bytes(d.bytes)}</td></tr>
          ))}</tbody>
        </table></div>
      ) : null}
      {versions.length > 0 ? (
        <div className="table-wrap"><table className="t">
          <thead><tr><th>Version</th><th>Stage</th><th>Why</th><th className="r">Manifest</th></tr></thead>
          <tbody>{versions.map((v) => (
            <tr key={v.version_id} className={row(v.version_id)}>
              <td className="id">{v.version_id}</td><td><span className="stage-tag">{v.stage}</span></td>
              <td className="k-why">{v.why}{isNew(v.version_id)}</td><td className="r">{bytes(v.bytes)}</td>
            </tr>
          ))}</tbody>
        </table></div>
      ) : null}
      {plan.jobs.length > 0 ? (
        <div className="table-wrap"><table className="t">
          <thead><tr><th>Job</th><th>Kind</th><th>State</th><th>Created</th><th className="r">Folder</th></tr></thead>
          <tbody>{plan.jobs.map((j) => (
            <tr key={j.id} className={row(j.id)}>
              <td className="id">{j.id}</td><td>{j.kind}</td><td>{j.state}{isNew(j.id)}</td>
              <td>{stamp(j.created_at)}</td><td className="r">{bytes(j.bytes)}</td>
            </tr>
          ))}</tbody>
        </table></div>
      ) : null}
      {plan.lineages.length > 0 ? (
        <div className="table-wrap"><table className="t">
          <thead><tr><th>Model</th><th className="r">Versions</th><th className="r">Folder</th></tr></thead>
          <tbody>{plan.lineages.map((l) => (
            <tr key={l.id} className={row(l.id)}><td className="id">{l.name}{isNew(l.id)}</td><td className="r">{l.versions}</td><td className="r">{bytes(l.bytes)}</td></tr>
          ))}</tbody>
        </table></div>
      ) : null}
      {plan.model_versions.length > 0 ? (
        <div className="table-wrap"><table className="t">
          <thead><tr><th>Version</th><th>Model</th><th>Weights</th><th className="r">Size</th></tr></thead>
          <tbody>{plan.model_versions.map((m) => (
            <tr key={m.id} className={row(m.id)}>
              <td className="id">{m.id}</td><td className="id">{m.lineage}{isNew(m.id)}</td>
              <td>{m.weights_status === "present" ? "present" : "deleted by retention"}</td><td className="r">{bytes(m.bytes)}</td>
            </tr>
          ))}</tbody>
        </table></div>
      ) : null}
      {/* M14 (SCREENS v8): generated images, encode caches and bundles as lines with their bytes. */}
      {plan.generations.map((g) => (
        <div key="generations" className="table-wrap"><table className="t">
          <thead><tr><th>Generated images</th><th>Made</th><th className="r">Folders</th></tr></thead>
          <tbody><tr><td>{plural(g.count, "request", "requests")}</td><td>{stamp(g.first)} to {stamp(g.last)}</td><td className="r">{bytes(g.bytes)}</td></tr></tbody>
        </table></div>
      ))}
      {plan.encode_caches.length > 0 ? (
        <div className="table-wrap"><table className="t">
          <thead><tr><th>Encode cache</th><th>Why</th><th className="r">Size</th></tr></thead>
          <tbody>{plan.encode_caches.map((c) => (
            <tr key={c.path}><td className="id">{c.split_version_id ?? c.path.split("/").pop()}</td><td className="k-why">{c.why}</td><td className="r">{bytes(c.bytes)}</td></tr>
          ))}</tbody>
        </table></div>
      ) : null}
      {plan.bundles.length > 0 ? (
        <div className="table-wrap"><table className="t">
          <thead><tr><th>Bundle</th><th>State</th><th>Why</th><th className="r">Zip</th></tr></thead>
          <tbody>{plan.bundles.map((b) => (
            <tr key={b.id}><td className="id">{b.id}.zip</td><td>{b.state}</td><td className="k-why">{b.why} · the remote run stays</td><td className="r">{bytes(b.bytes)}</td></tr>
          ))}</tbody>
        </table></div>
      ) : null}
      {plan.pretrained.length > 0 ? (
        <div className="table-wrap"><table className="t">
          <thead><tr><th>Model</th><th>Role</th><th className="r">On disk</th></tr></thead>
          <tbody>{plan.pretrained.map((p) => (
            <tr key={p.name}><td>{p.display} <span className="k-why mono">{p.name}</span></td><td className="mono">{p.role}</td><td className="r">{bytes(p.bytes)}</td></tr>
          ))}</tbody>
        </table></div>
      ) : null}
    </div>
  );
}

/** The deletion warning (approved sheet §1): what goes and why, what is kept and why,
 * the space; a typed phrase for whole datasets and models; focus starts on *Keep them*. */
export function PurgeDialog({ open, onOpenChange, request, title, intro, confirmLabel, keepLabel = "Keep them", extra, onQueued }: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  request: PurgeRequest | null;
  title: string;
  intro?: (plan: PurgePlan) => ReactNode;
  confirmLabel: (plan: PurgePlan) => string;
  keepLabel?: string;
  extra?: (plan: PurgePlan) => ReactNode;
  onQueued: (job: Job) => void;
}) {
  const query = usePurgePlan(open ? request : null);
  const run = usePurgeRun();
  const client = useQueryClient();
  const keep = useRef<HTMLButtonElement>(null);
  const [override, setOverride] = useState<PurgePlan | null>(null);
  const [fresh, setFresh] = useState<Set<string> | null>(null);
  const [typed, setTyped] = useState("");
  const lineages = useLineages(null, "");
  const names = useMemo(
    () => new Map((lineages.data?.items ?? []).map((l) => [l.id, l.name])),
    [lineages.data],
  );
  const plan = override ?? query.data ?? null;

  function close(next: boolean) {
    if (!next) {
      setOverride(null);
      setFresh(null);
      setTyped("");
      run.reset();
    }
    onOpenChange(next);
  }

  function confirm() {
    if (plan === null || request === null) return;
    run.mutate(
      { request, token: plan.token },
      {
        onSuccess: (job) => {
          void client.invalidateQueries({ queryKey: ["jobs"] });
          onQueued(job);
          close(false);
        },
        onError: (error) => {
          const next = changedPlan(error);
          if (next !== null) {
            const before = idsOf(plan);
            setFresh(new Set([...idsOf(next)].filter((id) => !before.has(id))));
            setOverride(next);
            setTyped("");
            run.reset();
          }
        },
      },
    );
  }

  const phrase = plan ? phraseFor(plan) : null;
  const nothing = plan !== null && Object.entries<number>(plan.counts).every(([k, v]) => k === "blocked" || v === 0);
  const ok = plan !== null && !nothing && (phrase === null || typed === phrase) && !run.isPending;
  const failed = run.error !== null && changedPlan(run.error) === null ? run.error : null;

  return (
    <Modal
      open={open}
      onOpenChange={close}
      title={title}
      width={620}
      alert
      initialFocus={keep}
      icon={<Icon name="alert" />}
      footer={
        <>
          <Button ref={keep} onClick={() => { close(false); }}>{keepLabel}</Button>
          <Button variant="danger" disabled={!ok} onClick={confirm}>
            {nothing ? "Nothing to delete" : <><Icon name="ban" />{plan ? confirmLabel(plan) : "Delete…"}</>}
          </Button>
        </>
      }
    >
      <div className="k-body" aria-busy={query.isPending}>
        {query.isError && override === null ? (
          <ErrorState error={query.error} title="The plan could not be made" onRetry={() => void query.refetch()} />
        ) : plan === null ? (
          <>
            <Skeleton width={420} />
            <Skeleton width={560} height={72} />
            <Skeleton width={300} />
          </>
        ) : (
          <>
            {override !== null ? (
              <div className="k-banner warn" role="alert">
                <Icon name="alert" />
                <span><b>What this deletes changed since it was shown.</b> Read the list again, then confirm.{fresh && fresh.size > 0 ? ` New: ${[...fresh].join(", ")}.` : ""}</span>
              </div>
            ) : null}
            {nothing ? (
              <div className="k-banner info"><Icon name="info" /><span><b>Nothing to delete.</b> Everything selected is kept, for the reasons below.</span></div>
            ) : intro ? <div>{intro(plan)}</div> : null}
            {!nothing ? <Goes plan={plan} fresh={override !== null ? fresh : null} /> : null}
            {extra ? extra(plan) : null}
            <div className="k-sec">
              <h4>Kept</h4>
              {plan.blocked.length === 0 ? (
                <p className="note2">Nothing.</p>
              ) : (
                <div className="k-kept">
                  {plan.blocked.map((b) => (
                    <div key={`${b.kind}:${b.id}`}>
                      <Icon name="alert" />
                      <span>
                        <b>{b.label}</b>: {b.reason}.
                        {b.by.length > 0 ? (
                          <span className="ids">{b.by.slice(0, 8).map((id) => <IdLink key={id} id={id} names={names} />)}{b.by.length > 8 ? <span className="k-why">and {b.by.length - 8} more</span> : null}</span>
                        ) : null}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
            {!nothing ? (
              <div className="k-sec">
                <h4>Space</h4>
                <div className="k-space">
                  <span>Freed now</span><span>{bytes(plan.bytes_to_free)}</span>
                  {plan.sweep ? (
                    <>
                      <span>Files no remaining version uses, counted by the sweep</span>
                      <span>{plan.blob_bytes_estimate > 0 ? `up to ${bytes(plan.blob_bytes_estimate)}` : "none expected"}</span>
                    </>
                  ) : null}
                </div>
              </div>
            ) : null}
            {phrase !== null && !nothing ? (
              <div className="typeconfirm">
                <label htmlFor="purge-phrase">Type <b className="mono em">{phrase}</b> to confirm</label>
                <input
                  id="purge-phrase"
                  className="input mono"
                  value={typed}
                  autoComplete="off"
                  spellCheck={false}
                  onChange={(event) => { setTyped(event.target.value); }}
                />
                <small className="note2">{typed === phrase ? " " : `The delete button stays disabled until “${phrase}” is typed exactly.`}</small>
              </div>
            ) : null}
            {failed ? (
              <div className="k-banner err" role="alert">
                <Icon name="x" />
                <span><b className="mono">{(failed as { problem?: { code?: string } }).problem?.code ?? "error"}</b> · {failed.message}</span>
              </div>
            ) : null}
          </>
        )}
      </div>
    </Modal>
  );
}
