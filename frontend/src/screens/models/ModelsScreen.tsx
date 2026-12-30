// SCR-11 /models, redesigned in M12c (SCREENS.md v6 §3c; mockup SCR-11models_v1, G2
// approved 2026-11-29): a disk summary, *Trained here* (the lineage list of SCR-11 v1, with
// checkboxes and deleting, REG-3.1) and *Downloaded* (the allow-list's pretrained models,
// their files removable, REG-1.5). Filters by state (REG-1.2), task and name stay.
import { type CSSProperties, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";

import type { Job } from "../../api/client";
import { useInspectFiles } from "../../api/inspect";
import { type Pretrained, requestOf, type PurgeRequest, usePretrained } from "../../api/purge";
import { type Lineage, useLineages, useRegistryLive, type VersionState } from "../../api/registry";
import { BulkBar, Check, PurgeDialog, usePurgeJob, useSelection } from "../../components/purge";
import { copy, EmptyState, ErrorState } from "../../components/states";
import { Button, Icon, Kbd, Skeleton } from "../../components/ui";
import { bytes, clock, DASH } from "../../lib/format";
import { useActiveJobs } from "../../shell/JobIndicator";
import { useCrumbs, useShortcuts } from "../../shell/hooks";
import { useRemoteRuns } from "../../api/bundles";
import { TrainDrawer } from "../build/TrainDrawer";
import { AddExternalModelDrawer } from "./AddExternalModelDrawer";
import { ImportDialog } from "./ImportDialog";
import { mainMetric, VersionLabel } from "./parts";

const STATES: { value: VersionState | null; label: string }[] = [
  { value: null, label: "All" },
  { value: "trained", label: "Trained" },
  { value: "partial", label: "Partial" },
];

/** The stages that load a downloaded model, by its role (as the purge plan's refusals). */
const ROLE_STAGES: Record<string, string[]> = {
  captioner: ["label"],
  clip: ["label", "filter"],
  embedding: ["chunk", "index"],
  llm: [],
  llm_base: ["qlora"],
  image_gen: ["generate", "encode", "lora", "img_compare"],
  translator: ["seq2seq", "translate", "translate_compare"],
  encoder_base: ["adapter"],
  vision_base: ["adapter"],
  seq2seq_base: ["adapter", "seq2seq"],
};

/** Lineages with a version in ``state`` (the API's filter), counted from the full list. */
export function stateCounts(items: Lineage[]): Record<"all" | VersionState, number> {
  return {
    all: items.length,
    trained: items.filter((l) => l.counts.trained > 0).length,
    partial: items.filter((l) => l.counts.partial > 0).length,
    base: items.filter((l) => l.counts.base > 0).length,
  };
}

/** The unfinished job whose stage loads this model, if any: "job_0166 · label". */
export function usedBy(model: Pretrained, jobs: readonly Job[]): string | null {
  const stages = ROLE_STAGES[model.role] ?? [];
  for (const job of jobs) {
    const stage = job.stages.find((s) => stages.includes(s.name) && s.status !== "completed" && s.status !== "skipped");
    if (stage) return `${job.id} · ${stage.name}`;
  }
  return null;
}

function DiskSummary({ lineages, pretrained }: { lineages: Lineage[]; pretrained: Pretrained[] | undefined }) {
  const trained = lineages.reduce((sum, l) => sum + l.weights_bytes, 0);
  const checkpoints = lineages.reduce((sum, l) => sum + l.checkpoint_bytes, 0);
  const versions = lineages.reduce((sum, l) => sum + l.counts.base + l.counts.partial + l.counts.trained, 0);
  const downloaded = (pretrained ?? []).reduce((sum, p) => sum + p.disk_bytes, 0);
  const pulled = (pretrained ?? []).filter((p) => p.pulled).length;
  const total = trained + checkpoints + downloaded || 1;
  const share = (n: number) => `${String((n / total) * 100)}%`;
  return (
    <div className="mm-disk" aria-label="Disk use">
      <div className="mm-tile" style={{ "--c": "var(--cat-1)" } as CSSProperties}>
        <span className="k"><i />Trained here</span>
        <span className="v">{bytes(trained)}</span>
        <span className="s">{lineages.length} models · {versions} versions</span>
      </div>
      <div className="mm-tile" style={{ "--c": "var(--cat-3)" } as CSSProperties}>
        <span className="k"><i />Checkpoints</span>
        <span className="v">{bytes(checkpoints)}</span>
        <span className="s">{checkpoints > 0 ? "runs that can resume" : "no run is resumable now"}</span>
      </div>
      <div className="mm-tile" style={{ "--c": "var(--cat-2)" } as CSSProperties}>
        <span className="k"><i />Downloaded</span>
        <span className="v">{pretrained ? bytes(downloaded) : DASH}</span>
        <span className="s">{pretrained ? `${String(pulled)} of ${String(pretrained.length)} pulled · verified` : "loading…"}</span>
      </div>
      <div className="mm-bar">
        <div
          className="stackbar"
          role="img"
          aria-label={`Trained ${bytes(trained)}, checkpoints ${bytes(checkpoints)}, downloaded ${bytes(downloaded)}`}
        >
          <i style={{ "--c": "var(--cat-1)", width: share(trained) } as CSSProperties} />
          <i style={{ "--c": "var(--cat-3)", width: share(checkpoints) } as CSSProperties} />
          <i style={{ "--c": "var(--cat-2)", width: share(downloaded) } as CSSProperties} />
        </div>
        <p className="note2">
          {downloaded > trained ? `Downloaded models are ${String(Math.round((downloaded / total) * 100))} % of it. ` : ""}
          Dataset files are on Datasets.
        </p>
      </div>
    </div>
  );
}

function Downloaded({ removing, onRemove }: { removing: { name: string; job: string } | null; onRemove: (p: Pretrained) => void }) {
  const pretrained = usePretrained();
  const active = useActiveJobs();
  const jobs = active.data?.items ?? [];
  if (pretrained.isError) {
    return <ErrorState error={pretrained.error} title="Downloaded models could not be loaded" onRetry={() => void pretrained.refetch()} />;
  }
  if (pretrained.isPending) {
    return (
      <div aria-busy="true" style={{ display: "flex", flexDirection: "column", gap: "var(--sp-2)" }}>
        <Skeleton width={900} height={28} />
        <Skeleton width={900} height={28} />
      </div>
    );
  }
  const items = pretrained.data.items;
  if (!items.some((p) => p.pulled || p.disk_bytes > 0)) {
    const command = "docker compose run --rm dev python -m stratal.cli models pull --all";
    return (
      <EmptyState icon="down" title="No downloaded models">
        Captioning, chat and RAG need them. Pull every allowed model with the command below.
        <span className="k-cmd" style={{ marginTop: "var(--sp-2)" }}>
          <span>{command}</span>
          <Button size="sm" variant="ghost" aria-label="Copy the command" onClick={() => void copy(command)}><Icon name="copy" /></Button>
        </span>
      </EmptyState>
    );
  }
  return (
    <div className="table-wrap">
      <table className="t">
        <thead>
          <tr>
            <th>Model</th>
            <th>Role</th>
            <th>Used for</th>
            <th>Revision · licence</th>
            <th className="r">On disk</th>
            <th>Pulled</th>
            <th>State</th>
            <th className="r"><span className="sr-only">Actions</span></th>
          </tr>
        </thead>
        <tbody>
          {items.map((p) => {
            const busy = removing?.name === p.name ? removing.job : null;
            const user = usedBy(p, jobs);
            const present = p.pulled || p.disk_bytes > 0;
            return (
              <tr key={p.name} className={present ? undefined : "mm-gone"}>
                <td className="mm-name"><b>{p.display}</b><small>{p.name}</small></td>
                <td><span className="mm-role">{p.role}</span></td>
                <td className="mm-use">
                  {p.uses.replace(/\s*\([^)]*\)$/, "")}
                  {p.adapters.length ? <UsedBy adapters={p.adapters} /> : null}
                </td>
                <td className="id" title={p.revision}>{p.revision.slice(0, 7)} {p.licence.includes("-NC-") ? <span className="m15-lic" title="non-commercial use">{p.licence.replace(/^CC-BY-NC-/, "CC BY-NC ")} · non-commercial use</span> : <span className="k-why">· {p.licence}</span>}</td>
                <td className="r2">{present ? bytes(p.disk_bytes) : DASH}</td>
                <td>{p.pulled_at ? new Date(p.pulled_at).toLocaleDateString("en-GB", { day: "numeric", month: "short" }) : DASH}</td>
                <td>
                  {busy ? (
                    <span className="mm-state"><span className="k-spin" aria-hidden="true" />Removing… <span className="mono">{busy}</span></span>
                  ) : p.pulled ? (
                    <span className="mm-state ok"><Icon name="check" />Verified{user ? <span className="badge">in use by {user}</span> : null}</span>
                  ) : present ? (
                    <span className="mm-state warn"><Icon name="alert" />Files incomplete</span>
                  ) : (
                    <span className="mm-state off"><Icon name="down" />Not pulled · {bytes(p.catalog_bytes)} to download</span>
                  )}
                </td>
                <td className="mm-act">
                  {present ? (
                    <>
                      {p.pulled ? (
                        <Link
                          className="btn sm"
                          to={`/models/inspect/pretrained/${encodeURIComponent(p.name)}`}
                          aria-label={`Inspect ${p.display}`}
                        >
                          <Icon name="eye" />
                          Inspect
                        </Link>
                      ) : null}
                      <Button
                        size="sm"
                        className="k-dangerghost"
                        disabled={busy !== null || user !== null}
                        title={user ? `${user.split(" · ")[0] ?? ""} runs the ${user.split(" · ")[1] ?? ""} stage, which loads it: wait for it, or cancel it` : undefined}
                        aria-label={`Remove ${p.display}'s files`}
                        onClick={() => { onRemove(p); }}
                      >
                        <Icon name="ban" />
                        Remove files…
                      </Button>
                    </>
                  ) : (
                    <Button size="sm" onClick={() => void copy(p.pull_command)} aria-label={`Copy the command that pulls ${p.display}`}>
                      <Icon name="copy" />
                      Pull command
                    </Button>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function ModelsScreen() {
  useCrumbs([{ label: "Models" }]);
  useRegistryLive();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const state = (params.get("state") as VersionState | null) ?? null;
  const task = params.get("task") ?? "";
  const q = params.get("q") ?? "";
  const all = useLineages(null, "");
  const shown = useLineages(state, q);
  const pretrained = usePretrained();
  const search = useRef<HTMLInputElement>(null);
  const [training, setTraining] = useState(false);
  // IMG-1.4 (M14-sheets_v1 frame E): ?import opens Import LoRA…, ?import=rr_… with that run first.
  const importParam = params.get("import");
  const addModelOpen = params.get("add-model") !== null;
  const remote = useRemoteRuns("exported");
  const refusedRuns = useRemoteRuns("refused");
  const waitingCount = (remote.data?.items.length ?? 0) + (refusedRuns.data?.items.length ?? 0);
  const sel = useSelection();
  const purge = usePurgeJob();
  const [deletion, setDeletion] = useState<{ request: PurgeRequest; title: string; model: Pretrained | null } | null>(null);
  const [removing, setRemoving] = useState<{ name: string; job: string } | null>(null);
  useShortcuts(useMemo(() => ({ "/": () => search.current?.focus() }), []));

  const lineages = all.data?.items ?? [];
  const counts = stateCounts(lineages);
  const tasks = [...new Set(lineages.map((l) => l.task))].sort();
  const rows = (shown.data?.items ?? []).filter((l) => !task || l.task === task);
  const rowIds = rows.map((l) => l.id);
  const chosen = rowIds.filter((id) => sel.has(id)).length;
  const selectedBytes = lineages.filter((l) => sel.has(l.id)).reduce((sum, l) => sum + l.weights_bytes + l.checkpoint_bytes, 0);

  function set(name: string, value: string | null) {
    const next = new URLSearchParams(params);
    if (value) next.set(name, value);
    else next.delete(name);
    setParams(next, { replace: true });
  }

  if (all.isError) {
    return (
      <div className="scr11 page">
        <ErrorState error={all.error} title="Models could not be loaded" onRetry={() => void all.refetch()} />
      </div>
    );
  }
  return (
    <div className="scr11 page mm">
      <div className="phead">
        <h1>Models</h1>
        <span className="sub">Everything that holds model weights on this laptop</span>
        <span className="spacer" />
        {/* EVAL-1.3: versions side by side on one test split (SCR-11 v2). */}
        <button type="button" className="btn" onClick={() => { void navigate("/models/compare"); }}>
          <Icon name="grid" />
          Compare…
        </button>
        <button type="button" className="btn" onClick={() => { set("add-model", "1"); }}>
          <Icon name="down" />
          Add external model…
        </button>
        <button type="button" className="btn" onClick={() => { set("import", "1"); }}
          aria-label={waitingCount ? `Import LoRA, ${String(waitingCount)} waiting` : "Import LoRA"}>
          <Icon name="package" />
          Import LoRA…
          {waitingCount ? <span className="badge">{waitingCount}</span> : null}
        </button>
        <button type="button" className="btn" onClick={() => { setTraining(true); }}>
          <Icon name="plus" />
          Train a model…
        </button>
      </div>
      <AddExternalModelDrawer open={addModelOpen} onOpenChange={(o) => { if (!o) set("add-model", null); }} />
      <ImportDialog open={importParam !== null} onOpenChange={(o) => { if (!o) set("import", null); }} focusId={importParam?.startsWith("rr_") ? importParam : null} />
      {all.isPending ? (
        <div className="mm-disk" aria-busy="true">
          {[0, 1, 2].map((i) => <div key={i} className="mm-tile"><Skeleton width={80} /><Skeleton width={110} height={22} /></div>)}
        </div>
      ) : (
        <DiskSummary lineages={lineages} pretrained={pretrained.data?.items} />
      )}

      <section className="mm-sec" aria-labelledby="h-trained">
        <div className="h"><h2 id="h-trained">Trained here</h2><span className="count">{all.isSuccess ? lineages.length : "…"}</span></div>
        {all.isPending ? (
          <div aria-busy="true" style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
            <Skeleton width={900} height={28} />
            <Skeleton width={900} height={28} />
          </div>
        ) : counts.all === 0 ? (
          <EmptyState
            icon="grid"
            title="No models trained yet"
            action={
              <button type="button" className="btn sm primary" onClick={() => { setTraining(true); }}>
                <Icon name="plus" />
                Train a model…
              </button>
            }
          >
            A model appears here after its first training run.
          </EmptyState>
        ) : (
          <>
            <div className="toolbar">
              <span className="group-btns" role="group" aria-label="State">
                {STATES.map((s) => (
                  <button
                    key={s.label}
                    type="button"
                    className="btn sm"
                    aria-pressed={state === s.value}
                    onClick={() => { set("state", s.value); }}
                  >
                    {s.label}
                    <span className="count">{counts[s.value ?? "all"]}</span>
                  </button>
                ))}
              </span>
              <label className="sr-only" htmlFor="models-task">Task</label>
              <select
                id="models-task"
                className="select"
                value={task}
                onChange={(event) => { set("task", event.target.value || null); }}
              >
                <option value="">Task: any</option>
                {tasks.map((t) => (
                  <option key={t} value={t}>{`Task: ${t}`}</option>
                ))}
              </select>
              <span className="search">
                <Icon name="search" />
                <input
                  ref={search}
                  className="input"
                  placeholder="Lineage"
                  aria-label="Filter lineages by name"
                  defaultValue={q}
                  onChange={(event) => { set("q", event.target.value.trim() || null); }}
                />
                <Kbd>/</Kbd>
              </span>
              <span className="spacer" />
              <BulkBar
                count={sel.size}
                noun={["model", "models"]}
                size={selectedBytes}
                busyJob={removing ? null : purge.jobId}
                onClear={sel.clear}
                onDelete={() => {
                  setDeletion({
                    request: requestOf({ lineages: [...sel.ids] }),
                    title: sel.size === 1 ? "Delete 1 model permanently?" : `Delete ${String(sel.size)} models permanently?`,
                    model: null,
                  });
                }}
              />
            </div>
            <div className="table-wrap">
              <table className="t">
                <thead>
                  <tr>
                    <th className="k-c">
                      <Check
                        checked={rows.length > 0 && chosen === rows.length}
                        mixed={chosen > 0 && chosen < rows.length}
                        disabled={rows.length === 0}
                        label="Select every model shown"
                        onChange={(on) => { sel.setMany(rowIds, on); }}
                      />
                    </th>
                    <th>Lineage</th>
                    <th>Task</th>
                    <th className="r">Versions</th>
                    <th>Latest</th>
                    <th className="r">Main metric</th>
                    <th className="r">Disk</th>
                    <th aria-sort="descending">Updated</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.length === 0 ? (
                    <tr>
                      <td colSpan={8} style={{ color: "var(--text-secondary)" }}>
                        No lineage matches these filters.
                      </td>
                    </tr>
                  ) : (
                    rows.map((lineage) => (
                      <tr
                        key={lineage.id}
                        className={sel.has(lineage.id) ? "is-checked" : undefined}
                        tabIndex={0}
                        style={{ cursor: "pointer" }}
                        aria-label={`Open ${lineage.name}`}
                        onClick={() => void navigate(`/models/${lineage.id}`)}
                        onKeyDown={(event) => {
                          if (event.key === "Enter") void navigate(`/models/${lineage.id}`);
                        }}
                      >
                        <td className="k-c">
                          <Check checked={sel.has(lineage.id)} label={`Select ${lineage.name}`} onChange={(on) => { sel.toggle(lineage.id, on); }} />
                        </td>
                        <td className="id mm-lin"><span title={lineage.name}>{lineage.name}</span></td>
                        <td>{lineage.task}</td>
                        <td className="r">
                          {lineage.counts.base + lineage.counts.partial + lineage.counts.trained}
                        </td>
                        <td className="m2">
                          {lineage.latest_version_id ?? DASH}{" "}
                          {lineage.latest_state ? <VersionLabel state={lineage.latest_state} /> : null}
                          {lineage.counts.partial > 0 ? (
                            <span className="latest">· {lineage.counts.partial} partial</span>
                          ) : null}
                        </td>
                        <td className="r">
                          {mainMetric(lineage.main_metric, lineage.main_metric_name)}
                        </td>
                        <td className="r">{bytes(lineage.weights_bytes + lineage.checkpoint_bytes)}</td>
                        <td>{clock(lineage.updated_at).slice(0, 5)}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      <section className="mm-sec" aria-labelledby="h-down">
        <div className="h">
          <h2 id="h-down">Downloaded</h2>
          <span className="count">{pretrained.data?.items.length ?? "…"}</span>
          <span className="note2">The allow-list&apos;s pretrained models (NFR-8). The app never downloads: pulling is a command you run.</span>
        </div>
        <Downloaded
          removing={removing}
          onRemove={(p) => {
            setDeletion({ request: requestOf({ pretrained: [p.name] }), title: `Remove ${p.display}'s files?`, model: p });
          }}
        />
      </section>

      <InspectFolderSection />

      {training ? <TrainDrawer open onOpenChange={setTraining} /> : null}
      <PurgeDialog
        open={deletion !== null}
        onOpenChange={(open) => { if (!open) setDeletion(null); }}
        request={deletion?.request ?? null}
        title={deletion?.title ?? ""}
        keepLabel={deletion?.model ? "Keep it" : "Keep them"}
        intro={(plan) => {
          const model = deletion?.model;
          if (model) {
            return (
              <>
                This deletes <b className="em">{model.name}&apos;s downloaded files, {bytes(plan.bytes_to_free)}</b>, from the data
                folder. Its allow-list entry stays, so it can be pulled again.
                {model.role === "llm"
                  ? " First the LLM is unloaded from the GPU and its copy inside Ollama is deleted; if it is answering at that moment, nothing is removed and you are told."
                  : ""}
              </>
            );
          }
          return (
            <>
              This deletes <b className="em">{plan.counts.lineages} {plan.counts.lineages === 1 ? "model" : "models"} with all {plan.counts.model_versions} versions</b>:
              their weights, metrics, pins, retention settings and checkpoints. The datasets they were trained on stay.
            </>
          );
        }}
        extra={(plan) => {
          const model = deletion?.model;
          const item = plan.pretrained[0];
          if (!model || !item) return null;
          return (
            <>
              <div className="k-sec">
                <h4>Stops working until it is pulled again</h4>
                <p className="note2" style={{ color: "var(--text-primary)" }}>{item.stops.charAt(0).toUpperCase() + item.stops.slice(1)}.</p>
              </div>
              <div className="k-sec">
                <h4>Pull it again</h4>
                <span className="k-cmd">
                  <span>{model.pull_command}</span>
                  <Button size="sm" variant="ghost" aria-label="Copy the command" onClick={() => void copy(model.pull_command)}><Icon name="copy" /></Button>
                </span>
              </div>
            </>
          );
        }}
        confirmLabel={(plan) =>
          deletion?.model
            ? `Remove ${bytes(plan.bytes_to_free)}`
            : plan.counts.lineages === 1
              ? "Delete the model"
              : `Delete ${String(plan.counts.lineages)} models`
        }
        onQueued={(job) => {
          if (deletion?.model) setRemoving({ name: deletion.model.name, job: job.id });
          else setRemoving(null);
          sel.clear();
          purge.start(job);
        }}
      />
    </div>
  );
}

function InspectFolderSection() {
  const files = useInspectFiles();
  const folder = files.data?.folder_shown ?? ".\\inspect";
  const items = files.data?.items ?? [];
  if (!files.isError && items.length === 0) return null;
  return (
    <section className="mm-sec" aria-labelledby="h-inspect">
      <div className="h">
        <h2 id="h-inspect">
          <span className="mono">{folder}</span>
        </h2>
        <span className="count">{items.length}</span>
      </div>
      {files.isError ? (
        <ErrorState error={files.error} title="Inspect folder could not be listed" onRetry={() => void files.refetch()} />
      ) : (
        <div className="table-wrap">
          <table className="t">
            <thead>
              <tr>
                <th>File</th>
                <th>Format</th>
                <th>What was read</th>
                <th>Result</th>
                <th className="r"><span className="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <tr key={item.rel_path}>
                  <td className="mono">{item.name}</td>
                  <td>{item.format}</td>
                  <td>{item.summary}</td>
                  <td>
                    {item.status === "ready" ? (
                      <span className="pill completed">
                        <Icon name="check" />
                        ready
                      </span>
                    ) : (
                      <span className="pill failed" title={item.refusal_reason ?? undefined}>
                        <Icon name="ban" />
                        refused
                      </span>
                    )}
                  </td>
                  <td className="mm-act">
                    {item.status === "ready" ? (
                      <Link
                        className="btn sm"
                        to={`/models/inspect/file/${encodeURI(item.rel_path)}`}
                      >
                        <Icon name="eye" />
                        Inspect
                      </Link>
                    ) : (
                      <span className="note2">{item.refusal_reason}</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

/** SD 1.5's dependants (REG-1.3, M14-sheets_v1 frame E): its adapters, linked; its files
 * cannot be removed while they hold weights (the purge dialog names them). */
function UsedBy({ adapters }: { adapters: Pretrained["adapters"] }) {
  const lineages = [...new Map(adapters.map((a) => [a.lineage_id, a.lineage_name])).entries()];
  const first = lineages[0];
  const to = lineages.length === 1 && first ? `/models/${first[0]}` : "/models?q=LoRA";
  return (
    <span className="mm-usedby">
      used by <Link to={to}>{adapters.length} {adapters.length === 1 ? "adapter" : "adapters"}</Link>
      {lineages.length > 1 ? ` in ${String(lineages.length)} lineages` : ""}
    </span>
  );
}
