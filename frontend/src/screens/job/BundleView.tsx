// SCR-04 for the bundle jobs (M14; mockup SCR-04finetune_v1 frames E–G, G2 2026-12-04;
// IMG-1.4, ADR-0027; M14b: mockup M14b-sheet_v1 frame A, G2 2026-12-09, the Colab notebook
// and the drop folder, IMG-1.4.AC2). An export job, when done, offers its bundle: the zip with its size and
// hash, the remote run's ID, Download bundle, the next step, the Kaggle and Colab steps, what it
// holds and that it passed its scan. An import job lists rule 12's checks in order (passed,
// checking, failed with its reason, not reached), then the smoke image and the registered
// version; a refusal names its check and offers another upload.
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";

import { colabUrl, downloadUrl, DROP_FOLDER_FALLBACK, useRemoteRun, useRemoteRuns } from "../../api/bundles";
import { api, call, type Job, type StreamEvent } from "../../api/client";
import { Badge, Button, Icon } from "../../components/ui";
import { bytes, count } from "../../lib/format";

export const CHECKS = [
  "unsafe_zip", "unexpected_file", "not_safetensors", "unknown_bundle",
  "config_mismatch", "shape_mismatch", "bad_values", "smoke_failed",
] as const;  // ADR-0027 rule 12's order
export type CheckState = "passed" | "checking" | "failed" | "not reached";

/** Each check's state and its line, from the import job's check events. */
export function checkStates(events: StreamEvent[], jobState: Job["state"]): { name: string; state: CheckState; detail: string }[] {
  const last = new Map<string, { result: string; detail: string }>();
  for (const e of events) {
    if (e.substage !== "check") continue;
    const m = e.metrics ?? {};
    if (typeof m.check !== "string" || typeof m.result !== "string") continue;
    const detail = e.message.includes(" · ") ? e.message.slice(e.message.indexOf(" · ") + 3) : "";
    last.set(m.check, { result: m.result, detail });
  }
  return CHECKS.map((name) => {
    const seen = last.get(name);
    if (!seen) return { name, state: "not reached" as const, detail: "" };
    if (seen.result === "checking" && jobState !== "running" && jobState !== "queued") return { name, state: "not reached" as const, detail: "" };
    return { name, state: seen.result as CheckState, detail: seen.detail };
  });
}

export function Copy({ text, label }: { text: string; label: string }) {
  const [done, setDone] = useState(false);
  return (
    <Button size="sm" variant="ghost" aria-label={done ? "Copied" : label} onClick={() => { void navigator.clipboard.writeText(text).then(() => { setDone(true); }); }}>
      <Icon name={done ? "check" : "copy"} />
    </Button>
  );
}

const stageOf = (job: Job, name: string) => job.stages.find((s) => s.name === name) ?? null;
function str(v: unknown): string | null {
  return typeof v === "string" ? v : null;
}
function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/** Frame E, done: the bundle and what to do with it. */
export function ExportResult({ job }: { job: Job }) {
  const stage = stageOf(job, "bundle");
  const id = str((stage?.config as { remote_run_id?: unknown } | undefined)?.remote_run_id);
  const run = useRemoteRun(id);
  const runs = useRemoteRuns(null, id !== null && job.state === "completed");
  const dropFolder = runs.data?.drop_folder ?? DROP_FOLDER_FALLBACK;
  if (!id || job.state !== "completed") return null;
  const m = stage?.metrics ?? {};
  const train = num(m.train_rows);
  const validation = num(m.validation_rows);
  const r = run.data;
  const minutes = train !== null ? Math.max(1, Math.round((train * ((r?.config as { epochs?: number } | undefined)?.epochs ?? 1) * 0.6) / 60)) : null;
  const folder = id.replace("_", "-");
  return (
    <>
      <div className="bd-bundle">
        <Icon name="package" />
        <div>
          <div className="name">{id}.zip</div>
          <div className="meta">
            <b>{r ? bytes(r.bundle_bytes) : "…"}</b> · {count(train)} train and {count(validation)} validation images
            {r ? <> · SHA-256 <b title={r.bundle_sha256}>{r.bundle_sha256.slice(0, 4)}…{r.bundle_sha256.slice(-4)}</b> <Copy text={r.bundle_sha256} label="Copy the SHA-256" /></> : null}
          </div>
        </div>
        <span className="acts">
          <span className="meta">remote run <b>{id}</b></span>
          <Copy text={id} label="Copy the remote run ID" />
          {r?.downloadable === false ? (
            <span className="note">The zip was deleted by the purge: export again.</span>
          ) : (
            <>
              <a className="btn" href={colabUrl(id)} download={`${id}-colab.ipynb`}>
                <Icon name="note" />Colab notebook
              </a>
              <a className="btn primary" href={downloadUrl(id)} download={`${id}.zip`} aria-label={`Download bundle, ${r ? bytes(r.bundle_bytes) : ""}`}>
                <Icon name="download" />Download bundle
              </a>
            </>
          )}
        </span>
      </div>
      <div className="bd-next" role="status">
        <Icon name="info" />
        <span>When it finishes, save <b className="mono">{id}-output.zip</b> into the drop folder <b className="mono">{dropFolder}</b> <Copy text={dropFolder} label="Copy the drop folder's path" /> and Stratal imports it within a minute; or upload it on <Link to={`/models?import=${id}`}><b>Models → Import LoRA…</b></Link> It waits there as “exported, waiting for its result”.</span>
      </div>
      <div className="bd-two">
        <section className="bd-card">
          {/* S-16: run.py took 531 s for 788 steps on a T4; the notebook adds the install and SD 1.5's download. */}
          <h2>On Colab, with the notebook<span className="spacer" /><Badge>T4{minutes ? ` · about ${String(minutes + 2)}–${String(minutes + 7)} min` : ""}</Badge></h2>
          <ol>
            <li><b>Download bundle</b> and <b>Colab notebook</b>; put the zip in Google Drive (any folder) or keep it on this laptop.</li>
            <li>In Colab, <b>File → Upload notebook</b>, then <b>Runtime → Run all</b>. It asks for a T4 itself.</li>
            <li>Allow Drive when Colab asks, or pick the zip when the notebook asks; it checks the zip is this bundle.</li>
            <li>Save the <b className="mono">{id}-output.zip</b> it downloads into <b className="mono">{dropFolder}</b>.</li>
          </ol>
        </section>
        <section className="bd-card">
          <h2>On Kaggle<span className="spacer" /><Badge>T4 or P100{minutes ? ` · about ${String(minutes)} min` : ""}</Badge></h2>
          <ol>
            <li>Datasets → <b>New dataset</b>, upload the zip.</li>
            <li>New notebook: add the dataset, <b>Accelerator: GPU T4</b>, <b>Internet on</b> (to fetch SD 1.5).</li>
            <li>Run <code>!cp -r /kaggle/input/{folder} /kaggle/working/bundle</code> then <code>!cd /kaggle/working/bundle &amp;&amp; pip install -q -r requirements.txt &amp;&amp; python run.py</code></li>
            <li>Download <b>output.zip</b> from the notebook’s Output.</li>
          </ol>
        </section>
      </div>
      <div className="bd-two">
        <section className="bd-card">
          <h2>What it holds</h2>
          <div className="bd-held">
            <span>images/ · {count(train)} · validation/ · {count(validation)}</span><span>512 px JPEG</span>
            <span>captions.jsonl</span><span>one per image</span>
            <span>run.py, stratal_lora/ (5 files), requirements.txt</span><span>the training code</span>
            <span>manifest.json, README.md, ATTRIBUTION.txt</span><span>{r ? `${bytes(r.bundle_bytes)} in all` : ""}</span>
          </div>
        </section>
        <section className="bd-card">
          <h2><Icon name="check" />Checked before it was offered</h2>
          <p>No weights, settings, certificates, database rows, original images or host paths in any file (ADR-0027 rule 7). SD 1.5 is downloaded by <code>run.py</code> at its pinned revision and checked against the manifest’s hashes. The notebook holds the bundle’s ID and hash only, and passes the same scan.</p>
        </section>
      </div>
    </>
  );
}

const ICON: Record<CheckState, "check" | "x" | "dash" | "refresh"> = { passed: "check", failed: "x", "not reached": "dash", checking: "refresh" };

/** Frames F and G: the checks, the smoke image, the registered version, or the refusal. */
export function ImportView({ job, events }: { job: Job; events: StreamEvent[] }) {
  const stage = stageOf(job, "lora_import");
  const id = str((stage?.config as { remote_run_id?: unknown } | undefined)?.remote_run_id);
  const states = checkStates(events, job.state);
  const m = stage?.metrics ?? {};
  const versionId = str(m.model_version_id);
  const version = useQuery({
    queryKey: ["model-versions", versionId],
    queryFn: () => call(() => api.GET("/api/v1/model-versions/{version_id}", { params: { path: { version_id: versionId ?? "" } } })),
    enabled: versionId !== null,
  });
  const reports = useQuery({
    queryKey: ["model-versions", versionId, "reports"],
    queryFn: () => call(() => api.GET("/api/v1/model-versions/{version_id}/reports", { params: { path: { version_id: versionId ?? "" } } })),
    enabled: versionId !== null,
  });
  const smokePassed = states.find((s) => s.name === "smoke_failed")?.state === "passed";
  const error = job.error ?? stage?.error ?? null;
  const refused = job.state === "failed" && error?.code === "bundle_invalid";
  const reason = refused ? (error.reason ?? "").split(":")[0] : null;
  const lineage = version.data ? `/models/${version.data.lineage_id}?version=${versionId ?? ""}` : "/models";
  const building = reports.data?.building ?? null;
  return (
    <>
      {refused ? (
        <div className="failure" role="alert">
          <Icon name="alert" />
          <div style={{ flex: 1 }}>
            <h2>The upload was refused: {reason} <Badge tone="err">bundle_invalid</Badge></h2>
            <p>{(error.reason ?? "").replace(/^[a-z_]+: /, "")} Nothing was registered and the remote run still waits for its result.</p>
            {error.suggested_action ? <p><b>Do</b> {error.suggested_action}</p> : null}
          </div>
          {id ? <Link className="btn primary" to={`/models?import=${id}`}><Icon name="upload" />Upload another output.zip</Link> : null}
        </div>
      ) : null}
      {job.state === "completed" && versionId ? (
        <div className="lora-result" role="status">
          <Icon name="check" />
          <div>
            <h2>Registered <Link className="mono" to={lineage}>{versionId}</Link>{version.data ? ` · ${version.data.lineage_name}` : ""} · trained remotely</h2>
            <p>Adapter <b>{version.data ? bytes(version.data.weights_bytes) : "…"}</b>{str(m.gpu) ? <>, trained on a <b>{str(m.gpu)}</b></> : null}. Validation loss <b>{num(m.remote_val_loss)?.toFixed(4) ?? "—"}</b> as reported, <b>{num(m.val_loss)?.toFixed(4) ?? "—"}</b> measured here; the base’s <b>{num(m.base_val_loss)?.toFixed(4) ?? "—"}</b>.</p>
          </div>
          <span className="acts">
            <Link className="btn" to={lineage}><Icon name="grid" />Open on Models</Link>
            <Link className="btn primary" to={`/chat?lora=${versionId}`}><Icon name="wand" />Generate with this LoRA</Link>
          </span>
        </div>
      ) : null}
      <div className="bd-two" style={{ gridTemplateColumns: smokePassed ? "minmax(0, 1fr) 420px" : "minmax(0, 1fr)" }}>
        <ol className="bd-checks" aria-label="Import checks, in order" aria-live="polite">
          {states.map((s) => (
            <li key={s.name} className={s.state === "not reached" ? "skip" : s.state === "failed" ? "fail" : s.state === "checking" ? "run" : "pass"}>
              {s.state === "checking" ? <span className="spinner" aria-hidden="true" /> : <Icon name={ICON[s.state]} />}
              <span className="code">{s.name}</span>
              <span className="rs">{s.state}</span>
              <span className="what">{s.detail || "—"}</span>
            </li>
          ))}
        </ol>
        {smokePassed ? (
          <section className="bd-card">
            <h2>Smoke image</h2>
            <div className="bd-smoke">
              <img src={`/api/v1/jobs/${job.id}/smoke.png`} alt="The smoke image: the bundle's first validation caption with the adapter, seed 0" />
              <p>Seed 0 · 25 steps · 512 px. The bundle’s first validation caption. It must finish and not be one flat colour; the loss is measured, not compared.</p>
            </div>
          </section>
        ) : null}
      </div>
      {job.state === "completed" && building ? (
        <div className="lora-next" role="status"><Icon name="clock" /><span>Before/after report: <Link className="mono" to={`/jobs/${building.id}`}>{building.id}</Link> {building.state === "running" ? "building" : "queued"}, about 20 min.</span></div>
      ) : null}
    </>
  );
}
