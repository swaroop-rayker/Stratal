// SCR-11's Import remote result… dialog (IMG-1.4, REG-1.8; G2 mockups M14-sheets_v1,
// M14b-sheet_v1, and M21-remote-compute_v2 Frame D & Frame E).
// Supports all three ingress paths:
//   1. Upload zip (<= 200 MB default, streamed via XHR with progress)
//   2. Drop folder (.\imports\, cap-free automatic beat pickup)
//   3. Folder (.\remote\<rr_id>\, unlimited in-place worker read with zero browser upload)
import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link, useNavigate } from "react-router";

import {
  DROP_FOLDER_FALLBACK,
  type RemoteRun,
  uploadResult,
  useRemoteRuns,
  waiting,
} from "../../api/bundles";
import { ApiError } from "../../api/client";
import {
  REMOTE_FOLDER_FALLBACK,
  useImportRemoteFolder,
  useRemoteFolders,
} from "../../api/remoteCompute";
import { Modal } from "../../components/Modal";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { bytes } from "../../lib/format";
import { Copy } from "../job/BundleView";

type ImportTab = "upload" | "drop" | "folder";

function when(iso: string): string {
  const d = new Date(iso);
  const today = new Date();
  return d.toDateString() === today.toDateString()
    ? `today ${d.toTimeString().slice(0, 5)}`
    : d.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
}

function Row({
  run,
  focus,
  onDone,
  dropFolder,
}: {
  run: RemoteRun;
  focus: boolean;
  onDone: (jobId: string) => void;
  dropFolder: string;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [progress, setProgress] = useState<{ sent: number; total: number } | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const rank = typeof run.config.rank === "number" ? run.config.rank : null;
  function pick(file: File | undefined) {
    if (!file) return;
    setError(null);
    setProgress({ sent: 0, total: file.size });
    uploadResult(run.id, file, (sent, total) => {
      setProgress({ sent, total });
    })
      .then((job) => {
        onDone(job.id);
      })
      .catch((e: unknown) => {
        setProgress(null);
        setError(e instanceof ApiError ? e : null);
      });
  }
  const refusal = run.refusal as {
    reason?: string;
    detail?: string;
    suggested_action?: string;
    source?: string;
  } | null;
  const pct = progress ? Math.round((100 * progress.sent) / Math.max(1, progress.total)) : null;
  const importing = run.importing ?? null;
  const kind = run.kind ?? "train";
  const family = run.family ?? "image_lora";

  return (
    <li className={focus ? "imp-run focus" : "imp-run"}>
      <span className="id">
        {run.id}{" "}
        {run.format_version === 2 ? (
          <Badge>{kind} · {family}</Badge>
        ) : null}
      </span>
      <span className="meta">
        {run.dataset ?? "?"} · {run.dataset_version_id}
        {rank !== null ? ` · rank ${String(rank)}` : ""} · exported {when(run.created_at)} ·{" "}
        {bytes(run.bundle_bytes)}
      </span>
      <span className="act">
        {importing ? (
          <Link to={`/jobs/${importing.job_id}`} aria-label={`Open the import job ${importing.job_id}`}>
            {importing.job_id}
          </Link>
        ) : (
          <>
            <input
              ref={input}
              type="file"
              accept=".zip,application/zip"
              className="sr-only"
              tabIndex={-1}
              aria-hidden="true"
              onChange={(e) => {
                pick(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
            <Button
              size="sm"
              variant={focus ? "primary" : "secondary"}
              disabled={progress !== null}
              aria-label={`Upload output.zip for ${run.id}`}
              onClick={() => input.current?.click()}
            >
              <Icon name="upload" />
              {run.state === "refused" ? "Upload again" : "Upload output.zip"}
            </Button>
          </>
        )}
      </span>
      {importing ? (
        <span className="meta full" role="status">
          <Icon name="play" />{" "}
          {importing.source === "drop_folder" ? (
            <>
              Importing from the drop folder: <span className="mono">{importing.dropped}</span>
            </>
          ) : importing.source === "remote_folder" ? (
            <>
              Importing in place from remote folder: <span className="mono">{importing.dropped}</span>
            </>
          ) : (
            "Importing the upload"
          )}
          {importing.step && importing.total
            ? ` · check ${String(importing.step)} of ${String(importing.total)}`
            : ""}
        </span>
      ) : null}
      {progress ? (
        <>
          <span
            className="progress"
            role="progressbar"
            aria-valuenow={pct ?? 0}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label={`Uploading output.zip for ${run.id}`}
          >
            <i style={{ "--p": `${String(pct ?? 0)}%` } as React.CSSProperties} />
          </span>
          <span className="meta full">
            Uploading output.zip · {bytes(progress.sent)} of {bytes(progress.total)}
          </span>
        </>
      ) : null}
      {error ? (
        <span className="refused" role="alert">
          <Icon name="alert" />
          <span>
            Refused:{" "}
            <span className="mono">
              {error.problem.code === "bundle_invalid"
                ? error.problem.detail.split(":")[0]
                : error.problem.code}
            </span>
            . {error.problem.detail.replace(/^[a-z_]+: /, "")} {error.problem.suggested_action ?? ""}
          </span>
        </span>
      ) : importing ? null : refusal?.reason && refusal.source === "drop_folder" ? (
        <span className="refused" role="alert">
          <Icon name="alert" />
          <span>
            The dropped file was refused: <span className="mono">{refusal.reason}</span>.{" "}
            {refusal.detail} It is in <span className="mono">{dropFolder}\refused\</span> with the
            reason beside it.
          </span>
        </span>
      ) : refusal?.reason ? (
        <span className="refused">
          <Icon name="alert" />
          <span>
            Last upload refused: <span className="mono">{refusal.reason}</span>. {refusal.detail}{" "}
            {refusal.suggested_action ?? ""}
          </span>
        </span>
      ) : null}
    </li>
  );
}

export function ImportDialog({
  open,
  onOpenChange,
  focusId,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  focusId?: string | null;
}) {
  const [tab, setTab] = useState<ImportTab>("upload");
  const [selectedFolder, setSelectedFolder] = useState<string>("");
  const runs = useRemoteRuns(null, open, open ? 5000 : false);
  const folders = useRemoteFolders(open && tab === "folder");
  const importFolder = useImportRemoteFolder();
  const navigate = useNavigate();
  const client = useQueryClient();
  const close = useRef<HTMLButtonElement>(null);

  const list = waiting(runs.data?.items ?? []);
  const dropFolder = runs.data?.drop_folder ?? DROP_FOLDER_FALLBACK;
  const remoteFolder =
    folders.data?.remote_folder ??
    (runs.data as { remote_folder?: string } | undefined)?.remote_folder ??
    REMOTE_FOLDER_FALLBACK;
  const folderItems = folders.data?.items ?? [];
  const activeFolderId =
    selectedFolder && folderItems.some((f) => f.id === selectedFolder)
      ? selectedFolder
      : (folderItems.find((f) => f.safe && f.remote_run_state !== "imported")?.id ??
        folderItems[0]?.id ??
        "");
  const activeFolder = folderItems.find((f) => f.id === activeFolderId) ?? null;

  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title="Import remote result"
      icon={<Icon name="package" />}
      width={620}
      initialFocus={close}
      footer={
        <Button
          ref={close}
          variant="ghost"
          onClick={() => {
            onOpenChange(false);
          }}
        >
          Close
        </Button>
      }
    >
      <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
        <div
          role="tablist"
          aria-label="Import source"
          style={{ display: "flex", gap: "var(--sp-1)", flexWrap: "wrap" }}
        >
          <Button
            size="sm"
            role="tab"
            aria-selected={tab === "upload"}
            variant={tab === "upload" ? "primary" : "secondary"}
            onClick={() => {
              setTab("upload");
            }}
          >
            Upload zip (≤ 200 MB)
          </Button>
          <Button
            size="sm"
            role="tab"
            aria-selected={tab === "drop"}
            variant={tab === "drop" ? "primary" : "secondary"}
            onClick={() => {
              setTab("drop");
            }}
          >
            Drop folder ({dropFolder})
          </Button>
          <Button
            size="sm"
            role="tab"
            aria-selected={tab === "folder"}
            variant={tab === "folder" ? "primary" : "secondary"}
            onClick={() => {
              setTab("folder");
            }}
          >
            Folder ({remoteFolder} · unlimited)
          </Button>
        </div>

        {tab === "folder" ? (
          folders.isPending ? (
            <Skeleton width={540} height={96} />
          ) : folders.isError ? (
            <ErrorState
              error={folders.error}
              title="Remote folders could not be listed"
              onRetry={() => void folders.refetch()}
            />
          ) : folderItems.length === 0 ? (
            <div className="state">
              <Icon name="folder" />
              <b>No unpacked result folders found in {remoteFolder}.</b>
              <p>
                Extract a large remote <span className="mono">output/</span> into{" "}
                <span className="mono">{remoteFolder}\&lt;bundle_id&gt;\</span> and click Refresh,
                or use <i>Upload zip</i> / <span className="mono">{dropFolder}</span>.
              </p>
              <Button size="sm" onClick={() => void folders.refetch()}>
                <Icon name="refresh" />
                Refresh folders
              </Button>
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
              <div className="field">
                <label htmlFor="imp-remote-folder">
                  Discovered result folders in <span className="mono">{remoteFolder}</span> (read in
                  place · zero browser upload)
                </label>
                <div style={{ display: "flex", gap: "var(--sp-2)" }}>
                  <select
                    id="imp-remote-folder"
                    className="select mono"
                    style={{ flex: 1 }}
                    value={activeFolderId}
                    onChange={(e) => {
                      setSelectedFolder(e.target.value);
                    }}
                  >
                    {folderItems.map((f) => (
                      <option key={f.id} value={f.id}>
                        {remoteFolder}\{f.id}\ — {f.kind ?? "unknown"}/{f.family ?? "?"} ·{" "}
                        {bytes(f.total_bytes)} · {String(f.files)} files
                        {!f.safe ? " [refused]" : ""}
                      </option>
                    ))}
                  </select>
                  <Button size="sm" onClick={() => void folders.refetch()} aria-label="Refresh folders">
                    <Icon name="refresh" />
                  </Button>
                </div>
              </div>

              {activeFolder && !activeFolder.safe ? (
                <div className="callout err" role="alert">
                  <Icon name="alert" />
                  <span>
                    <b>Folder refused:</b> {activeFolder.warning}
                  </span>
                </div>
              ) : null}

              {importFolder.isError ? (
                <ErrorState error={importFolder.error} title="Folder import refused" />
              ) : null}

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span className="note2">
                  Runs all 8 safety &amp; 0-VRAM shape checks directly inside the worker (REG-1.8).
                </span>
                <Button
                  size="sm"
                  variant="primary"
                  disabled={!activeFolder || !activeFolder.safe || importFolder.isPending}
                  onClick={() => {
                    if (!activeFolder) return;
                    importFolder.mutate(activeFolder.id, {
                      onSuccess: (job) => {
                        onOpenChange(false);
                        void navigate(`/jobs/${job.id}`);
                      },
                    });
                  }}
                >
                  <Icon name="upload" />
                  Import folder in place
                </Button>
              </div>
            </div>
          )
        ) : runs.isPending ? (
          <Skeleton width={540} height={80} />
        ) : runs.isError ? (
          <ErrorState
            error={runs.error}
            title="The bundles could not be loaded"
            onRetry={() => void runs.refetch()}
          />
        ) : list.length === 0 ? (
          <div className="state">
            <Icon name="package" />
            <b>No bundle is waiting for a result.</b>
            <p>
              Export a bundle from <i>Train a model</i>, <i>Models</i>, or <i>Datasets</i> first:
              choose <i>Kaggle or Colab bundle</i>.
            </p>
          </div>
        ) : (
          <div className="imp">
            <span>
              {tab === "drop" ? (
                <>
                  Save <span className="mono">&lt;bundle_id&gt;-output.zip</span> (any size — no 200
                  MB cap) into the drop folder <span className="mono">{dropFolder}</span>{" "}
                  <Copy text={dropFolder} label="Copy the drop folder's path" />. Stratal picks it up
                  automatically within a minute and runs all eight checks.
                </>
              ) : (
                <>
                  Bundles waiting for their result. Save the result into the drop folder{" "}
                  <span className="mono">{dropFolder}</span>{" "}
                  <Copy text={dropFolder} label="Copy the drop folder's path" />, upload{" "}
                  <span className="mono">output.zip</span> (≤ 200 MB), or switch to{" "}
                  <b>Folder ({remoteFolder})</b> for multi-GB results.
                </>
              )}
            </span>
            <ul className="imp-runs" aria-label="Bundles waiting for a result">
              {list.map((r) => (
                <Row
                  key={r.id}
                  run={r}
                  dropFolder={dropFolder}
                  focus={r.id === focusId || (list.length === 1 && !focusId)}
                  onDone={(jobId) => {
                    void client.invalidateQueries({ queryKey: ["remote-runs"] });
                    onOpenChange(false);
                    void navigate(`/jobs/${jobId}`);
                  }}
                />
              ))}
            </ul>
          </div>
        )}
      </div>
    </Modal>
  );
}
