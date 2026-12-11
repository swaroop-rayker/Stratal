// SCR-11's Import LoRA… dialog (M14; mockup M14-sheets_v1 frame E, G2 2026-12-04; IMG-1.4,
// ADR-0027 rule 11): the bundles waiting for their result, each with Upload output.zip. An
// upload's progress shows on its row; a refusal the upload itself reveals shows there too, and
// the job's checks show on SCR-04, which the dialog opens once the import is queued.
// M14b (mockup M14b-sheet_v1 frame B, G2 2026-12-09; IMG-1.4.AC2, Addendum A3): the drop
// folder named first; a row being imported shows its job and check, with no upload; a refused
// dropped file says where it went.
import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link, useNavigate } from "react-router";

import { ApiError } from "../../api/client";
import { DROP_FOLDER_FALLBACK, type RemoteRun, uploadResult, useRemoteRuns, waiting } from "../../api/bundles";
import { Modal } from "../../components/Modal";
import { ErrorState } from "../../components/states";
import { Button, Icon, Skeleton } from "../../components/ui";
import { bytes } from "../../lib/format";
import { Copy } from "../job/BundleView";

function when(iso: string): string {
  const d = new Date(iso);
  const today = new Date();
  return d.toDateString() === today.toDateString()
    ? `today ${d.toTimeString().slice(0, 5)}`
    : d.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
}

function Row({ run, focus, onDone, dropFolder }: { run: RemoteRun; focus: boolean; onDone: (jobId: string) => void; dropFolder: string }) {
  const input = useRef<HTMLInputElement>(null);
  const [progress, setProgress] = useState<{ sent: number; total: number } | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const rank = typeof run.config.rank === "number" ? run.config.rank : "?";
  function pick(file: File | undefined) {
    if (!file) return;
    setError(null);
    setProgress({ sent: 0, total: file.size });
    uploadResult(run.id, file, (sent, total) => { setProgress({ sent, total }); })
      .then((job) => { onDone(job.id); })
      .catch((e: unknown) => {
        setProgress(null);
        setError(e instanceof ApiError ? e : null);
      });
  }
  const refusal = run.refusal as { reason?: string; detail?: string; suggested_action?: string; source?: string } | null;
  const pct = progress ? Math.round((100 * progress.sent) / Math.max(1, progress.total)) : null;
  const importing = run.importing ?? null;
  return (
    <li className={focus ? "imp-run focus" : "imp-run"}>
      <span className="id">{run.id}</span>
      <span className="meta">{run.dataset ?? "?"} · {run.dataset_version_id} · rank {String(rank)} · exported {when(run.created_at)} · {bytes(run.bundle_bytes)}</span>
      <span className="act">
        {importing ? (
          <Link to={`/jobs/${importing.job_id}`} aria-label={`Open the import job ${importing.job_id}`}>{importing.job_id}</Link>
        ) : (
          <>
            <input ref={input} type="file" accept=".zip,application/zip" className="sr-only" tabIndex={-1} aria-hidden="true"
              onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
            <Button size="sm" variant={focus ? "primary" : "secondary"} disabled={progress !== null}
              aria-label={`Upload output.zip for ${run.id}`} onClick={() => input.current?.click()}>
              <Icon name="upload" />{run.state === "refused" ? "Upload again" : "Upload output.zip"}
            </Button>
          </>
        )}
      </span>
      {importing ? (
        <span className="meta full" role="status">
          <Icon name="play" />{" "}
          {importing.source === "drop_folder" ? <>Importing from the drop folder: <span className="mono">{importing.dropped}</span></> : "Importing the upload"}
          {importing.step && importing.total ? ` · check ${String(importing.step)} of ${String(importing.total)}` : ""}
        </span>
      ) : null}
      {progress ? (
        <>
          <span className="progress" role="progressbar" aria-valuenow={pct ?? 0} aria-valuemin={0} aria-valuemax={100} aria-label={`Uploading output.zip for ${run.id}`}>
            <i style={{ "--p": `${String(pct ?? 0)}%` } as React.CSSProperties} />
          </span>
          <span className="meta full">Uploading output.zip · {bytes(progress.sent)} of {bytes(progress.total)}</span>
        </>
      ) : null}
      {error ? (
        <span className="refused" role="alert"><Icon name="alert" /><span>Refused: <span className="mono">{error.problem.code === "bundle_invalid" ? error.problem.detail.split(":")[0] : error.problem.code}</span>. {error.problem.detail.replace(/^[a-z_]+: /, "")} {error.problem.suggested_action ?? ""}</span></span>
      ) : importing ? null : refusal?.reason && refusal.source === "drop_folder" ? (
        <span className="refused" role="alert"><Icon name="alert" /><span>The dropped file was refused: <span className="mono">{refusal.reason}</span>. {refusal.detail} It is in <span className="mono">{dropFolder}\refused\</span> with the reason beside it.</span></span>
      ) : refusal?.reason ? (
        <span className="refused"><Icon name="alert" /><span>Last upload refused: <span className="mono">{refusal.reason}</span>. {refusal.detail} {refusal.suggested_action ?? ""}</span></span>
      ) : null}
    </li>
  );
}

export function ImportDialog({ open, onOpenChange, focusId }: { open: boolean; onOpenChange: (open: boolean) => void; focusId?: string | null }) {
  const runs = useRemoteRuns(null, open, open ? 5000 : false);
  const navigate = useNavigate();
  const client = useQueryClient();
  const close = useRef<HTMLButtonElement>(null);
  const list = waiting(runs.data?.items ?? []);
  const dropFolder = runs.data?.drop_folder ?? DROP_FOLDER_FALLBACK;
  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title="Import LoRA"
      icon={<Icon name="package" />}
      width={560}
      initialFocus={close}
      footer={<Button ref={close} variant="ghost" onClick={() => { onOpenChange(false); }}>Close</Button>}
    >
      {runs.isPending ? (
        <Skeleton width={500} height={80} />
      ) : runs.isError ? (
        <ErrorState error={runs.error} title="The bundles could not be loaded" onRetry={() => void runs.refetch()} />
      ) : list.length === 0 ? (
        <div className="state">
          <Icon name="package" />
          <b>No bundle is waiting for a result.</b>
          <p>Export a bundle from <i>Train a model</i> first: choose <i>Kaggle/Colab bundle</i> on the run setup.</p>
        </div>
      ) : (
        <div className="imp">
          <span>Bundles exported from <i>Train a model</i>, waiting for their result. Save the result into the drop folder <span className="mono">{dropFolder}</span> <Copy text={dropFolder} label="Copy the drop folder's path" /> as the notebook names it, or upload the <span className="mono">output.zip</span> that <span className="mono">run.py</span> wrote (at most 200 MB). Both run the same eight checks.</span>
          <ul className="imp-runs" aria-label="Bundles waiting for a result">
            {list.map((r) => (
              <Row key={r.id} run={r} dropFolder={dropFolder} focus={r.id === focusId || (list.length === 1 && !focusId)} onDone={(jobId) => {
                void client.invalidateQueries({ queryKey: ["remote-runs"] });
                onOpenChange(false);
                void navigate(`/jobs/${jobId}`);
              }} />
            ))}
          </ul>
        </div>
      )}
    </Modal>
  );
}
