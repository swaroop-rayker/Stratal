// SCR-11 frame C: one version and everything that made it (REG-1.1); a version whose
// weights retention deleted keeps its metadata and offers Re-train (REG-2.7). An image LoRA
// (M14) shows its delta, its validation loss and its before/after report (IMG-1.3).
import { useEffect, useRef } from "react";
import { Link, useNavigate } from "react-router";

import { usePin, useRetrain, useVersionDetail } from "../../api/registry";
import { Drawer } from "../../components/Drawer";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { bytes, clock, DASH } from "../../lib/format";
import { AdapterEvalCard } from "./AdapterEvalCard";
import { GenEvalSection } from "./GenPanel";
import { ImgReport } from "./ImgReport";
import { LmEvalSection } from "./LmPanel";
import { isM19Task, M19EvalSection } from "./M19Panel";
import { RemoteModelActions } from "./RemoteModelActions";
import { TranslateReport } from "./TranslateReport";
import { VersionLabel } from "./parts";
import { TaskMetrics } from "./TaskMetrics";

function short(hash: string): string {
  return hash.length > 10 ? `${hash.slice(0, 4)}…${hash.slice(-4)}` : hash;
}

export function VersionDrawer({ versionId, onClose, onTry }: {
  versionId: string | null;
  onClose: () => void;
  onTry: (id: string) => void;
}) {
  const detail = useVersionDetail(versionId);
  // The version last shown, for returning focus to its row once versionId is null again.
  const last = useRef<string | null>(null);
  useEffect(() => {
    if (versionId !== null) last.current = versionId;
  }, [versionId]);
  const pin = usePin();
  const retrain = useRetrain();
  const navigate = useNavigate();
  const v = detail.data;
  // The parent: the lineage's base, or since M11 a trained version, maybe in another lineage
  // (RUN-1.10; SCR-11 v2 frame E).
  const parent = useVersionDetail(v?.parent_version_id ?? null).data;
  // An image LoRA (M14, M14-sheets_v1 frame F): a delta on SD 1.5, with its before/after report.
  const imageLora = v?.weights_kind === "adapter" && (v.base_model ?? "").startsWith("sd-1.5@");
  // A translation adapter (M15, M15-sheets_v1 frame G): a delta on MarianMT, with its report.
  const translation = v?.weights_kind === "adapter" && (v.base_model ?? "").startsWith("opus-mt-");
  // An LLM QLoRA adapter (cannot be served directly via /predict; Ollama serves GGUF).
  const llmAdapter = v?.weights_kind === "adapter" && (v.base_model ?? "").startsWith("qwen");
  // Any M20 adapter (encoder, vision, seq2seq, builder LoRA, QLoRA) shows its EVAL-1.5 base-vs-adapter card.
  const isAdapter = v?.weights_kind === "adapter";
  // A translation model from scratch (EVAL-1.4): full weights, the same report, not in chat.
  const scratch = (v?.config as { method?: unknown } | null | undefined)?.method === "scratch";
  const usable = v?.state === "trained" && v.weights_status === "present";
  const metrics = (v?.metrics ?? {}) as Record<string, unknown>;
  const continuationMode = typeof metrics.continuation_mode === "string" ? metrics.continuation_mode : null;
  const continuationReason = typeof metrics.continuation_reason === "string" ? metrics.continuation_reason : null;
  const generative = typeof metrics.gen_family === "string";
  const m19Task = isM19Task(metrics.task) ? metrics.task : null;
  const languageModeling =
    !m19Task &&
    (typeof metrics.val_bpb === "number" ||
      typeof metrics.bpb === "number" ||
      typeof metrics.val_perplexity === "number");
  const loss = (k: string) => (typeof metrics[k] === "number" ? (metrics[k]).toFixed(4) : "—");
  return (
    <Drawer
      open={versionId !== null}
      onOpenChange={(open) => { if (!open) onClose(); }}
      title={versionId ?? "Version"}
      heading={
        <h2 className="mono" style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
          {versionId}
          {v ? <VersionLabel state={v.state} /> : null}
        </h2>
      }
      width={imageLora || translation || scratch ? 620 : 560}
      returnFocus={() => document.querySelector<HTMLElement>(`tr[data-version="${last.current ?? ""}"]`)}
    >
      <div className="scr11 in-dialog" style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
        {detail.isPending ? (
          <Skeleton width={360} height={120} />
        ) : detail.isError || !v ? (
          <ErrorState error={detail.error} title="The version could not be loaded" onRetry={() => void detail.refetch()} />
        ) : (
          <>
            {v.weights_status === "weights_deleted" ? (
              <div className="callout">
                <span style={{ flex: 1 }}>
                  Weights deleted by retention
                  {v.weights_deleted_at ? ` at ${clock(v.weights_deleted_at).slice(0, 5)}` : ""}
                  {v.weights_deleted_by_job_id ? (
                    <>
                      {" "}(<Link className="mono" to={`/jobs/${v.weights_deleted_by_job_id}`}>{v.weights_deleted_by_job_id}</Link>)
                    </>
                  ) : null}
                  . Metadata kept.
                </span>
                {v.state === "trained" ? (
                  <Button
                    size="sm"
                    variant="primary"
                    disabled={retrain.isPending}
                    onClick={() => {
                      retrain.mutate(v.id, {
                        onSuccess: (job) => void navigate(`/jobs/${job.id}`),
                      });
                    }}
                  >
                    <Icon name="refresh" />
                    Re-train
                  </Button>
                ) : null}
              </div>
            ) : null}
            {retrain.isError ? <ErrorState error={retrain.error} title="Re-train was refused" /> : null}
            {v.note ? <p className="note2">{v.note}</p> : null}
            <div className="kv">
              <span>Dataset version</span>
              <span className="mono">
                {v.dataset_version_id ? <Link to={`/versions/${v.dataset_version_id}`}>{v.dataset_version_id}</Link> : DASH}
              </span>
              <span>Job</span>
              <span className="mono">{v.job_id ? <Link to={`/jobs/${v.job_id}`}>{v.job_id}</Link> : DASH}</span>
              <span>Created</span>
              <span className="mono">{clock(v.trained_at ?? v.created_at).slice(0, 5)}</span>
              <span>Parent</span>
              <span className="mono">
                {v.parent_version_id ? (
                  parent && parent.state !== "base" ? (
                    <>
                      <Link to={`/models/${parent.lineage_id}?version=${parent.id}`}>{parent.id}</Link>
                      {parent.lineage_id !== v.lineage_id ? <> in <b>{parent.lineage_name}</b> <Badge>another lineage</Badge></> : null}
                    </>
                  ) : `${v.parent_version_id} (base)`
                ) : v.state === "base" ? "none: this is the base" : "none"}
              </span>
              {v.children.length ? (
                <>
                  <span>Fine-tuned into</span>
                  <span className="mono">
                    {v.children.map((c, i) => (
                      <span key={c.id}>
                        {i ? ", " : ""}
                        <Link to={`/models/${c.lineage_id}?version=${c.id}`}>{c.id}</Link>
                        {c.lineage_id !== v.lineage_id ? <> in <b>{c.lineage_name}</b></> : null}
                      </span>
                    ))}
                  </span>
                </>
              ) : null}
              {imageLora ? (
                <>
                  <span>Trained</span>
                  <span>{v.remote_run_id ? <>remotely{typeof metrics.gpu === "string" ? ` on a ${metrics.gpu}` : ""} · <span className="mono">{v.remote_run_id}</span></> : "here, on this laptop"}</span>
                  <span>Weights</span>
                  <span className="mono">delta on {(v.base_model ?? "").replace(/@(.{7}).*/, "@$1")} · {bytes(v.weights_bytes)}</span>
                  <span>Validation loss</span>
                  <span className="mono">{v.remote_run_id ? `${loss("remote_val_loss")} reported · ${loss("val_loss")} here` : loss("val_loss")} · base {loss("base_val_loss")}</span>
                </>
              ) : null}
              {scratch ? (
                <>
                  <span>Weights</span>
                  <span className="mono">from scratch{typeof metrics.trainable_parameters === "number" ? ` · ${(metrics.trainable_parameters / 1e6).toFixed(1)} M parameters` : ""} · {bytes(v.weights_bytes)}</span>
                  <span>Validation loss</span>
                  <span className="mono">{loss("val_loss")}</span>
                </>
              ) : null}
              {isAdapter && !imageLora ? (
                <>
                  <span>Adapter delta</span>
                  <span className="mono">{(v.base_model ?? "").replace(/@(.{7}).*/, "@$1")} · {bytes(v.weights_bytes)}</span>
                </>
              ) : null}
              {continuationMode ? (
                <>
                  <span>Continuation</span>
                  <span>
                    <Badge tone={continuationMode === "refit" ? "warn" : "ok"}>{continuationMode}</Badge>
                    {continuationReason ? <span className="note2"> {continuationReason}</span> : null}
                  </span>
                </>
              ) : null}
              <span>Config hash</span>
              <span className="mono" title={v.config_hash}>{short(v.config_hash)}</span>
              {v.study_id ? (
                <>
                  <span>Study</span>
                  <span className="mono"><Link to={`/studies/${v.study_id}`}>{v.study_id}</Link> · its best trial</span>
                </>
              ) : null}
              <span>Retention</span>
              <span>{v.retention_reason}</span>
            </div>
            {!imageLora && !translation ? <AdapterEvalCard versionId={v.id} /> : null}
            <RemoteModelActions
              versionId={v.id}
              datasetVersionId={v.dataset_version_id}
              weightsKind={v.weights_kind}
              baseModel={v.base_model}
              remoteRunId={v.remote_run_id}
              metrics={metrics}
              config={v.config}
              usable={usable}
            />
            {translation || scratch ? (
              <TranslateReport versionId={v.id} canBuild={usable} />
            ) : imageLora ? (
              <ImgReport versionId={v.id} canBuild={v.state === "trained" && v.weights_status === "present"} />
            ) : generative ? (
              <GenEvalSection versionId={v.id} />
            ) : m19Task ? (
              <M19EvalSection versionId={v.id} task={m19Task} />
            ) : languageModeling ? (
              <LmEvalSection versionId={v.id} />
            ) : <TaskMetrics
              version={v}
              onRetrain={v.weights_status === "weights_deleted" || v.state !== "trained" ? null : () => {
                retrain.mutate(v.id, { onSuccess: (job) => void navigate(`/jobs/${job.id}`) });
              }}
            />}
            <pre className="code">{JSON.stringify(v.config, null, 2)}</pre>
            <div style={{ display: "flex", gap: "var(--sp-2)", flexWrap: "wrap" }}>
              {v.state === "trained" ? (
                <Button
                  size="sm"
                  aria-pressed={v.pinned}
                  disabled={pin.isPending || (v.weights_status !== "present" && !v.pinned)}
                  onClick={() => { pin.mutate({ id: v.id, pinned: !v.pinned }); }}
                >
                  <Icon name="pin" />
                  {v.pinned ? "Unpin" : "Pin"}
                </Button>
              ) : null}
              {scratch ? (
                <span className="note2">For comparing with MarianMT; not offered in chat.</span>
              ) : translation ? (
                usable ? <Link className="btn sm primary" to={`/chat?adapter=${v.id}`}><Icon name="translate" />Translate with this adapter</Link> : null
              ) : imageLora ? (
                v.state === "trained" && v.weights_status === "present" ? (
                  <Link className="btn sm primary" to={`/chat?lora=${v.id}`}><Icon name="wand" />Generate with this LoRA</Link>
                ) : null
              ) : llmAdapter ? (
                <span className="note2">LLM QLoRA adapters are evaluated via held-out loss; Chat serves GGUF models through Ollama.</span>
              ) : (
                <Button
                  size="sm"
                  disabled={v.weights_status !== "present" || v.state === "partial"}
                  onClick={() => { onTry(v.id); }}
                >
                  Try it
                </Button>
              )}
              {v.state === "trained" && v.weights_status === "present" && (v.config as { model?: { kind?: string } } | null)?.model && (v.config as { model: { kind?: string } }).model.kind !== "sklearn" ? (
                // RUN-1.10: a trained network starts a run from its weights (SCR-09 v2, decision 1).
                <Button size="sm" onClick={() => { void navigate(`/runs/new?init_from=${v.id}`); }}>
                  <Icon name="branch" />
                  Fine-tune…
                </Button>
              ) : null}
              {v.state === "trained" && v.dataset_version_id && !imageLora && !translation && !scratch ? (
                // EVAL-1.3: compare with the other versions scored on this version's split.
                <Button size="sm" onClick={() => { void navigate(`/models/compare?split=${v.dataset_version_id ?? ""}&v=${v.id}`); }}>
                  <Icon name="grid" />
                  Compare on this test split
                </Button>
              ) : null}
            </div>
          </>
        )}
      </div>
    </Drawer>
  );
}
