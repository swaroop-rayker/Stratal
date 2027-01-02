// SCR-11 Remote actions inside VersionDrawer (EVAL-1.6, RUN-1.15, DATA-1.6, RUN-1.14;
// G2 mockup M21-remote-compute_v2 Frame C): Score remotely…, Predict remotely…,
// Fine-tune remotely…, Export weights pack…, and remote-only (> 6 GB) local-serving guidance.
import { useState } from "react";
import { useNavigate } from "react-router";

import {
  type BundleFamily,
  type BundleKind,
  useExportPack,
  useExportRemoteBundle,
  useRemoteEstimate,
  useRemoteProfiles,
} from "../../api/remoteCompute";
import { Modal } from "../../components/Modal";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon } from "../../components/ui";
import { gb } from "../../lib/format";

export function inferBundleFamily(
  weightsKind: string,
  baseModel: string | null | undefined,
  config: Record<string, unknown> | null | undefined,
): BundleFamily {
  const base = (baseModel ?? "").toLowerCase();
  if (base.startsWith("sd-1.5@")) return "image_lora";
  if (weightsKind === "adapter") {
    if (base.startsWith("qwen") || base.startsWith("llama") || base.startsWith("mistral") || base.startsWith("gemma") || base.startsWith("phi")) {
      return "qlora";
    }
    if (base.startsWith("opus-mt") || base.startsWith("nllb") || base.startsWith("t5") || base.startsWith("bart")) {
      return "seq2seq_adapter";
    }
    if (base.includes("vit") || base.includes("convnext") || base.includes("swin") || base.includes("dinov2")) {
      return "vision_adapter";
    }
    if (!base.startsWith("version:")) return "encoder_adapter";
  }
  const fam = typeof config?.family === "string" ? config.family : null;
  if (fam === "qlora" || fam === "encoder_adapter" || fam === "vision_adapter" || fam === "seq2seq_adapter" || fam === "image_lora") {
    return fam;
  }
  return "builder";
}

export function RemoteModelActions({
  versionId,
  datasetVersionId,
  weightsKind,
  baseModel,
  remoteRunId,
  metrics,
  config,
  usable,
}: {
  versionId: string;
  datasetVersionId: string | null;
  weightsKind: string;
  baseModel: string | null | undefined;
  remoteRunId: string | null | undefined;
  metrics: Record<string, unknown>;
  config: Record<string, unknown> | null | undefined;
  usable: boolean;
}) {
  const navigate = useNavigate();
  const [modalKind, setModalKind] = useState<BundleKind | null>(null);
  const [profileId, setProfileId] = useState("t4_16gb");
  const [batchSize, setBatchSize] = useState(16);
  const [seed, setSeed] = useState(42);

  const isClassical =
    typeof (config?.model as { kind?: unknown } | undefined)?.kind === "string" &&
    (config?.model as { kind?: string }).kind === "sklearn";
  const family = inferBundleFamily(weightsKind, baseModel, config);
  const remoteOnly =
    typeof metrics.smoke_skipped === "string" && metrics.smoke_skipped.includes("vram");

  const profiles = useRemoteProfiles(modalKind !== null);
  const estimate = useRemoteEstimate(
    modalKind !== null
      ? {
          family,
          kind: modalKind,
          target_profile: profileId,
          model_version_id: versionId,
          dataset_version: datasetVersionId,
          config: { batch_size: batchSize, seed },
        }
      : null,
    modalKind !== null,
  );
  const exportBundle = useExportRemoteBundle();
  const exportPack = useExportPack();

  if (isClassical || !usable) return null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-2)" }}>
      <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", flexWrap: "wrap" }}>
        {remoteRunId ? (
          <Badge tone="info">
            Trained remotely{typeof metrics.gpu === "string" ? ` (${metrics.gpu})` : ""}
          </Badge>
        ) : null}
        {remoteOnly ? (
          <Badge tone="warn">Remote-only (&gt; 6 GB local VRAM)</Badge>
        ) : remoteRunId ? (
          <Badge tone="ok">Fits local 6 GB GPU</Badge>
        ) : null}
      </div>

      {remoteOnly ? (
        <div className="callout warn" role="status">
          <Icon name="alert" />
          <span>
            <b>Local live serving unavailable (exceeds 5.1 GB local cap):</b> Live remote serving is
            out of scope (SPEC §5). Use <b>Score remotely…</b> (EVAL-1.6) or{" "}
            <b>Predict remotely…</b> (RUN-1.15) on Kaggle/Colab instead.
          </span>
        </div>
      ) : null}

      <div style={{ display: "flex", gap: "var(--sp-2)", flexWrap: "wrap" }}>
        {datasetVersionId ? (
          <>
            <Button
              size="sm"
              variant={remoteOnly ? "primary" : "secondary"}
              onClick={() => {
                setModalKind("eval");
              }}
            >
              <Icon name="check" />
              Score remotely…
            </Button>
            <Button
              size="sm"
              onClick={() => {
                setModalKind("infer");
              }}
            >
              <Icon name="play" />
              Predict remotely…
            </Button>
          </>
        ) : null}
        <Button
          size="sm"
          onClick={() => {
            if (weightsKind === "adapter" && baseModel && !baseModel.startsWith("version:")) {
              const baseName = baseModel.split("@")[0] ?? "";
              void navigate(
                `/runs/new?kind=finetune&model=${encodeURIComponent(baseName)}&from=${encodeURIComponent(versionId)}&where=bundle`,
              );
            } else {
              void navigate(`/runs/new?init_from=${encodeURIComponent(versionId)}&where=bundle`);
            }
          }}
        >
          <Icon name="branch" />
          Fine-tune remotely…
        </Button>
        <Button
          size="sm"
          disabled={exportPack.isPending}
          onClick={() => {
            exportPack.mutate(
              { kind: "weights", model_version_id: versionId },
              { onSuccess: (job) => void navigate(`/jobs/${job.id}`) },
            );
          }}
        >
          <Icon name="package" />
          Export weights pack…
        </Button>
      </div>

      {exportPack.isError ? (
        <ErrorState error={exportPack.error} title="Weights Pack export refused" />
      ) : null}

      <Modal
        open={modalKind !== null}
        onOpenChange={(open) => {
          if (!open) setModalKind(null);
        }}
        title={modalKind === "eval" ? "Score remotely (EVAL-1.6)" : "Predict remotely (RUN-1.15)"}
        icon={<Icon name="package" />}
        width={520}
        footer={
          <>
            <Button
              variant="ghost"
              onClick={() => {
                setModalKind(null);
              }}
            >
              Cancel
            </Button>
            <Button
              variant="primary"
              disabled={
                !datasetVersionId ||
                exportBundle.isPending ||
                (estimate.data !== undefined && !estimate.data.fits_remote)
              }
              onClick={() => {
                if (!datasetVersionId || !modalKind) return;
                exportBundle.mutate(
                  {
                    dataset_version: datasetVersionId,
                    kind: modalKind,
                    family,
                    target_profile: profileId,
                    model_version_id: versionId,
                    config: { batch_size: batchSize, seed },
                  },
                  {
                    onSuccess: (job) => {
                      setModalKind(null);
                      void navigate(`/jobs/${job.id}`);
                    },
                  },
                );
              }}
            >
              <Icon name="download" />
              {modalKind === "eval" ? "Export eval bundle" : "Export inference bundle"}
            </Button>
          </>
        }
      >
        <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
          <span className="note2">
            Model <span className="mono">{versionId}</span> ({family}) on split{" "}
            <span className="mono">{datasetVersionId}</span>.
          </span>
          <div className="field">
            <label htmlFor="rem-profile">Remote GPU profile</label>
            <select
              id="rem-profile"
              className="select"
              value={profileId}
              onChange={(e) => {
                setProfileId(e.target.value);
              }}
            >
              {(profiles.data?.items ?? [
                { id: "t4_16gb", display: "Kaggle / Colab T4 (16 GB)", safe_cap_mb: 13056, recommended_precision: "fp16" },
                { id: "l4_24gb", display: "Colab L4 (24 GB)", safe_cap_mb: 20400, recommended_precision: "bf16" },
                { id: "a100_40gb", display: "Colab A100 (40 GB)", safe_cap_mb: 34816, recommended_precision: "bf16" },
              ]).map((p) => (
                <option key={p.id} value={p.id}>
                  {p.display} · cap {gb(p.safe_cap_mb)} GB ({p.recommended_precision})
                </option>
              ))}
            </select>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "var(--sp-2)" }}>
            <div className="field">
              <label htmlFor="rem-bs">Batch size</label>
              <input
                id="rem-bs"
                className="input mono"
                type="number"
                min={1}
                max={256}
                value={batchSize}
                onChange={(e) => {
                  setBatchSize(Math.max(1, Number(e.target.value) || 1));
                }}
              />
            </div>
            <div className="field">
              <label htmlFor="rem-seed">Seed (NFR-4)</label>
              <input
                id="rem-seed"
                className="input mono"
                type="number"
                min={0}
                value={seed}
                onChange={(e) => {
                  setSeed(Math.max(0, Number(e.target.value) || 0));
                }}
              />
            </div>
          </div>
          {estimate.data ? (
            <div className={estimate.data.fits_remote ? "callout ok" : "callout err"} role="status">
              <Icon name={estimate.data.fits_remote ? "check" : "alert"} />
              <span>
                <b>
                  Est. {gb(estimate.data.vram_mb)} GB / {gb(estimate.data.safe_cap_mb)} GB on{" "}
                  {estimate.data.profile_display}.
                </b>{" "}
                {estimate.data.fits_remote
                  ? modalKind === "eval"
                    ? "On import, Stratal verifies 100% row_key coverage, recomputes metrics locally, and runs a 16-row local spot-check where the model fits."
                    : "On import, Stratal runs a 16-row local spot-check where the model fits and commits an immutable remote_infer dataset version."
                  : estimate.data.incompatibility_reason ??
                    estimate.data.suggestions.join(" · ")}
              </span>
            </div>
          ) : null}
          {exportBundle.isError ? (
            <ErrorState error={exportBundle.error} title="Remote bundle export refused" />
          ) : null}
        </div>
      </Modal>
    </div>
  );
}
