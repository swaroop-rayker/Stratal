// SCR-03 Remote compute panels (RUN-1.15, DATA-1.6; G2 mockup M21-remote-compute_v2 Frame B):
//   - RemoteInferProvenanceBanner: shown on stage="remote_infer" dataset versions
//   - DataPacksCard: reusable verified Data Packs on this dataset version + Export data pack…
//   - PredictRemotelyDrawer: slide-over drawer to export a kind="infer" remote batch-inference bundle
import { useState } from "react";
import { Link, useNavigate } from "react-router";

import { useLineages } from "../../api/registry";
import {
  packDownloadUrl,
  useDataPacks,
  useExportPack,
  useExportRemoteBundle,
  useRemoteEstimate,
  useRemoteProfiles,
} from "../../api/remoteCompute";
import { Drawer } from "../../components/Drawer";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon } from "../../components/ui";
import { bytes, gb } from "../../lib/format";
import { inferBundleFamily } from "../models/RemoteModelActions";
import type { Version } from "./rows";

/** Provenance banner shown on SCR-03 when a dataset version was imported from remote batch inference. */
export function RemoteInferProvenanceBanner({ version }: { version: Version }) {
  if (version.stage !== "remote_infer") return null;
  const cfg = version.config as {
    remote_run_id?: string;
    model_version_id?: string | null;
    gpu?: string;
    precision?: string;
    spot_check?: { status?: string; matched_count?: number; sample_size?: number; max_abs_diff?: number };
  };
  const spot = cfg.spot_check;
  return (
    <div
      className="callout ok"
      role="status"
      aria-label="Remote batch inference provenance"
      style={{ display: "flex", flexDirection: "column", gap: "var(--sp-1)" }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", flexWrap: "wrap" }}>
        <Icon name="check" />
        <b>Remote batch inference predictions</b>
        <Badge tone="info">stage: remote_infer</Badge>
        {spot?.status === "passed" ? (
          <Badge tone="ok">
            Spot-check passed ({String(spot.matched_count ?? spot.sample_size ?? 0)}/{String(spot.sample_size ?? 0)})
          </Badge>
        ) : spot?.status === "skipped_too_large_for_local" ? (
          <Badge tone="warn">Not spot-checked · &gt; 6 GB local VRAM</Badge>
        ) : null}
      </div>
      <span>
        {version.parent_version_id ? (
          <>
            Source <Link className="mono" to={`/versions/${version.parent_version_id}`}>{version.parent_version_id}</Link> →{" "}
          </>
        ) : null}
        {cfg.model_version_id ? <>Model <span className="mono">{cfg.model_version_id}</span> → </> : null}
        {cfg.remote_run_id ? <>Remote run <span className="mono">{cfg.remote_run_id}</span></> : null}
        {cfg.gpu ? <> on <b>{cfg.gpu}</b> ({cfg.precision ?? "fp16"})</> : null}.
      </span>
    </div>
  );
}

/** Compact reusable Data Packs bar + Export data pack… & Predict remotely… buttons for SCR-03. */
export function DataPacksBar({
  version,
  onPredictRemotely,
}: {
  version: Version;
  onPredictRemotely: () => void;
}) {
  const navigate = useNavigate();
  const packs = useDataPacks({ kind: "data", dataset_version_id: version.version_id });
  const exportPack = useExportPack();
  const items = packs.data?.items ?? [];

  return (
    <section
      aria-label="Remote compute packs and batch inference"
      style={{
        display: "flex",
        flexDirection: "column",
        gap: "var(--sp-2)",
        padding: "var(--sp-2) var(--sp-3)",
        borderRadius: "var(--r-md)",
        border: "var(--bw) solid var(--border)",
        background: "var(--surface)",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", flexWrap: "wrap" }}>
        <span style={{ fontSize: "var(--fs-12)", fontWeight: "var(--fw-semibold)" }}>
          Remote compute
        </span>
        <span className="req">DATA-1.6 · RUN-1.15</span>
        <span className="spacer" />
        <Button
          size="sm"
          disabled={exportPack.isPending}
          onClick={() => {
            exportPack.mutate(
              { kind: "data", dataset_version_id: version.version_id },
              { onSuccess: (job) => void navigate(`/jobs/${job.id}`) },
            );
          }}
        >
          <Icon name="package" />
          Export data pack…
        </Button>
        <Button size="sm" variant="primary" onClick={onPredictRemotely}>
          <Icon name="play" />
          Predict remotely…
        </Button>
      </div>

      {exportPack.isError ? (
        <ErrorState error={exportPack.error} title="Data Pack export refused" />
      ) : null}

      {items.length > 0 ? (
        <div className="table-wrap">
          <table className="t">
            <thead>
              <tr>
                <th>Reusable Data Pack</th>
                <th>Status</th>
                <th className="r">Size</th>
                <th className="r">Action</th>
              </tr>
            </thead>
            <tbody>
              {items.map((p) => (
                <tr key={p.id}>
                  <td className="mono">{p.id}</td>
                  <td>
                    <Badge tone={p.downloadable ? "ok" : "warn"}>
                      {p.downloadable ? "SHA-256 verified" : "Purged"}
                    </Badge>
                  </td>
                  <td className="r mono">{bytes(p.pack_bytes)}</td>
                  <td className="r">
                    {p.downloadable ? (
                      <a className="btn sm" href={packDownloadUrl(p.id)} download={`${p.id}.zip`}>
                        <Icon name="download" />
                        Download zip
                      </a>
                    ) : (
                      <span className="note2">—</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </section>
  );
}

/** Slide-over drawer for SCR-03 *Predict remotely…* (kind="infer", RUN-1.15). */
export function PredictRemotelyDrawer({
  version,
  open,
  onOpenChange,
}: {
  version: Version;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const navigate = useNavigate();
  const lineages = useLineages("trained", "");
  const packs = useDataPacks({ kind: "data", dataset_version_id: version.version_id }, open);
  const profiles = useRemoteProfiles(open);
  const exportPack = useExportPack();
  const exportBundle = useExportRemoteBundle();

  // Only PyTorch models/adapters (exclude classical sklearn lineages).
  const candidateModels = (lineages.data?.items ?? []).filter(
    (l): l is typeof l & { latest_version_id: string } =>
      typeof l.latest_version_id === "string" &&
      l.latest_version_id.length > 0 &&
      (l.model as { kind?: string }).kind !== "sklearn",
  );
  const [selectedVersionId, setSelectedVersionId] = useState("");
  const [profileId, setProfileId] = useState("t4_16gb");
  const [packId, setPackId] = useState("");
  const [batchSize, setBatchSize] = useState(32);
  const [seed, setSeed] = useState(42);

  const chosenLineage =
    candidateModels.find((l) => l.latest_version_id === selectedVersionId) ?? candidateModels[0] ?? null;
  const activeVersionId = chosenLineage?.latest_version_id ?? "";
  const activeFamily = chosenLineage
    ? inferBundleFamily(
        typeof chosenLineage.model.base === "string" ? "adapter" : "full",
        typeof chosenLineage.model.base === "string" ? chosenLineage.model.base : null,
        chosenLineage.model,
      )
    : "builder";

  const estimate = useRemoteEstimate(
    open && activeVersionId
      ? {
          family: activeFamily,
          kind: "infer",
          target_profile: profileId,
          model_version_id: activeVersionId,
          dataset_version: version.version_id,
          config: { batch_size: batchSize, seed },
        }
      : null,
    open && Boolean(activeVersionId),
  );

  return (
    <Drawer
      open={open}
      onOpenChange={onOpenChange}
      title="Predict remotely"
      heading={
        <h2 style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
          Predict remotely… <Badge>RUN-1.15</Badge>
        </h2>
      }
      width={540}
    >
      <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
        <span className="note2">
          Source version <span className="mono">{version.version_id}</span> ({version.row_count.toLocaleString()} rows).
          Export a standalone <span className="mono">kind=&quot;infer&quot;</span> bundle for Kaggle/Colab and import predictions back as an immutable <span className="mono">remote_infer</span> dataset version.
        </span>

        {candidateModels.length === 0 ? (
          <div className="callout warn" role="status">
            <Icon name="alert" />
            <span>
              No trained PyTorch model or adapter with weights on disk is available yet. Train or
              import a model on <Link to="/models">Models</Link> first.
            </span>
          </div>
        ) : (
          <>
            <div className="field">
              <label htmlFor="pr-model">Model or adapter version</label>
              <select
                id="pr-model"
                className="select"
                value={activeVersionId}
                onChange={(e) => {
                  setSelectedVersionId(e.target.value);
                }}
              >
                {candidateModels.map((l) => (
                  <option key={l.latest_version_id} value={l.latest_version_id}>
                    {l.name} · {l.latest_version_id} ({l.task})
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="pr-profile">Remote GPU profile</label>
              <select
                id="pr-profile"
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
                    {p.display} · cap {gb(p.safe_cap_mb)} GB
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="pr-pack">Data transfer</label>
              <select
                id="pr-pack"
                className="select"
                value={packId}
                onChange={(e) => {
                  setPackId(e.target.value);
                }}
              >
                <option value="">Inline in bundle zip (≤ 250 MB)</option>
                {(packs.data?.items ?? [])
                  .filter((p) => p.downloadable)
                  .map((p) => (
                    <option key={p.id} value={p.id}>
                      Reuse Data Pack {p.id} ({bytes(p.pack_bytes)} · SHA-256 verified)
                    </option>
                  ))}
              </select>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "var(--sp-2)" }}>
              <div className="field">
                <label htmlFor="pr-bs">Batch size</label>
                <input
                  id="pr-bs"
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
                <label htmlFor="pr-seed">Seed (NFR-4)</label>
                <input
                  id="pr-seed"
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
                    Est. inference VRAM: {gb(estimate.data.vram_mb)} GB /{" "}
                    {gb(estimate.data.safe_cap_mb)} GB ({estimate.data.profile_display}).
                  </b>{" "}
                  {estimate.data.fits_remote
                    ? "On import, Stratal runs a 16-row local spot-check where the model fits and commits an immutable remote_infer dataset version."
                    : estimate.data.incompatibility_reason ?? estimate.data.suggestions.join(" · ")}
                </span>
              </div>
            ) : null}

            {exportBundle.isError ? (
              <ErrorState error={exportBundle.error} title="Inference bundle export refused" />
            ) : null}

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "var(--sp-2)", flexWrap: "wrap" }}>
              <Button
                size="sm"
                disabled={exportPack.isPending}
                onClick={() => {
                  exportPack.mutate(
                    { kind: "data", dataset_version_id: version.version_id },
                    {
                      onSuccess: (job) => {
                        onOpenChange(false);
                        void navigate(`/jobs/${job.id}`);
                      },
                    },
                  );
                }}
              >
                <Icon name="package" />
                Export data pack first…
              </Button>
              <div style={{ display: "flex", gap: "var(--sp-2)" }}>
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    onOpenChange(false);
                  }}
                >
                  Cancel
                </Button>
                <Button
                  size="sm"
                  variant="primary"
                  disabled={
                    !activeVersionId ||
                    exportBundle.isPending ||
                    (estimate.data !== undefined && !estimate.data.fits_remote)
                  }
                  onClick={() => {
                    exportBundle.mutate(
                      {
                        dataset_version: version.version_id,
                        kind: "infer",
                        family: activeFamily,
                        target_profile: profileId,
                        model_version_id: activeVersionId,
                        data_pack_id: packId || null,
                        config: { batch_size: batchSize, seed },
                      },
                      {
                        onSuccess: (job) => {
                          onOpenChange(false);
                          void navigate(`/jobs/${job.id}`);
                        },
                      },
                    );
                  }}
                >
                  <Icon name="download" />
                  Export inference bundle…
                </Button>
              </div>
            </div>
          </>
        )}
      </div>
    </Drawer>
  );
}
