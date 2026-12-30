// SCR-11 Add external model drawer (REG-1.6, ADR-0034; G2 mockup M20-adapters-external_v1 Frame A):
// 3 tabs: (1) Local folder (.\local-models\), (2) Browse PC folder / files (webkitdirectory + multi-file
// preflight & streamed upload), and (3) Hugging Face online (metadata-only propose + approve).
import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { useNavigate } from "react-router";

import {
  commitBrowserUpload,
  type LocalModelFolder,
  type ModelProposalView,
  preflightBrowserUpload,
  uploadBrowserFile,
  useApproveProposal,
  useImportLocalFolder,
  useLocalFolders,
  useProposeModel,
  useScanLocalFolder,
} from "../../api/externalModels";
import { purgeKeys } from "../../api/purge";
import { Drawer } from "../../components/Drawer";
import { copy, EmptyState, ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { bytes } from "../../lib/format";

type Tab = "local_folder" | "browse_pc" | "huggingface";

function relativeName(file: File): string {
  const withRel = file as File & { webkitRelativePath?: string };
  const raw = withRel.webkitRelativePath && withRel.webkitRelativePath.trim() ? withRel.webkitRelativePath : file.name;
  const parts = raw.replace(/\\/g, "/").split("/").filter(Boolean);
  return parts.length > 1 ? parts.slice(1).join("/") : parts[0] ?? file.name;
}

async function readHeadB64(file: File): Promise<string | null> {
  const lower = file.name.toLowerCase();
  if (!lower.endsWith(".safetensors") && !lower.endsWith(".gguf")) return null;
  const slice = await file.slice(0, 65536).arrayBuffer();
  const arr = new Uint8Array(slice);
  let bin = "";
  for (let i = 0; i < arr.length; i += 0x8000) {
    bin += String.fromCharCode(...arr.subarray(i, i + 0x8000));
  }
  return btoa(bin);
}

function ProposalSummaryCard({
  proposal,
  actionLabel,
  actionPending,
  onAction,
  onInspectRemote,
}: {
  proposal: ModelProposalView;
  actionLabel: string;
  actionPending: boolean;
  onAction: () => void;
  onInspectRemote?: () => void;
}) {
  const vram = proposal.vram_estimate;
  const pipelineClass =
    typeof proposal.config_summary.pipeline_class === "string"
      ? proposal.config_summary.pipeline_class
      : null;
  const libraryName =
    typeof proposal.config_summary.library_name === "string"
      ? proposal.config_summary.library_name
      : null;
  const pipelineTag =
    typeof proposal.config_summary.pipeline_tag === "string"
      ? proposal.config_summary.pipeline_tag
      : null;
  const components = Array.isArray(proposal.config_summary.components)
    ? (proposal.config_summary.components as string[])
    : [];

  return (
    <div className="card" style={{ padding: "var(--sp-3)", display: "flex", flexDirection: "column", gap: "var(--sp-2)" }}>
      <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", flexWrap: "wrap" }}>
        <b>{proposal.display}</b>
        {proposal.role ? <Badge>{proposal.role}</Badge> : null}
        {proposal.family ? <Badge>{proposal.family}</Badge> : null}
        {!proposal.family && pipelineClass ? <Badge>{pipelineClass}</Badge> : null}
        {!proposal.family && !pipelineClass && proposal.model_type ? (
          <Badge>{proposal.model_type}</Badge>
        ) : null}
        {proposal.approved_for_catalog ? (
          <Badge tone="ok">Verified safe</Badge>
        ) : (
          <Badge tone="warn">Inspect only · cannot download</Badge>
        )}
      </div>
      <div className="kv">
        <span>Slug</span><span className="mono">{proposal.name}</span>
        {proposal.revision ? <><span>Revision</span><span className="mono">{proposal.revision.slice(0, 12)}</span></> : null}
        <span>Licence</span><span>{proposal.licence}</span>
        {libraryName || pipelineTag ? (
          <>
            <span>Hub type</span>
            <span className="mono">
              {[libraryName, pipelineTag].filter(Boolean).join(" · ")}
            </span>
          </>
        ) : null}
        {components.length > 0 ? (
          <>
            <span>Components</span>
            <span className="mono">{components.join(", ")}</span>
          </>
        ) : null}
        <span>Safe files</span>
        <span className="mono">
          {bytes(proposal.weights_bytes)} weights · {String(proposal.included_files.length)} files
        </span>
        {vram ? (
          <>
            <span>Est. LoRA VRAM</span>
            <span className="mono">
              {Math.round(vram.vram_mb)} MiB{" "}
              {vram.fits_nfr1 ? <Badge tone="ok">fits 5.1 GB</Badge> : <Badge tone="err">over 5.1 GB</Badge>}
            </span>
          </>
        ) : null}
      </div>
      {proposal.refused_files.length > 0 ? (
        <div className="callout warn">
          <Icon name="alert" />
          <span>
            Excluded {String(proposal.refused_files.length)} unsafe/extra file(s):{" "}
            <span className="mono">{proposal.refused_files.slice(0, 3).map((r) => r.path).join(", ")}</span>
          </span>
        </div>
      ) : null}
      {proposal.issues.map((issue) => (
        <div key={`${issue.code}:${issue.detail}`} className="callout warn" role="status">
          <Icon name="info" />
          <span>
            <b className="mono">{issue.code}</b>: {issue.detail} {issue.suggested_action}
          </span>
        </div>
      ))}
      {vram && vram.suggestions.length > 0 ? (
        <div className="callout warn">
          <Icon name="alert" />
          <span>{vram.suggestions.join(" · ")}</span>
        </div>
      ) : null}
      <div style={{ display: "flex", gap: "var(--sp-2)", alignItems: "center", flexWrap: "wrap" }}>
        {proposal.approved_for_catalog ? (
          <Button
            size="sm"
            variant="primary"
            disabled={actionPending}
            onClick={onAction}
          >
            {actionLabel}
          </Button>
        ) : null}
        {onInspectRemote && !proposal.gated ? (
          <Button
            size="sm"
            variant={proposal.approved_for_catalog ? "ghost" : "primary"}
            onClick={onInspectRemote}
          >
            Inspect architecture &amp; diagram →
          </Button>
        ) : null}
        {!proposal.approved_for_catalog ? (
          <span className="note2">
            Download &amp; registration are disabled for this repository — headers &amp; architecture preview only.
          </span>
        ) : null}
      </div>
    </div>
  );
}

export function AddExternalModelDrawer({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [tab, setTab] = useState<Tab>("local_folder");
  const [success, setSuccess] = useState<ModelProposalView | null>(null);

  // Tab 1: Local drop folder
  const folders = useLocalFolders(open && tab === "local_folder");
  const scanLocal = useScanLocalFolder();
  const importLocal = useImportLocalFolder();
  const [selectedFolder, setSelectedFolder] = useState<LocalModelFolder | null>(null);
  const [scannedLocal, setScannedLocal] = useState<ModelProposalView | null>(null);
  const [importingKey, setImportingKey] = useState<string | null>(null);

  // Tab 2: Browse PC folder / files
  const folderInputRef = useRef<HTMLInputElement>(null);
  const filesInputRef = useRef<HTMLInputElement>(null);
  const [pickedFiles, setPickedFiles] = useState<File[]>([]);
  const [customName, setCustomName] = useState("");
  const [uploadState, setUploadState] = useState<{
    busy: boolean;
    done: number;
    total: number;
    currentFile: string;
    error: unknown;
    refused: ModelProposalView | null;
  }>({ busy: false, done: 0, total: 0, currentFile: "", error: null, refused: null });

  // Tab 3: Hugging Face online
  const [repoId, setRepoId] = useState("");
  const [revision, setRevision] = useState("");
  const [hfName, setHfName] = useState("");
  const [preview, setPreview] = useState<ModelProposalView | null>(null);
  const propose = useProposeModel();
  const approve = useApproveProposal();

  function handleScanFolder(folder: LocalModelFolder) {
    setSuccess(null);
    setSelectedFolder(folder);
    setScannedLocal(null);
    scanLocal.mutate(
      { source_root: folder.source_root, rel_path: folder.rel_path },
      { onSuccess: (data) => { setScannedLocal(data); } },
    );
  }

  function handleImportFolder(folder: LocalModelFolder) {
    const key = `${folder.source_root}:${folder.rel_path}`;
    setSuccess(null);
    setImportingKey(key);
    importLocal.mutate(
      { source_root: folder.source_root, rel_path: folder.rel_path },
      {
        onSuccess: (created) => {
          setSuccess(created);
          setScannedLocal(null);
          setSelectedFolder(null);
          setImportingKey(null);
        },
        onError: () => {
          setImportingKey(null);
        },
      },
    );
  }

  function handleFilesSelected(list: FileList | null) {
    if (!list || list.length === 0) return;
    const arr = Array.from(list);
    setPickedFiles(arr);
    setSuccess(null);
    setUploadState({ busy: false, done: 0, total: arr.length, currentFile: "", error: null, refused: null });
    const first = arr[0];
    if (first?.webkitRelativePath && first.webkitRelativePath.includes("/")) {
      const top = first.webkitRelativePath.split("/")[0] ?? "";
      if (top && !customName) setCustomName(top.toLowerCase().replace(/[^a-z0-9._-]+/g, "-"));
    }
  }

  async function runBrowserUpload() {
    if (pickedFiles.length === 0) return;
    setSuccess(null);
    setUploadState({
      busy: true,
      done: 0,
      total: pickedFiles.length,
      currentFile: "Preflight security check…",
      error: null,
      refused: null,
    });
    try {
      const manifest = await Promise.all(
        pickedFiles.map(async (f) => ({
          path: relativeName(f),
          size: f.size,
          head_b64: await readHeadB64(f),
        })),
      );
      let configJson: Record<string, unknown> | null = null;
      let licenseText: string | null = null;
      let readmeText: string | null = null;
      for (const f of pickedFiles) {
        const rel = relativeName(f).toLowerCase();
        if (rel === "config.json" && f.size <= 10 * 1024 * 1024) {
          try {
            configJson = JSON.parse(await f.text()) as Record<string, unknown>;
          } catch {
            configJson = null;
          }
        } else if ((rel === "license" || rel === "license.md" || rel === "license.txt") && f.size <= 100_000) {
          licenseText = await f.text();
        } else if (rel === "readme.md" && f.size <= 200_000) {
          readmeText = await f.text();
        }
      }
      const folderName = customName.trim() || pickedFiles[0]?.name.replace(/\.[^.]+$/, "") || "local-model";
      const pre = await preflightBrowserUpload({
        folder_name: folderName,
        files: manifest,
        config_json: configJson,
        license_text: licenseText,
        readme_text: readmeText,
        name: customName.trim() || undefined,
      });
      if (!pre.approved_for_catalog || !pre.session_id) {
        setUploadState({
          busy: false,
          done: 0,
          total: pickedFiles.length,
          currentFile: "",
          error: null,
          refused: pre,
        });
        return;
      }
      const allowed = new Set(pre.included_files.map((i) => i.path));
      const toSend = pickedFiles.filter((f) => allowed.has(relativeName(f)));
      for (let i = 0; i < toSend.length; i += 1) {
        const f = toSend[i];
        if (!f) continue;
        const rel = relativeName(f);
        setUploadState({ busy: true, done: i, total: toSend.length, currentFile: rel, error: null, refused: null });
        await uploadBrowserFile(pre.session_id, rel, f);
      }
      setUploadState({
        busy: true,
        done: toSend.length,
        total: toSend.length,
        currentFile: "Verifying SHA-256 hashes & registering…",
        error: null,
        refused: null,
      });
      const registered = await commitBrowserUpload(pre.session_id);
      setSuccess(registered);
      setPickedFiles([]);
      setUploadState({
        busy: false,
        done: toSend.length,
        total: toSend.length,
        currentFile: "",
        error: null,
        refused: null,
      });
      void queryClient.invalidateQueries({ queryKey: purgeKeys.pretrained });
      void queryClient.invalidateQueries({ queryKey: ["fine-tune-bases"] });
    } catch (err) {
      setUploadState((prev) => ({ ...prev, busy: false, error: err }));
    }
  }

  function handlePropose() {
    if (!repoId.trim()) return;
    setPreview(null);
    setSuccess(null);
    propose.mutate(
      {
        repo_id: repoId.trim(),
        revision: revision.trim() || undefined,
        name: hfName.trim() || undefined,
      },
      { onSuccess: (data) => { setPreview(data); } },
    );
  }

  function handleApprove() {
    if (!preview) return;
    approve.mutate(
      { repo_id: preview.repo_id, revision: preview.revision, name: preview.name, role: preview.role || undefined },
      {
        onSuccess: (created) => {
          setSuccess(created);
          setPreview(null);
        },
      },
    );
  }

  const totalPickedBytes = pickedFiles.reduce((acc, f) => acc + f.size, 0);

  return (
    <Drawer
      open={open}
      onOpenChange={onOpenChange}
      title="Add external model"
      heading={
        <h2 style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
          Add external model
          <Badge>REG-1.6</Badge>
        </h2>
      }
      width={620}
    >
      <div className="scr11 in-dialog" style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
        <p className="note2">
          Import models already on your PC or propose a Hugging Face repository. Only safe
          <span className="mono"> .safetensors</span> and <span className="mono">.gguf</span> weights
          without <span className="mono">trust_remote_code</span> are accepted (NFR-8).
        </p>

        <div className="group-btns" role="tablist" aria-label="Import source">
          <Button
            size="sm"
            role="tab"
            aria-selected={tab === "local_folder"}
            aria-pressed={tab === "local_folder"}
            onClick={() => { setTab("local_folder"); setSuccess(null); }}
          >
            Local folder (.\local-models\)
          </Button>
          <Button
            size="sm"
            role="tab"
            aria-selected={tab === "browse_pc"}
            aria-pressed={tab === "browse_pc"}
            onClick={() => { setTab("browse_pc"); setSuccess(null); }}
          >
            Browse PC folder / files
          </Button>
          <Button
            size="sm"
            role="tab"
            aria-selected={tab === "huggingface"}
            aria-pressed={tab === "huggingface"}
            onClick={() => { setTab("huggingface"); setSuccess(null); }}
          >
            Hugging Face online
          </Button>
        </div>

        {success ? (
          <div className="callout ok" role="status">
            <Icon name="check" />
            <span>
              <b>{success.display}</b> (<span className="mono">{success.imported_name ?? success.name}</span> · {success.role} · {success.family || "model"}) registered and ready.
              {success.source_kind === "huggingface" && success.pull_command ? (
                <>
                  {" "}Pull weights with{" "}
                  <button
                    type="button"
                    className="btn sm ghost"
                    onClick={() => void copy(success.pull_command)}
                  >
                    <Icon name="copy" /> Copy pull command
                  </button>
                </>
              ) : (
                " Ready for fine-tuning, inference, and serving immediately."
              )}
            </span>
          </div>
        ) : null}

        {tab === "local_folder" ? (
          <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
              <span className="note2">
                Drop a downloaded model folder into{" "}
                <span className="mono">{folders.data?.local_models_dir_shown ?? ".\\local-models\\"}</span>{" "}
                (or <span className="mono">{folders.data?.inspect_dir_shown ?? ".\\inspect\\"}</span>) on your PC.
              </span>
              <span className="spacer" />
              <Button size="sm" variant="ghost" onClick={() => void folders.refetch()}>
                <Icon name="refresh" /> Scan
              </Button>
            </div>
            {folders.isPending ? (
              <Skeleton width={520} height={80} />
            ) : folders.isError ? (
              <ErrorState error={folders.error} title="Could not scan local model folders" onRetry={() => void folders.refetch()} />
            ) : folders.data.items.length === 0 ? (
              <EmptyState icon="package" title="No model folders found">
                Copy a folder containing <span className="mono">config.json</span> + <span className="mono">.safetensors</span> or a <span className="mono">.gguf</span> file into <span className="mono">.\local-models\</span>, then click Scan.
              </EmptyState>
            ) : (
              <div className="table-wrap">
                <table className="t dense">
                  <thead>
                    <tr>
                      <th>Folder / file</th>
                      <th>Detected</th>
                      <th className="r">Size</th>
                      <th className="r">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {folders.data.items.map((f) => {
                      const key = `${f.source_root}:${f.rel_path}`;
                      const busy = importingKey === key;
                      return (
                        <tr key={key}>
                          <td>
                            <b className="mono">{f.name}</b>
                            <div className="note2">{f.source_root} · {String(f.files)} files</div>
                          </td>
                          <td>
                            <div style={{ display: "flex", gap: "var(--sp-1)", flexWrap: "wrap" }}>
                              {f.has_safetensors ? <Badge tone="ok">safetensors</Badge> : null}
                              {f.has_gguf ? <Badge tone="ok">gguf</Badge> : null}
                              {f.has_config ? <Badge>config.json</Badge> : null}
                              {!f.has_safetensors && !f.has_gguf ? <Badge tone="err">no safe weights</Badge> : null}
                            </div>
                          </td>
                          <td className="r mono">{bytes(f.total_bytes)}</td>
                          <td className="r">
                            <div style={{ display: "flex", gap: "var(--sp-1)", justifyContent: "flex-end" }}>
                              <Button
                                size="sm"
                                variant="ghost"
                                disabled={scanLocal.isPending}
                                onClick={() => { handleScanFolder(f); }}
                              >
                                Inspect
                              </Button>
                              <Button
                                size="sm"
                                variant="primary"
                                disabled={(!f.has_safetensors && !f.has_gguf) || busy || importLocal.isPending}
                                onClick={() => { handleImportFolder(f); }}
                              >
                                {busy ? "Importing…" : "Import & ready"}
                              </Button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            {scanLocal.isError ? <ErrorState error={scanLocal.error} title="Scan failed" /> : null}
            {importLocal.isError ? <ErrorState error={importLocal.error} title="Import failed" /> : null}
            {scannedLocal && selectedFolder ? (
              <ProposalSummaryCard
                proposal={scannedLocal}
                actionLabel={importLocal.isPending ? "Importing…" : "Approve & import into Stratal"}
                actionPending={importLocal.isPending}
                onAction={() => { handleImportFolder(selectedFolder); }}
              />
            ) : null}
          </div>
        ) : null}

        {tab === "browse_pc" ? (
          <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
            <div style={{ display: "flex", gap: "var(--sp-2)", flexWrap: "wrap" }}>
              <Button
                size="sm"
                variant="primary"
                disabled={uploadState.busy}
                onClick={() => folderInputRef.current?.click()}
              >
                <Icon name="package" /> Pick model folder from PC…
              </Button>
              <Button
                size="sm"
                disabled={uploadState.busy}
                onClick={() => filesInputRef.current?.click()}
              >
                <Icon name="plus" /> Pick individual files (.safetensors / .gguf)…
              </Button>
              <input
                ref={folderInputRef}
                type="file"
                className="sr-only"
                multiple
                // @ts-expect-error webkitdirectory is supported by Chromium/Edge/Firefox for folder picking
                webkitdirectory=""
                onChange={(e) => { handleFilesSelected(e.target.files); }}
              />
              <input
                ref={filesInputRef}
                type="file"
                className="sr-only"
                multiple
                accept=".safetensors,.gguf,.json,.txt,.model,.spm,.md"
                onChange={(e) => { handleFilesSelected(e.target.files); }}
              />
            </div>

            <div className="field">
              <label htmlFor="ext-upload-name">Model slug (optional)</label>
              <input
                id="ext-upload-name"
                className="input mono"
                placeholder="auto-detected from folder name"
                value={customName}
                disabled={uploadState.busy}
                onChange={(e) => { setCustomName(e.target.value); }}
              />
            </div>

            {pickedFiles.length > 0 ? (
              <div className="callout info">
                <Icon name="info" />
                <span>
                  Selected <b>{String(pickedFiles.length)} files</b> ({bytes(totalPickedBytes)}).
                  Preflight validates headers before streaming approved files in 1 MiB chunks.
                </span>
              </div>
            ) : (
              <p className="note2">
                Select a downloaded Hugging Face folder or standalone <span className="mono">.gguf</span> weight file.
                Pickle files (<span className="mono">.bin</span>, <span className="mono">.pt</span>, <span className="mono">.pkl</span>) are refused before transfer.
              </p>
            )}

            {uploadState.busy ? (
              <div className="callout info" role="status">
                <span className="k-spin" aria-hidden="true" />
                <span>
                  Uploading {String(uploadState.done)} / {String(uploadState.total)} ·{" "}
                  <span className="mono">{uploadState.currentFile}</span>
                </span>
              </div>
            ) : null}

            {uploadState.error ? (
              <ErrorState error={uploadState.error} title="Browser upload refused" />
            ) : null}

            {uploadState.refused ? (
              <ProposalSummaryCard
                proposal={uploadState.refused}
                actionLabel="Refused"
                actionPending={false}
                onAction={() => { /* refused */ }}
              />
            ) : null}

            <div style={{ display: "flex", gap: "var(--sp-2)" }}>
              <Button
                size="sm"
                variant="primary"
                disabled={pickedFiles.length === 0 || uploadState.busy}
                onClick={() => { void runBrowserUpload(); }}
              >
                Upload & configure model
              </Button>
              {pickedFiles.length > 0 && !uploadState.busy ? (
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    setPickedFiles([]);
                    setUploadState({ busy: false, done: 0, total: 0, currentFile: "", error: null, refused: null });
                  }}
                >
                  Clear
                </Button>
              ) : null}
            </div>
          </div>
        ) : null}

        {tab === "huggingface" ? (
          <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
            <div className="field">
              <label htmlFor="hf-repo-id">Hugging Face repository ID</label>
              <input
                id="hf-repo-id"
                className="input mono"
                placeholder="e.g. distilbert/distilbert-base-uncased or google/vit-base-patch16-224"
                value={repoId}
                onChange={(e) => { setRepoId(e.target.value); }}
              />
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "var(--sp-2)" }}>
              <div className="field">
                <label htmlFor="hf-rev">Commit / branch (optional)</label>
                <input
                  id="hf-rev"
                  className="input mono"
                  placeholder="main"
                  value={revision}
                  onChange={(e) => { setRevision(e.target.value); }}
                />
              </div>
              <div className="field">
                <label htmlFor="hf-name">Local slug (optional)</label>
                <input
                  id="hf-name"
                  className="input mono"
                  placeholder="auto from repo"
                  value={hfName}
                  onChange={(e) => { setHfName(e.target.value); }}
                />
              </div>
            </div>
            <div>
              <Button
                size="sm"
                variant="primary"
                disabled={!repoId.trim() || propose.isPending}
                onClick={handlePropose}
              >
                {propose.isPending ? "Inspecting metadata…" : "Inspect metadata (no download)"}
              </Button>
            </div>
            {propose.isError ? <ErrorState error={propose.error} title="Proposal refused" /> : null}
            {approve.isError ? <ErrorState error={approve.error} title="Approval failed" /> : null}

            {preview ? (
              <ProposalSummaryCard
                proposal={preview}
                actionLabel={approve.isPending ? "Approving…" : "Approve & add to allow-list"}
                actionPending={approve.isPending}
                onAction={handleApprove}
                onInspectRemote={() => {
                  onOpenChange(false);
                  const qs = preview.revision ? `?revision=${encodeURIComponent(preview.revision)}` : "";
                  void navigate(`/models/inspect/hf/${preview.repo_id}${qs}`);
                }}
              />
            ) : null}
          </div>
        ) : null}
      </div>
    </Drawer>
  );
}
