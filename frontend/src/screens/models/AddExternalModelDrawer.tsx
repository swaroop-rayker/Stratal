// SCR-11 Add external model drawer (REG-1.6, ADR-0034; G2 mockup M20-adapters-external_v1 Frame A):
// 3 tabs: (1) Local folder (.\local-models\), (2) Browse PC folder / files (webkitdirectory + multi-file
// streamed upload), and (3) Hugging Face online (metadata-only propose + approve).
import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";

import {
  commitBrowserUpload,
  type ExternalModelSummary,
  initBrowserUpload,
  type LocalModelFolder,
  type ProposalPreview,
  uploadBrowserFile,
  useApproveProposal,
  useImportLocalFolder,
  useLocalFolders,
  useProposeModel,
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

export function AddExternalModelDrawer({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const queryClient = useQueryClient();
  const [tab, setTab] = useState<Tab>("local_folder");
  const [success, setSuccess] = useState<ExternalModelSummary | null>(null);

  // Tab 1: Local drop folder
  const folders = useLocalFolders(open && tab === "local_folder");
  const importLocal = useImportLocalFolder();
  const [importingFolder, setImportingFolder] = useState<string | null>(null);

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
  }>({ busy: false, done: 0, total: 0, currentFile: "", error: null });

  // Tab 3: Hugging Face online
  const [repoId, setRepoId] = useState("");
  const [revision, setRevision] = useState("");
  const [hfName, setHfName] = useState("");
  const [preview, setPreview] = useState<ProposalPreview | null>(null);
  const propose = useProposeModel();
  const approve = useApproveProposal();

  function handleImportFolder(folder: LocalModelFolder) {
    setSuccess(null);
    setImportingFolder(folder.folder_name);
    importLocal.mutate(
      { folder_name: folder.folder_name, root: folder.root },
      {
        onSuccess: (created) => {
          setSuccess(created);
          setImportingFolder(null);
        },
        onError: () => {
          setImportingFolder(null);
        },
      },
    );
  }

  function handleFilesSelected(list: FileList | null) {
    if (!list || list.length === 0) return;
    const arr = Array.from(list);
    setPickedFiles(arr);
    setSuccess(null);
    setUploadState({ busy: false, done: 0, total: arr.length, currentFile: "", error: null });
    const first = arr[0];
    if (first?.webkitRelativePath && first.webkitRelativePath.includes("/")) {
      const top = first.webkitRelativePath.split("/")[0] ?? "";
      if (top && !customName) setCustomName(top.toLowerCase().replace(/[^a-z0-9._-]+/g, "-"));
    }
  }

  async function runBrowserUpload() {
    if (pickedFiles.length === 0) return;
    setSuccess(null);
    setUploadState({ busy: true, done: 0, total: pickedFiles.length, currentFile: "Preflight…", error: null });
    try {
      const manifest = pickedFiles.map((f) => ({ relpath: relativeName(f), size: f.size }));
      let configJson: Record<string, unknown> | null = null;
      const cfgFile = pickedFiles.find((f) => relativeName(f).toLowerCase() === "config.json");
      if (cfgFile) {
        try {
          configJson = JSON.parse(await cfgFile.text()) as Record<string, unknown>;
        } catch {
          configJson = null;
        }
      }
      const init = await initBrowserUpload({
        name: customName.trim() || undefined,
        files: manifest,
        config_json: configJson,
      });
      for (let i = 0; i < pickedFiles.length; i += 1) {
        const f = pickedFiles[i];
        if (!f) continue;
        const rel = relativeName(f);
        setUploadState({ busy: true, done: i, total: pickedFiles.length, currentFile: rel, error: null });
        await uploadBrowserFile(init.session_id, rel, f);
      }
      setUploadState({
        busy: true,
        done: pickedFiles.length,
        total: pickedFiles.length,
        currentFile: "Verifying hashes & registering…",
        error: null,
      });
      const registered = await commitBrowserUpload(init.session_id);
      setSuccess(registered);
      setPickedFiles([]);
      setUploadState({ busy: false, done: pickedFiles.length, total: pickedFiles.length, currentFile: "", error: null });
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
      { repo_id: preview.repo_id, revision: preview.revision, name: preview.name },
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
              <b>{success.display}</b> (<span className="mono">{success.name}</span> · {success.role} · {success.family || "model"}) registered and ready.
              {success.pull_command ? (
                <>
                  {" "}Pull weights with{" "}
                  <button
                    type="button"
                    className="btn sm ghost"
                    onClick={() => void copy(success.pull_command ?? "")}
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
                Drop a downloaded model folder into <span className="mono">.\local-models\</span> (or <span className="mono">.\inspect\</span>) on your PC.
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
                      <th>Folder</th>
                      <th>Detected</th>
                      <th className="r">Size</th>
                      <th className="r">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {folders.data.items.map((f) => {
                      const blocked = f.refusal_reason !== null;
                      const busy = importingFolder === f.folder_name;
                      return (
                        <tr key={`${f.root}:${f.folder_name}`}>
                          <td>
                            <b className="mono">{f.folder_name}</b>
                            <div className="note2">{f.root} · {f.licence}</div>
                            {blocked ? (
                              <div style={{ color: "var(--danger)", fontSize: "var(--fs-11)" }}>
                                {f.refusal_reason}
                              </div>
                            ) : null}
                          </td>
                          <td>
                            {f.role ? <Badge>{f.role}</Badge> : <Badge tone="err">unsupported</Badge>}
                            {f.family ? <div className="note2 mono">{f.family}</div> : null}
                          </td>
                          <td className="r mono">{bytes(f.total_bytes)}</td>
                          <td className="r">
                            <Button
                              size="sm"
                              variant="primary"
                              disabled={blocked || busy || importLocal.isPending}
                              onClick={() => { handleImportFolder(f); }}
                            >
                              {busy ? "Importing…" : "Import & ready"}
                            </Button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            {importLocal.isError ? <ErrorState error={importLocal.error} title="Import failed" /> : null}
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
                  Files stream directly into Stratal, are SHA-256 verified, and auto-configured.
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
                  onClick={() => { setPickedFiles([]); setUploadState({ busy: false, done: 0, total: 0, currentFile: "", error: null }); }}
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
              <div className="card" style={{ padding: "var(--sp-3)", display: "flex", flexDirection: "column", gap: "var(--sp-2)" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
                  <b>{preview.display}</b>
                  <Badge>{preview.role}</Badge>
                  <Badge>{preview.family}</Badge>
                </div>
                <div className="kv">
                  <span>Commit SHA</span><span className="mono">{preview.revision.slice(0, 12)}</span>
                  <span>Licence</span><span>{preview.licence}</span>
                  <span>Weights</span><span className="mono">{bytes(preview.weights_bytes)} ({String(preview.file_count)} verified files)</span>
                  <span>Est. LoRA VRAM</span>
                  <span className="mono">
                    {Math.round(preview.vram_estimate_mb)} MiB{" "}
                    {preview.fits_nfr1 ? <Badge tone="ok">fits 5.1 GB</Badge> : <Badge tone="err">over 5.1 GB</Badge>}
                  </span>
                </div>
                {preview.suggestions.length > 0 ? (
                  <div className="callout warn">
                    <Icon name="alert" />
                    <span>{preview.suggestions.join(" · ")}</span>
                  </div>
                ) : null}
                <div>
                  <Button
                    size="sm"
                    variant="primary"
                    disabled={approve.isPending}
                    onClick={handleApprove}
                  >
                    {approve.isPending ? "Approving…" : "Approve & add to allow-list"}
                  </Button>
                </div>
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    </Drawer>
  );
}
