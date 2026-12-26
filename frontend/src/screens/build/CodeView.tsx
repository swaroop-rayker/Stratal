// Read-only PyTorch code view & safe JSON spec import/export (SCR-08freeform_v1 frame F, BUILD-2.10).
import { useState } from "react";

import { type Optimizer, useImportSpec, useSpecCode } from "../../api/builder";
import { Modal } from "../../components/Modal";
import { ErrorState } from "../../components/states";
import { Button, Icon, Skeleton } from "../../components/ui";
import { type GraphV2, normalizeGraphV2 } from "../../lib/graph_v2";

export function CodeView({
  version,
  graph,
  optimizer,
  onImported,
}: {
  version: string | null;
  graph: GraphV2;
  optimizer: Optimizer;
  onImported: (spec: GraphV2) => void;
}) {
  const code = useSpecCode(version, graph, optimizer, true);
  const [copied, setCopied] = useState(false);
  const [importOpen, setImportOpen] = useState(false);

  function copyPython() {
    if (!code.data) return;
    if ("clipboard" in navigator) void navigator.clipboard.writeText(code.data.python);
    setCopied(true);
    window.setTimeout(() => { setCopied(false); }, 1500);
  }

  function exportJson() {
    if (!code.data) return;
    const blob = new Blob([code.data.spec_json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${graph.label || "model"}.spec.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)", flex: 1, minHeight: 0, padding: "var(--sp-3)" }}>
      <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", flexWrap: "wrap" }}>
        <span style={{ fontSize: "var(--fs-12)", color: "var(--text-secondary)" }}>
          Generated PyTorch is read-only; imported JSON specs are validated, never executed.
        </span>
        <span className="spacer" />
        <Button size="sm" disabled={!code.data} onClick={copyPython}>
          <Icon name="copy" />
          {copied ? "Copied" : "Copy"}
        </Button>
        <Button size="sm" disabled={!code.data} onClick={exportJson}>
          <Icon name="download" />
          Export spec…
        </Button>
        <Button size="sm" onClick={() => { setImportOpen(true); }}>
          <Icon name="upload" />
          Import spec…
        </Button>
      </div>
      {code.isError ? (
        <ErrorState error={code.error} title="Code could not be generated" onRetry={() => { void code.refetch(); }} />
      ) : !code.data ? (
        <div aria-busy="true" style={{ display: "flex", flexDirection: "column", gap: "var(--sp-2)" }}>
          <Skeleton width={320} height={14} />
          <Skeleton width={460} height={14} />
          <Skeleton width={240} height={14} />
        </div>
      ) : (
        <div className="ff-two">
          <section className="panel" aria-label="PyTorch code">
            <header>
              PyTorch
              <span className="spacer" />
              <span className="sub">what the run compiles · {code.data.structure_hash.slice(0, 8)}</span>
            </header>
            <pre className="ff-code">{code.data.python}</pre>
          </section>
          <section className="panel" aria-label="Spec JSON">
            <header>
              Spec (JSON)
              <span className="spacer" />
              <span className="sub">validated on import, never executed</span>
            </header>
            <pre className="ff-code">{code.data.spec_json}</pre>
          </section>
        </div>
      )}
      <ImportSpecModal
        open={importOpen}
        version={version}
        optimizer={optimizer}
        onClose={() => { setImportOpen(false); }}
        onImported={(spec) => {
          onImported(spec);
          setImportOpen(false);
        }}
      />
    </div>
  );
}

export function ImportSpecModal({
  open,
  version,
  optimizer,
  onClose,
  onImported,
}: {
  open: boolean;
  version: string | null;
  optimizer: Optimizer;
  onClose: () => void;
  onImported: (spec: GraphV2) => void;
}) {
  const imp = useImportSpec();
  const [raw, setRaw] = useState("");
  const errDetail =
    imp.error && "problem" in imp.error ? (imp.error as { problem: { detail: string } }).problem.detail : null;

  function submit() {
    imp.mutate(
      { raw, dataset_version: version, optimizer },
      {
        onSuccess: (res) => {
          if (res.spec.spec_version === 2) {
            onImported(normalizeGraphV2(res.spec));
          } else {
            // Wrap v1 imported spec into v2 if user imports a v1 file into free-form mode
            const v1 = res.spec;
            onImported(
              normalizeGraphV2({
                spec_version: 2,
                label: v1.label,
                inputs: { input: { kind: "image", source: "input" } },
                blocks: {},
                nodes: v1.nodes.map((n) => ({ id: n.id, layer: n.layer })),
                edges: v1.edges
                  .filter(([, dst]) => dst !== "output")
                  .map(([src, dst]) => ({ src, src_port: "out", dst, dst_port: "in" })),
                outputs: {
                  output: {
                    source: v1.edges.find(([, dst]) => dst === "output")?.[0] ?? v1.nodes[v1.nodes.length - 1]?.id ?? "input",
                    source_port: "out",
                    loss: "cross_entropy",
                    target: "label",
                    weight: 1.0,
                    metric: "accuracy",
                  },
                },
              }),
            );
          }
        },
      },
    );
  }

  return (
    <Modal
      open={open}
      onOpenChange={(o) => { if (!o) { imp.reset(); onClose(); } }}
      title="Import model spec (JSON)"
      width={560}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={!raw.trim() || imp.isPending} onClick={submit}>
            Validate &amp; import
          </Button>
        </>
      }
    >
      <p style={{ marginTop: 0, fontSize: "var(--fs-12)", color: "var(--text-secondary)" }}>
        Paste an exported Stratal JSON spec below. Python code is rejected and never executed.
      </p>
      {errDetail ? (
        <div className="callout err" role="alert" style={{ marginBottom: "var(--sp-2)" }}>
          <Icon name="alert" />
          <span>{errDetail}</span>
        </div>
      ) : null}
      <textarea
        className="ff-textarea"
        aria-label="JSON spec to import"
        placeholder='{"spec_version": 2, "label": "my_model", ...}'
        value={raw}
        onChange={(e) => { setRaw(e.target.value); }}
      />
    </Modal>
  );
}
