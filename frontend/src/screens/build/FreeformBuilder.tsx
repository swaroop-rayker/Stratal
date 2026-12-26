// SCR-08 Free-form Builder (M16, mockup docs/design/screens/SCR-08freeform_v1.html, G2 approved 2026-12-23).
// Supports multi-input/multi-output v2 DAGs, named ports, 112-entry searchable 13-group palette
// (with Your blocks first), reusable blocks, one-click fixes, Canvas / List / Code views, Undo,
// and safe JSON import/export.
import { useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router";

import {
  type Optimizer,
  type Template,
  useApplyFix,
  useModelBlocks,
  useSaveTemplateV2,
  useSpecSchema,
  useTemplates,
  useValidateV2,
} from "../../api/builder";
import { useDatasets, useVersion, useVersions } from "../../api/queries";
import { Drawer } from "../../components/Drawer";
import { Modal } from "../../components/Modal";
import { ErrorState } from "../../components/states";
import { Badge, Button, Icon, Skeleton } from "../../components/ui";
import { count } from "../../lib/format";
import { saveDraft } from "../../lib/graph";
import {
  addBlockNodeV2,
  addLayerNodeV2,
  type BlockDefV2,
  type CatalogEntryV2,
  connectPortsV2,
  detachBlockV2,
  emptyGraphV2,
  type GraphFixV2,
  type GraphV2,
  loadDraftV2,
  type ModelBlockOut,
  normalizeGraphV2,
  removeNodeV2,
  saveDraftV2,
} from "../../lib/graph_v2";
import { BlockEditorModal } from "./BlockEditorModal";
import { CodeView, ImportSpecModal } from "./CodeView";
import { buildFreeformViews, FreeformCanvas } from "./FreeformCanvas";
import {
  defaultLayerV2,
  FreeformInspector,
  FreeformListView,
  FreeformPalette,
  FreeformProblemList,
  FreeformSummaryBar,
} from "./FreeformParts";

type ViewMode = "canvas" | "list" | "code";

export function FreeformBuilder({
  version,
  narrow,
  onOpenTemplates,
  onSwitchToClassic,
}: {
  version: string | null;
  narrow: boolean;
  onOpenTemplates?: () => void;
  onSwitchToClassic?: () => void;
}) {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const rawView = params.get("view");
  const view: ViewMode = rawView === "list" ? "list" : rawView === "code" ? "code" : "canvas";

  const schema = useSpecSchema();
  const catalog: CatalogEntryV2[] = useMemo(() => schema.data?.v2_catalog ?? [], [schema.data]);
  const v2Defs = schema.data?.v2_layers?.$defs;
  const blocksQuery = useModelBlocks();
  const blocks = useMemo(() => blocksQuery.data ?? [], [blocksQuery.data]);

  const [graph, setGraphState] = useState<GraphV2>(
    () => (version ? loadDraftV2(version) : null) ?? emptyGraphV2("custom_model"),
  );
  const [history, setHistory] = useState<GraphV2[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [optimizer, setOptimizer] = useState<Optimizer>("adam");
  const [dialog, setDialog] = useState<"save" | "import" | "load" | null>(null);
  const [editingBlock, setEditingBlock] = useState<{ block: ModelBlockOut | null; initialSpec?: BlockDefV2 | null } | null>(null);

  function setParam(name: string, value: string | null) {
    const next = new URLSearchParams(params);
    if (value) next.set(name, value);
    else next.delete(name);
    setParams(next, { replace: true });
  }

  function pushGraph(next: GraphV2) {
    setHistory((h) => [...h.slice(-24), graph]);
    setGraphState(next);
    if (version) saveDraftV2(version, next);
  }

  function undo() {
    const prev = history[history.length - 1];
    if (!prev) return;
    setHistory((h) => h.slice(0, -1));
    setGraphState(prev);
    if (version) saveDraftV2(version, prev);
  }

  const validation = useValidateV2(version, graph, optimizer, version !== null && graph.nodes.length > 0);
  const ends = validation.data?.dataset ?? null;
  const report = validation.data?.report ?? null;
  const applyFixMut = useApplyFix();

  const views = useMemo(() => buildFreeformViews(graph, catalog, report), [graph, catalog, report]);
  const problems = report?.problems ?? [];
  const trainProblems = report?.train_problems ?? [];
  const canContinue =
    report?.valid === true &&
    report.trainable &&
    version !== null &&
    graph.nodes.length > 0;

  function handleAddLayer(entry: CatalogEntryV2) {
    const layer = defaultLayerV2(v2Defs, entry.type);
    const defaultPort = entry.input_ports?.[0] ?? "in";
    const [next, id] = addLayerNodeV2(graph, selected && selected in graph.inputs ? selected : selected, layer as { type: string }, defaultPort);
    pushGraph(next);
    setSelected(id);
  }

  function handleAddBlock(block: ModelBlockOut) {
    const [next, id] = addBlockNodeV2(graph, selected, block);
    pushGraph(next);
    setSelected(id);
  }

  function handleRemove(id: string) {
    pushGraph(removeNodeV2(graph, id));
    if (selected === id) setSelected(null);
  }

  function handleApplyFix(fix: GraphFixV2) {
    applyFixMut.mutate(
      { graph, fix },
      {
        onSuccess: (fixed) => {
          pushGraph(normalizeGraphV2(fixed));
        },
      },
    );
  }

  function handleDetachBlock(nodeId: string) {
    const node = graph.nodes.find((n) => n.id === nodeId);
    if (!node?.block) return;
    const saved = blocks.find((b) => b.id === node.block?.block_id) ?? blocks.find((b) => b.name === node.block?.name);
    const bdef = saved?.spec ?? graph.blocks[node.block.name];
    if (!bdef) return;
    pushGraph(detachBlockV2(graph, nodeId, bdef));
  }

  function handleGroupAsBlock() {
    if (graph.nodes.length === 0) return;
    const targetNodes = selected ? graph.nodes.filter((n) => n.id === selected) : graph.nodes.slice(0, 2);
    if (targetNodes.length === 0) return;
    const ids = new Set(targetNodes.map((n) => n.id));
    const innerEdges = graph.edges.filter((e) => ids.has(e.src) && ids.has(e.dst));
    const first = targetNodes[0]?.id ?? "n1";
    const last = targetNodes[targetNodes.length - 1]?.id ?? first;
    const draftBlock: BlockDefV2 = {
      params: [],
      inputs: ["x"],
      outputs: ["y"],
      nodes: targetNodes,
      edges: [
        { src: "x", src_port: "out", dst: first, dst_port: "in" },
        ...innerEdges,
        { src: last, src_port: "out", dst: "y", dst_port: "in" },
      ],
    };
    setEditingBlock({ block: null, initialSpec: draftBlock });
  }

  function handleContinue() {
    if (!version) return;
    saveDraftV2(version, graph);
    // Also mirror into SCR-09's draft slot so RunScreen loads this v2 spec directly
    saveDraft(version, graph as unknown as Parameters<typeof saveDraft>[1]);
    void navigate(`/runs/new?version=${version}&kind=network`);
  }

  const blockCount = graph.nodes.filter((n) => Boolean(n.block)).length;
  const inputCount = Object.keys(graph.inputs).length;
  const outputCount = Object.keys(graph.outputs).length;

  const inspectorEl = (
    <FreeformInspector
      graph={graph}
      selectedId={selected}
      catalog={catalog}
      v2Defs={v2Defs}
      blocks={blocks}
      report={report}
      onChangeGraph={pushGraph}
      onSelectId={setSelected}
      onRemoveNode={handleRemove}
      onEditBlock={(b) => { setEditingBlock({ block: b }); }}
      onDetachBlock={handleDetachBlock}
    />
  );

  return (
    <div className="scr08">
      <div className="phead">
        <h1>{graph.label}</h1>
        <Badge>custom</Badge>
        <span className="spacer" />
        <span className="group-btns" role="group" aria-label="View">
          <Button size="sm" aria-pressed={view === "canvas"} onClick={() => { setParam("view", null); }}>
            <Icon name="branch" />
            Canvas
          </Button>
          <Button size="sm" aria-pressed={view === "list"} onClick={() => { setParam("view", "list"); }}>
            <Icon name="list" />
            List
          </Button>
          <Button size="sm" aria-pressed={view === "code"} onClick={() => { setParam("view", "code"); }}>
            Code
          </Button>
        </span>
        <Button size="sm" disabled={history.length === 0} onClick={undo}>
          Undo
        </Button>
        <Button size="sm" disabled={graph.nodes.length === 0} onClick={handleGroupAsBlock}>
          Group as block…
        </Button>
        <Button size="sm" onClick={() => { setDialog("load"); }}>
          Load template…
        </Button>
        <Button size="sm" disabled={graph.nodes.length === 0 || !version} onClick={() => { setDialog("save"); }}>
          Save as template…
        </Button>
        {onOpenTemplates ? (
          <Button size="sm" variant="ghost" onClick={onOpenTemplates}>
            Templates
          </Button>
        ) : null}
        {onSwitchToClassic ? (
          <Button size="sm" variant="ghost" onClick={onSwitchToClassic}>
            Classic v1
          </Button>
        ) : null}
        <Button
          variant="primary"
          disabled={!canContinue}
          title={
            canContinue
              ? undefined
              : problems.length + trainProblems.length > 0
                ? "Fix the problems first"
                : "Choose a dataset split and add layers first"
          }
          onClick={handleContinue}
        >
          Continue to training
          <Icon name="chevron" />
        </Button>
      </div>

      <FreeformDatasetBar
        version={version}
        onVersion={(v, dtype) => {
          setParam("version", v);
          if (v && !loadDraftV2(v) && graph.nodes.length === 0) {
            setGraphState(emptyGraphV2(graph.label, dtype));
          }
        }}
        ends={ends}
      />

      {schema.isError || (validation.isError && !validation.data) ? (
        <ErrorState
          error={schema.error ?? validation.error}
          title="The spec could not be loaded"
          onRetry={() => {
            void schema.refetch();
            void validation.refetch();
          }}
        />
      ) : schema.isPending && catalog.length === 0 ? (
        <div aria-busy="true" style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
          <Skeleton width={280} height={18} />
          <Skeleton width={540} height={90} />
        </div>
      ) : view === "code" ? (
        <section className="panel" style={{ flex: 1, minHeight: 0 }} aria-label="Code view">
          <CodeView
            version={version}
            graph={graph}
            optimizer={optimizer}
            onImported={(spec) => {
              pushGraph(spec);
              setSelected(null);
              setParam("view", null);
            }}
          />
        </section>
      ) : graph.nodes.length === 0 ? (
        <div className="state" style={{ padding: "var(--sp-6)" }}>
          <Icon name="branch" />
          <b>Start from a template, an empty canvas, or an imported spec.</b>
          <p>The dataset&apos;s inputs and targets are placed for you. Pick any layer or block to begin.</p>
          <div style={{ display: "flex", gap: "var(--sp-2)", flexWrap: "wrap", justifyContent: "center" }}>
            <Button size="sm" variant="primary" onClick={() => { setDialog("load"); }}>
              Templates
            </Button>
            <Button
              size="sm"
              onClick={() => {
                const firstEntry = catalog.find((c) => c.type === (ends?.dataset_type === "tabular" ? "linear" : "conv2d")) ?? catalog[0];
                if (firstEntry) handleAddLayer(firstEntry);
              }}
            >
              <Icon name="plus" />
              Empty canvas (add first layer)
            </Button>
            <Button size="sm" onClick={() => { setDialog("import"); }}>
              <Icon name="upload" />
              Import…
            </Button>
          </div>
        </div>
      ) : (
        <>
          <div className="ff-grid">
            {!narrow ? (
              <section className="panel side-panel" aria-label="Layers">
                <header>Layers</header>
                <FreeformPalette
                  catalog={catalog}
                  blocks={blocks}
                  onAddLayer={handleAddLayer}
                  onAddBlock={handleAddBlock}
                  onNewBlock={() => { setEditingBlock({ block: null }); }}
                  onEditBlock={(b) => { setEditingBlock({ block: b }); }}
                />
              </section>
            ) : null}

            <section className="panel" aria-label="Graph">
              <header>
                {view === "list" ? "Layers in order" : "Graph"}
                <span className="spacer" />
                <span className="sub">
                  {String(graph.nodes.length)} nodes · {String(blockCount)} blocks · {String(inputCount)} inputs · {String(outputCount)} outputs
                </span>
              </header>
              {view === "list" ? (
                <FreeformListView
                  graph={graph}
                  views={views}
                  selected={selected}
                  onSelect={setSelected}
                  onChange={pushGraph}
                  onRemove={handleRemove}
                />
              ) : (
                <div className="canvas">
                  <FreeformCanvas
                    graph={graph}
                    views={views}
                    report={report}
                    selected={selected}
                    onSelect={setSelected}
                    onConnect={(src, srcPort, dst, dstPort) => {
                      pushGraph(connectPortsV2(graph, src, srcPort, dst, dstPort));
                    }}
                  />
                </div>
              )}
            </section>

            {!narrow ? (
              <section className="panel side-panel" aria-label="Selected layer">
                {inspectorEl}
              </section>
            ) : null}
          </div>

          <FreeformProblemList
            problems={problems}
            trainProblems={trainProblems}
            onSelect={setSelected}
            onApplyFix={handleApplyFix}
            fixing={applyFixMut.isPending}
          />
          <FreeformSummaryBar
            graph={graph}
            report={report}
            optimizer={optimizer}
            onOptimizer={setOptimizer}
            isFetching={validation.isFetching}
          />
        </>
      )}

      {narrow && selected ? (
        <Drawer open onOpenChange={(open) => { if (!open) setSelected(null); }} title={`${selected} settings`} width={320} className="scr08">
          {inspectorEl}
        </Drawer>
      ) : null}

      {editingBlock ? (
        <BlockEditorModal
          open
          block={editingBlock.block}
          initialSpec={editingBlock.initialSpec}
          catalog={catalog}
          v2Defs={v2Defs}
          onClose={() => { setEditingBlock(null); }}
          onSaved={(saved) => {
            if (!editingBlock.block && editingBlock.initialSpec) {
              handleAddBlock(saved);
            }
          }}
        />
      ) : null}

      <ImportSpecModal
        open={dialog === "import"}
        version={version}
        optimizer={optimizer}
        onClose={() => { setDialog(null); }}
        onImported={(spec) => {
          pushGraph(spec);
          setSelected(null);
          setDialog(null);
        }}
      />

      <LoadTemplateV2
        open={dialog === "load"}
        datasetType={ends?.dataset_type ?? null}
        onClose={() => { setDialog(null); }}
        onUse={(tpl) => {
          const raw = tpl.spec as Record<string, unknown>;
          if (raw.spec_version === 2) {
            pushGraph(normalizeGraphV2(raw as unknown as GraphV2));
          } else {
            const v1Nodes = Array.isArray(raw.nodes) ? (raw.nodes as { id: string; layer: { type: string } }[]) : [];
            const v1Edges = Array.isArray(raw.edges) ? (raw.edges as [string, string][]) : [];
            const inpName = ends?.dataset_type === "tabular" ? "features" : ends?.dataset_type === "labelled_text" ? "tokens" : "image";
            const inpKind = ends?.dataset_type === "tabular" ? "vector" : ends?.dataset_type === "labelled_text" ? "tokens" : "image";
            const rawLabel = typeof raw.label === "string" ? raw.label : tpl.name;
            pushGraph(
              normalizeGraphV2({
                spec_version: 2,
                label: rawLabel,
                inputs: { [inpName]: { kind: inpKind, source: inpName } },
                blocks: {},
                nodes: v1Nodes.map((n) => ({ id: n.id, layer: n.layer })),
                edges: v1Edges
                  .filter(([, dst]) => dst !== "output")
                  .map(([src, dst]) => ({
                    src: src === "input" ? inpName : src,
                    src_port: "out",
                    dst,
                    dst_port: "in",
                  })),
                outputs: {
                  head: {
                    source: v1Edges.find(([, dst]) => dst === "output")?.[0] ?? v1Nodes[v1Nodes.length - 1]?.id ?? inpName,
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
          setSelected(null);
          setDialog(null);
        }}
      />

      <SaveTemplateV2
        open={dialog === "save"}
        graph={graph}
        datasetType={ends?.dataset_type ?? "labelled_images"}
        onClose={() => { setDialog(null); }}
        onSaved={(label) => {
          pushGraph({ ...graph, label });
          setDialog(null);
        }}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------- dataset bar & dialogs

function FreeformDatasetBar({
  version,
  onVersion,
  ends,
}: {
  version: string | null;
  onVersion: (id: string | null, dtype?: string | null) => void;
  ends: { dataset_type: string; input_text: string | null; output_size: number | null } | null;
}) {
  const current = useVersion(version ?? "");
  const [slug, setSlug] = useState<string | undefined>(undefined);
  const datasets = useDatasets();
  const dataset = slug ?? current.data?.dataset;
  const versions = useVersions(dataset);
  const splits = (versions.data?.items ?? []).filter((v) => v.stage === "split" || v.stage === "tokenize");

  return (
    <div className="dsbar">
      <select
        className="select mono"
        aria-label="Dataset"
        value={dataset ?? ""}
        onChange={(e) => {
          setSlug(e.target.value || undefined);
          onVersion(null);
        }}
      >
        <option value="">Choose a dataset…</option>
        {(datasets.data?.items ?? []).map((d) => (
          <option key={d.slug} value={d.slug}>{d.slug}</option>
        ))}
      </select>
      <select
        className="select mono"
        aria-label="Split version"
        value={version ?? ""}
        disabled={!dataset}
        onChange={(e) => {
          const picked = splits.find((s) => s.version_id === e.target.value);
          onVersion(e.target.value || null, (picked as { dtype?: string } | undefined)?.dtype ?? null);
        }}
      >
        <option value="">{dataset ? "Choose a split…" : "—"}</option>
        {splits.map((v) => (
          <option key={v.version_id} value={v.version_id}>
            {v.version_id} · {count(v.row_count)} rows
          </option>
        ))}
        {version && !splits.some((v) => v.version_id === version) ? <option value={version}>{version}</option> : null}
      </select>
      {ends ? (
        <>
          <span>{ends.dataset_type.replaceAll("_", " ")}</span>
          {ends.input_text ? <span className="ends">inputs: {ends.input_text}</span> : null}
          {ends.dataset_type === "image_caption" ? (
            <Badge>targets: caption · image–caption match</Badge>
          ) : ends.output_size ? (
            <Badge>{String(ends.output_size)} classes</Badge>
          ) : null}
        </>
      ) : null}
    </div>
  );
}

function LoadTemplateV2({
  open,
  datasetType,
  onClose,
  onUse,
}: {
  open: boolean;
  datasetType: string | null;
  onClose: () => void;
  onUse: (tpl: Template) => void;
}) {
  const templates = useTemplates(open ? datasetType : null);
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) onClose(); }} title="Load a template" width={520} footer={<Button onClick={onClose}>Cancel</Button>}>
      <div className="table-wrap">
        <table className="t">
          <tbody>
            {(templates.data ?? []).map((t) => (
              <tr key={t.id}>
                <td>{t.name} {t.builtin ? <Badge>built-in</Badge> : null}</td>
                <td className="r"><Button size="sm" onClick={() => { onUse(t); }}>Use</Button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Modal>
  );
}

function SaveTemplateV2({
  open,
  graph,
  datasetType,
  onClose,
  onSaved,
}: {
  open: boolean;
  graph: GraphV2;
  datasetType: string;
  onClose: () => void;
  onSaved: (label: string) => void;
}) {
  const save = useSaveTemplateV2();
  const [name, setName] = useState(graph.label);
  const [description, setDescription] = useState("");
  const problem = save.error && "problem" in save.error ? (save.error as { problem: { detail: string } }).problem.detail : null;
  return (
    <Modal
      open={open}
      onOpenChange={(o) => { if (!o) { save.reset(); onClose(); } }}
      title="Save as template"
      width={460}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button
            variant="primary"
            disabled={!name.trim() || save.isPending}
            onClick={() => {
              const slug = name.trim().toLowerCase().replaceAll(/[^a-z0-9_]+/g, "_").slice(0, 64) || graph.label;
              save.mutate(
                { name: name.trim(), description, dataset_type: datasetType, spec: { ...graph, label: slug } },
                { onSuccess: () => { onSaved(slug); } },
              );
            }}
          >
            Save
          </Button>
        </>
      }
    >
      <div className={problem ? "field error" : "field"}>
        <label htmlFor="tpl-v2-name">Name</label>
        <input id="tpl-v2-name" className="input" value={name} onChange={(e) => { setName(e.target.value); }} />
        {problem ? <small>{problem}</small> : null}
      </div>
      <div className="field" style={{ marginTop: "var(--sp-3)" }}>
        <label htmlFor="tpl-v2-desc">Description</label>
        <input id="tpl-v2-desc" className="input" value={description} onChange={(e) => { setDescription(e.target.value); }} />
      </div>
    </Modal>
  );
}
