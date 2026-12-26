// Multi-port React Flow canvas for SCR-08 Free-form Builder (mockup SCR-08freeform_v1 frames A & E).
import "@xyflow/react/dist/base.css";

import {
  Background,
  BackgroundVariant,
  type Connection,
  Controls,
  type Edge,
  Handle,
  type Node,
  type NodeProps,
  Position,
  ReactFlow,
} from "@xyflow/react";
import { memo, useMemo } from "react";

import { Icon } from "../../components/ui";
import { count } from "../../lib/format";
import {
  type CatalogEntryV2,
  type GraphV2,
  layoutV2,
  type ProblemV2,
  ROUTE_TYPES,
  type SpecReportV2,
} from "../../lib/graph_v2";

export interface FreeformNodeView {
  id: string;
  kind: "input" | "layer" | "block" | "route" | "output";
  title: string;
  detail: string;
  repeat: number | null;
  shape: string;
  parameters: string;
  inputPorts: string[];
  outputPorts: string[];
  problem: ProblemV2 | null;
}

type FFCardNode = Node<{ view: FreeformNodeView; selected: boolean }, "ffcard">;

function portOffset(index: number, total: number): string {
  return `${String(((index + 1) / (total + 1)) * 100)}%`;
}

const FFCardNodeView = memo(function FFCardNodeView({ data }: NodeProps<FFCardNode>) {
  const { view, selected } = data;
  const classes = ["ff-node"];
  if (view.kind === "input") classes.push("io");
  else if (view.kind === "block") classes.push("block");
  else if (view.kind === "route") classes.push("route");
  else if (view.kind === "output") classes.push("out");
  if (selected) classes.push("sel");
  if (view.problem) classes.push("bad");

  const namedIn = view.inputPorts.length > 1 || (view.inputPorts.length === 1 && view.inputPorts[0] !== "in");
  const namedOut = view.outputPorts.length > 1 || (view.outputPorts.length === 1 && view.outputPorts[0] !== "out");

  return (
    <div
      className={classes.join(" ")}
      aria-label={`${view.id}, ${view.title}, output ${view.shape.replaceAll("×", " by ")}${view.problem ? `, problem: ${view.problem.message}` : ""}`}
    >
      {view.inputPorts.map((port, idx) => (
        <div key={`in-${port}`} style={{ display: "contents" }}>
          <Handle
            type="target"
            id={port}
            position={Position.Top}
            style={{ left: portOffset(idx, view.inputPorts.length) }}
            aria-label={`${view.id} input port ${port}`}
          />
          {namedIn ? (
            <span className="ff-pt-label top" style={{ left: portOffset(idx, view.inputPorts.length) }}>
              {port}
            </span>
          ) : null}
        </div>
      ))}
      <div className="h">
        {view.kind === "input" ? <Icon name="db" /> : null}
        {view.kind === "block" ? <Icon name="layers" /> : null}
        <span className="id">{view.id}</span>
        <span className="ty">{view.title}</span>
        {view.repeat !== null && view.repeat > 1 ? <span className="x">× {String(view.repeat)}</span> : null}
        {view.detail ? <span className="kv">{view.detail}</span> : null}
        {view.problem ? (
          <span className="flag">
            <Icon name="alert" />
          </span>
        ) : null}
      </div>
      <div className="f">
        <span>{view.shape}</span>
        <span className="p">{view.parameters}</span>
      </div>
      {view.outputPorts.map((port, idx) => (
        <div key={`out-${port}`} style={{ display: "contents" }}>
          <Handle
            type="source"
            id={port}
            position={Position.Bottom}
            style={{ left: portOffset(idx, view.outputPorts.length) }}
            aria-label={`${view.id} output port ${port}`}
          />
          {namedOut ? (
            <span className="ff-pt-label bottom" style={{ left: portOffset(idx, view.outputPorts.length) }}>
              {port}
            </span>
          ) : null}
        </div>
      ))}
    </div>
  );
});

const NODE_TYPES = { ffcard: FFCardNodeView };
const ROW_GAP = 86;
const COL_GAP = 290;

export function buildFreeformViews(
  graph: GraphV2,
  catalog: CatalogEntryV2[],
  report: SpecReportV2 | null,
): FreeformNodeView[] {
  const catByType = new Map(catalog.map((c) => [c.type, c]));
  const repById = new Map((report?.nodes ?? []).map((n) => [n.id, n]));
  const probById = new Map<string, ProblemV2>();
  for (const p of [...(report?.problems ?? []), ...(report?.train_problems ?? [])]) {
    if (p.node_id && !probById.has(p.node_id)) probById.set(p.node_id, p);
  }
  const outputSources = new Map<string, { name: string; loss: string; weight: number }>();
  for (const [name, out] of Object.entries(graph.outputs)) {
    outputSources.set(out.source, { name, loss: out.loss, weight: out.weight });
  }

  const inputs: FreeformNodeView[] = Object.entries(graph.inputs).map(([name, inp]) => {
    const rShape = report?.inputs[name];
    const dims = rShape?.dims ?? inp.dims ?? [];
    const desc =
      inp.kind === "tokens"
        ? `≤ ${String(dims[0] ?? 48)} tokens`
        : dims.length
          ? dims.join(" × ")
          : inp.kind;
    return {
      id: name,
      kind: "input",
      title: "input",
      detail: inp.source ?? "locked",
      repeat: null,
      shape: desc,
      parameters: "",
      inputPorts: [],
      outputPorts: ["out"],
      problem: probById.get(name) ?? null,
    };
  });

  const nodes: FreeformNodeView[] = graph.nodes.map((node) => {
    const rep = repById.get(node.id);
    const problem = probById.get(node.id) ?? null;
    const outMeta = outputSources.get(node.id);
    if (node.block) {
      const bdef = graph.blocks[node.block.name];
      const inPorts = bdef && bdef.inputs.length > 0 ? bdef.inputs.map((x) => (x === "x" ? "in" : x)) : ["in"];
      const outPorts = bdef && bdef.outputs.length > 1 ? bdef.outputs : ["out"];
      return {
        id: node.id,
        kind: "block",
        title: node.block.name,
        detail: node.block.share_across_repeats ? "shared weights" : node.block.block_id ? "library block" : "inline block",
        repeat: node.block.repeat,
        shape: problem ? problem.code : (rep?.shape_text ?? "?"),
        parameters: rep?.parameters !== null && rep?.parameters !== undefined ? count(rep.parameters) : "?",
        inputPorts: inPorts,
        outputPorts: outPorts,
        problem,
      };
    }
    const ltype = node.layer?.type ?? "layer";
    const meta = catByType.get(ltype);
    const isRoute = ROUTE_TYPES.has(ltype);
    const kind: FreeformNodeView["kind"] = outMeta ? "output" : isRoute ? "route" : "layer";
    const detailParts: string[] = [];
    if (node.advanced?.share_weights_with) detailParts.push(`tied to ${node.advanced.share_weights_with}`);
    if (node.advanced?.freeze) detailParts.push("frozen");
    if (outMeta) detailParts.push(`${outMeta.loss} × ${String(outMeta.weight)}`);
    return {
      id: node.id,
      kind,
      title: meta?.title ?? ltype,
      detail: detailParts.join(" · "),
      repeat: null,
      shape: problem ? problem.code : (rep?.shape_text ?? "?"),
      parameters:
        rep?.parameters !== null && rep?.parameters !== undefined
          ? count(rep.parameters + (rep.frozen_parameters || 0))
          : "?",
      inputPorts: meta?.input_ports?.length ? meta.input_ports : ["in"],
      outputPorts: meta?.output_ports?.length ? meta.output_ports : ["out"],
      problem,
    };
  });

  return [...inputs, ...nodes];
}

export function FreeformCanvas({
  graph,
  views,
  report,
  selected,
  onSelect,
  onConnect,
}: {
  graph: GraphV2;
  views: FreeformNodeView[];
  report: SpecReportV2 | null;
  selected: string | null;
  onSelect: (id: string | null) => void;
  onConnect: (src: string, srcPort: string, dst: string, dstPort: string) => void;
}) {
  const byId = useMemo(() => new Map(views.map((v) => [v.id, v])), [views]);
  const placed = useMemo(() => layoutV2(graph), [graph]);
  const rank = useMemo(() => new Map(placed.map((p) => [p.id, p.rank])), [placed]);
  const shapeBySrc = useMemo(() => {
    const map = new Map<string, string>();
    for (const [k, s] of Object.entries(report?.inputs ?? {})) {
      map.set(`${k}:out`, s.dims.join(" × "));
    }
    for (const n of report?.nodes ?? []) {
      for (const [p, s] of Object.entries(n.shapes)) {
        map.set(`${n.id}:${p}`, s.dims.join(" × "));
      }
      if (n.shape) map.set(`${n.id}:out`, n.shape.dims.join(" × "));
    }
    return map;
  }, [report]);

  const badEdges = useMemo(() => {
    const set = new Set<string>();
    for (const p of report?.problems ?? []) {
      if (p.edge) set.add(`${p.edge[0]}>${p.edge[1]}`);
    }
    return set;
  }, [report]);

  const nodes: FFCardNode[] = placed.map((p) => {
    const view = byId.get(p.id);
    return {
      id: p.id,
      type: "ffcard",
      position: { x: (p.slot - (p.of - 1) / 2) * COL_GAP, y: p.rank * ROW_GAP },
      data: {
        view: view ?? {
          id: p.id,
          kind: "layer",
          title: p.id,
          detail: "",
          repeat: null,
          shape: "?",
          parameters: "",
          inputPorts: ["in"],
          outputPorts: ["out"],
          problem: null,
        },
        selected: selected === p.id,
      },
      draggable: false,
      selectable: true,
    };
  });

  const edges: Edge[] = graph.edges.map((e, idx) => {
    const isSkip = (rank.get(e.dst) ?? 0) - (rank.get(e.src) ?? 0) > 1;
    const isBad = badEdges.has(`${e.src}>${e.dst}`);
    const isHot = selected !== null && (e.src === selected || e.dst === selected);
    const shapeLabel = shapeBySrc.get(`${e.src}:${e.src_port}`);
    const classes: string[] = [];
    if (isBad) classes.push("bad");
    else if (isHot) classes.push("on");
    if (isSkip && !isBad) classes.push("res");
    return {
      id: `${e.src}.${e.src_port}>${e.dst}.${e.dst_port}#${String(idx)}`,
      source: e.src,
      sourceHandle: e.src_port,
      target: e.dst,
      targetHandle: e.dst_port,
      type: isSkip ? "default" : "smoothstep",
      label: isBad ? "problem" : shapeLabel ?? (isSkip ? "skip" : undefined),
      className: classes.join(" ") || undefined,
    };
  });

  return (
    <ReactFlow
      nodes={nodes}
      edges={edges}
      nodeTypes={NODE_TYPES}
      fitView
      fitViewOptions={{ padding: 0.15, maxZoom: 1 }}
      minZoom={0.25}
      maxZoom={1.5}
      nodesDraggable={false}
      onNodeClick={(_, node) => {
        onSelect(node.id);
      }}
      onPaneClick={() => {
        onSelect(null);
      }}
      onConnect={(c: Connection) => {
        if (c.source && c.target) {
          onConnect(c.source, c.sourceHandle ?? "out", c.target, c.targetHandle ?? "in");
        }
      }}
      proOptions={{ hideAttribution: true }}
      aria-label="Free-form model graph"
    >
      <Background variant={BackgroundVariant.Dots} gap={16} size={1} color="var(--border)" />
      <Controls showInteractive={false} position="bottom-left" />
    </ReactFlow>
  );
}
