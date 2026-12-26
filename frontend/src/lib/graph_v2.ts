// Free-form v2 model graph operations and layout (SCR-08freeform_v1, ADR-0029).
// Pure TypeScript functions over GraphSpecV2 so canvas, list view, block editor and
// Vitest tests share the exact same state transforms.

export type TensorKind = "image" | "vector" | "sequence" | "tokens" | "tensor";
export type LossKind = "cross_entropy" | "mse" | "next_token" | "contrastive" | "bce" | "l1" | "huber" | "none";
export type MetricKind = "accuracy" | "macro_f1" | "rmse" | "mae" | "perplexity" | "recall_at_5" | "none";
export type InitKind = "default" | "xavier_uniform" | "xavier_normal" | "kaiming_normal" | "normal_002" | "zeros";
export type PrecisionKind = "inherit" | "fp32" | "fp16" | "bf16";

export interface InputSpecV2 {
  kind: TensorKind;
  dims?: number[] | null;
  vocab?: number | null;
  source?: string | null;
}

export interface OutputSpecV2 {
  source: string;
  source_port?: string;
  loss: LossKind;
  target: string;
  weight: number;
  metric: MetricKind;
}

export interface NodeAdvancedV2 {
  init: InitKind;
  freeze: boolean;
  share_weights_with: string | null;
  precision: PrecisionKind;
  allow_unused?: boolean;
}

export interface BlockParamV2 {
  name: string;
  type: "int" | "float" | "bool" | "str" | "enum";
  default?: unknown;
  min?: number | null;
  max?: number | null;
  options?: unknown[] | null;
  description?: string;
}

export interface BlockCallV2 {
  name: string;
  block_id?: string | null;
  repeat: number;
  share_across_repeats: boolean;
  args: Record<string, unknown>;
}

export interface EdgeV2 {
  src: string;
  src_port: string;
  dst: string;
  dst_port: string;
}

export interface LayerSpecV2 {
  type: string;
  [field: string]: unknown;
}

export interface NodeV2 {
  id: string;
  layer?: LayerSpecV2 | null;
  block?: BlockCallV2 | null;
  advanced?: NodeAdvancedV2;
}

export interface BlockDefV2 {
  params: BlockParamV2[];
  inputs: string[];
  outputs: string[];
  nodes: NodeV2[];
  edges: EdgeV2[];
  output_sources?: Record<string, [string, string]>;
}

export interface GraphV2 {
  spec_version: 2;
  label: string;
  inputs: Record<string, InputSpecV2>;
  blocks: Record<string, BlockDefV2>;
  nodes: NodeV2[];
  edges: EdgeV2[];
  outputs: Record<string, OutputSpecV2>;
  template?: { id: string; params: Record<string, unknown>; preset?: string | null } | null;
}

export interface GraphFixV2 {
  kind: "insert_linear" | "set_field" | "change_axis" | "insert_pool" | "remove_edge" | "remove_node" | "keep_unused";
  label: string;
  node_id?: string | null;
  edge?: [string, string] | null;
  params?: Record<string, unknown>;
}

export interface ProblemV2 {
  node_id?: string | null;
  port?: string | null;
  edge?: [string, string] | null;
  field?: string | null;
  code: string;
  message: string;
  fixes: GraphFixV2[];
}

export interface NodeReportV2 {
  id: string;
  kind: "layer" | "block";
  type: string;
  inputs: Record<string, string[]>;
  shapes: Record<string, { kind: string; dims: number[]; vocab?: number | null }>;
  shape: { kind: string; dims: number[]; vocab?: number | null } | null;
  shape_text: string | null;
  parameters: number | null;
  frozen_parameters: number;
  fixed_parameters: number;
  inactive_parameters: number;
}

export interface MemoryV2 {
  optimizer: string;
  weights_bytes: number;
  gradients_bytes: number;
  optimizer_bytes: number;
  total_bytes: number;
  activation_bytes_per_sample: number;
}

export interface SpecReportV2 {
  spec_version: 2;
  valid: boolean;
  buildable: boolean;
  trainable: boolean;
  inputs: Record<string, { kind: string; dims: number[]; vocab?: number | null }>;
  outputs: Record<string, { kind: string; dims: number[]; vocab?: number | null }>;
  nodes: NodeReportV2[];
  trainable_parameters: number | null;
  active_parameters: number | null;
  frozen_parameters: number;
  fixed_parameters: number;
  total_parameters: number | null;
  memory: MemoryV2 | null;
  problems: ProblemV2[];
  train_problems: ProblemV2[];
  structure_hash: string | null;
}

export interface CatalogEntryV2 {
  type: string;
  title: string;
  group: string;
  origin: "existing" | "torch" | "scratch" | "frozen" | "later";
  input_ports?: string[];
  output_ports?: string[];
  catalog_name?: string;
}

export interface BlockUsageOut {
  kind: string;
  id: string;
  name: string;
  node_ids: string[];
}

export interface ModelBlockOut {
  id: string;
  name: string;
  description: string;
  spec: BlockDefV2;
  structure_hash: string;
  usages: BlockUsageOut[];
  created_at: string;
  updated_at: string;
}

export const DEFAULT_ADVANCED: NodeAdvancedV2 = {
  init: "default",
  freeze: false,
  share_weights_with: null,
  precision: "inherit",
  allow_unused: false,
};

export const ROUTE_TYPES = new Set([
  "branch",
  "add",
  "concat",
  "multiply",
  "stack",
  "gate",
  "topk_router",
  "switch",
  "weighted_sum",
  "moe_ffn",
  "skip",
  "stop_gradient",
  "pool_tokens",
]);

export function emptyGraphV2(label = "custom_model", datasetType?: string | null, outputSize?: number | null): GraphV2 {
  if (datasetType === "image_caption") {
    return {
      spec_version: 2,
      label,
      inputs: {
        image: { kind: "image", dims: [3, 64, 64], source: "image" },
        caption: { kind: "tokens", dims: [48], vocab: 16000, source: "caption" },
      },
      blocks: {},
      nodes: [],
      edges: [],
      outputs: {
        out: { source: "image", source_port: "out", loss: "contrastive", target: "pair", weight: 1.0, metric: "recall_at_5" },
      },
    };
  }
  if (datasetType === "labelled_text") {
    return {
      spec_version: 2,
      label,
      inputs: { tokens: { kind: "tokens", source: "tokens" } },
      blocks: {},
      nodes: [],
      edges: [],
      outputs: {
        head: { source: "tokens", source_port: "out", loss: "cross_entropy", target: "label", weight: 1.0, metric: "accuracy" },
      },
    };
  }
  if (datasetType === "tabular") {
    const reg = outputSize === 1;
    return {
      spec_version: 2,
      label,
      inputs: { features: { kind: "vector", source: "features" } },
      blocks: {},
      nodes: [],
      edges: [],
      outputs: {
        head: {
          source: "features",
          source_port: "out",
          loss: reg ? "mse" : "cross_entropy",
          target: "label",
          weight: 1.0,
          metric: reg ? "rmse" : "accuracy",
        },
      },
    };
  }
  return {
    spec_version: 2,
    label,
    inputs: { image: { kind: "image", source: "image" } },
    blocks: {},
    nodes: [],
    edges: [],
    outputs: {
      head: { source: "image", source_port: "out", loss: "cross_entropy", target: "label", weight: 1.0, metric: "accuracy" },
    },
  };
}

/** Normalize compact pair edges `["a", "b.kv"]` returned by the server into EdgeV2 objects. */
export function normalizeEdgesV2(raw: (EdgeV2 | [string, string])[]): EdgeV2[] {
  return raw.map((e) => {
    if (Array.isArray(e)) {
      const [rawSrc, rawDst] = e;
      const [src, src_port] = rawSrc.includes(".") ? (rawSrc.split(".", 2) as [string, string]) : [rawSrc, "out"];
      const [dst, dst_port] = rawDst.includes(".") ? (rawDst.split(".", 2) as [string, string]) : [rawDst, "in"];
      return { src, src_port, dst, dst_port };
    }
    return { src: e.src, src_port: e.src_port || "out", dst: e.dst, dst_port: e.dst_port || "in" };
  });
}

export function normalizeGraphV2(raw: GraphV2): GraphV2 {
  const rawRecord = raw as unknown as {
    blocks?: Record<string, BlockDefV2>;
    nodes?: NodeV2[];
    edges?: (EdgeV2 | [string, string])[];
  };
  return {
    ...raw,
    spec_version: 2,
    blocks: rawRecord.blocks ?? {},
    nodes: (rawRecord.nodes ?? []).map((n) => ({
      ...n,
      advanced: { ...DEFAULT_ADVANCED, ...(n.advanced ?? {}) },
    })),
    edges: normalizeEdgesV2(rawRecord.edges ?? []),
  };
}

export function freshNodeIdV2(base: string, graph: GraphV2): string {
  const clean = base.replaceAll(/[^a-zA-Z0-9_]+/g, "_").replace(/^[^a-zA-Z]+/, "") || "n";
  const prefix = clean.slice(0, 12).toLowerCase();
  const used = new Set([...Object.keys(graph.inputs), ...graph.nodes.map((n) => n.id)]);
  if (!used.has(prefix)) return prefix;
  for (let i = 1; ; i += 1) {
    const candidate = `${prefix}_${String(i)}`;
    if (!used.has(candidate)) return candidate;
  }
}

export function addLayerNodeV2(
  graph: GraphV2,
  afterId: string | null,
  layer: LayerSpecV2,
  defaultDstPort = "in",
): [GraphV2, string] {
  const id = freshNodeIdV2(layer.type, graph);
  const srcId = afterId ?? graph.nodes[graph.nodes.length - 1]?.id ?? Object.keys(graph.inputs)[0] ?? null;
  const node: NodeV2 = { id, layer, advanced: { ...DEFAULT_ADVANCED } };
  const edges = [...graph.edges];
  if (srcId !== null) {
    edges.push({ src: srcId, src_port: "out", dst: id, dst_port: defaultDstPort });
  }
  const outputs = { ...graph.outputs };
  // If an output was still pointing directly at an input (empty starter) or at srcId, advance it to the new node
  for (const [outName, outSpec] of Object.entries(outputs)) {
    if (graph.nodes.length === 0 || (srcId !== null && outSpec.source === srcId)) {
      outputs[outName] = { ...outSpec, source: id, source_port: "out" };
      break;
    }
  }
  return [{ ...graph, nodes: [...graph.nodes, node], edges, outputs }, id];
}

export function addBlockNodeV2(
  graph: GraphV2,
  afterId: string | null,
  block: ModelBlockOut,
): [GraphV2, string] {
  const id = freshNodeIdV2(block.name, graph);
  const srcId = afterId ?? graph.nodes[graph.nodes.length - 1]?.id ?? Object.keys(graph.inputs)[0] ?? null;
  const defaults: Record<string, unknown> = {};
  for (const p of block.spec.params) {
    if (p.default !== undefined && p.default !== null) defaults[p.name] = p.default;
  }
  const node: NodeV2 = {
    id,
    block: { name: block.name, block_id: block.id, repeat: 1, share_across_repeats: false, args: defaults },
    advanced: { ...DEFAULT_ADVANCED },
  };
  const edges = [...graph.edges];
  const firstIn = block.spec.inputs[0] ?? "in";
  if (srcId !== null) {
    edges.push({ src: srcId, src_port: "out", dst: id, dst_port: firstIn === "x" ? "in" : firstIn });
  }
  const outputs = { ...graph.outputs };
  for (const [outName, outSpec] of Object.entries(outputs)) {
    if (graph.nodes.length === 0 || (srcId !== null && outSpec.source === srcId)) {
      outputs[outName] = { ...outSpec, source: id, source_port: "out" };
      break;
    }
  }
  return [{ ...graph, nodes: [...graph.nodes, node], edges, outputs }, id];
}

export function removeNodeV2(graph: GraphV2, id: string): GraphV2 {
  const ins = graph.edges.filter((e) => e.dst === id);
  const outs = graph.edges.filter((e) => e.src === id);
  const edges = graph.edges.filter((e) => e.src !== id && e.dst !== id);
  const firstIn = ins[0];
  if (firstIn) {
    for (const out of outs) {
      if (!edges.some((e) => e.src === firstIn.src && e.src_port === firstIn.src_port && e.dst === out.dst && e.dst_port === out.dst_port)) {
        edges.push({ src: firstIn.src, src_port: firstIn.src_port, dst: out.dst, dst_port: out.dst_port });
      }
    }
  }
  const fallbackSrc = firstIn?.src ?? Object.keys(graph.inputs)[0] ?? "";
  const outputs: Record<string, OutputSpecV2> = {};
  for (const [k, o] of Object.entries(graph.outputs)) {
    outputs[k] = o.source === id ? { ...o, source: fallbackSrc, source_port: "out" } : o;
  }
  return {
    ...graph,
    nodes: graph.nodes.filter((n) => n.id !== id),
    edges,
    outputs,
  };
}

export function connectPortsV2(graph: GraphV2, src: string, srcPort: string, dst: string, dstPort: string): GraphV2 {
  if (src === dst) return graph;
  if (graph.edges.some((e) => e.src === src && e.src_port === srcPort && e.dst === dst && e.dst_port === dstPort)) {
    return graph;
  }
  return { ...graph, edges: [...graph.edges, { src, src_port: srcPort || "out", dst, dst_port: dstPort || "in" }] };
}

export function setPortEdgesV2(graph: GraphV2, dst: string, dstPort: string, sources: string[]): GraphV2 {
  const kept = graph.edges.filter((e) => !(e.dst === dst && e.dst_port === dstPort));
  for (const raw of sources) {
    if (!raw) continue;
    const [src, srcPort] = raw.includes(".") ? (raw.split(".", 2) as [string, string]) : [raw, "out"];
    kept.push({ src, src_port: srcPort, dst, dst_port: dstPort });
  }
  return { ...graph, edges: kept };
}

export function updateNodeV2(graph: GraphV2, id: string, patch: Partial<NodeV2>): GraphV2 {
  return {
    ...graph,
    nodes: graph.nodes.map((n) => (n.id === id ? { ...n, ...patch } : n)),
  };
}

export function renameNodeV2(graph: GraphV2, oldId: string, newId: string): GraphV2 {
  const trimmed = newId.trim();
  if (!trimmed || trimmed === oldId) return graph;
  if (!/^[a-zA-Z][a-zA-Z0-9_]{0,31}$/.test(trimmed)) return graph;
  if (trimmed in graph.inputs || graph.nodes.some((n) => n.id === trimmed)) return graph;
  const nodes = graph.nodes.map((n) => {
    const adv = n.advanced?.share_weights_with === oldId ? { ...n.advanced, share_weights_with: trimmed } : n.advanced;
    return n.id === oldId ? { ...n, id: trimmed, advanced: adv } : { ...n, advanced: adv };
  });
  const edges = graph.edges.map((e) => ({
    ...e,
    src: e.src === oldId ? trimmed : e.src,
    dst: e.dst === oldId ? trimmed : e.dst,
  }));
  const outputs: Record<string, OutputSpecV2> = {};
  for (const [k, o] of Object.entries(graph.outputs)) {
    outputs[k] = o.source === oldId ? { ...o, source: trimmed } : o;
  }
  return { ...graph, nodes, edges, outputs };
}

export function detachBlockV2(graph: GraphV2, nodeId: string, blockDef: BlockDefV2): GraphV2 {
  const target = graph.nodes.find((n) => n.id === nodeId);
  if (!target?.block) return graph;
  return {
    ...graph,
    blocks: { ...graph.blocks, [target.block.name]: blockDef },
    nodes: graph.nodes.map((n) =>
      n.id === nodeId && n.block ? { ...n, block: { ...n.block, block_id: null } } : n,
    ),
  };
}

export interface PlacedV2 {
  id: string;
  rank: number;
  slot: number;
  of: number;
}

/** Multi-input topological rank layout for React Flow. */
export function layoutV2(graph: GraphV2): PlacedV2[] {
  const inputIds = Object.keys(graph.inputs);
  const nodeIds = graph.nodes.map((n) => n.id);
  const allIds = [...inputIds, ...nodeIds];
  const rank = new Map<string, number>(allIds.map((id) => [id, 0]));
  for (let round = 0; round < allIds.length; round += 1) {
    let changed = false;
    for (const e of graph.edges) {
      if (inputIds.includes(e.dst)) continue;
      const next = (rank.get(e.src) ?? 0) + 1;
      if (next > (rank.get(e.dst) ?? 0) && next <= allIds.length) {
        rank.set(e.dst, next);
        changed = true;
      }
    }
    if (!changed) break;
  }
  for (const id of inputIds) rank.set(id, 0);
  const byRank = new Map<number, string[]>();
  for (const id of allIds) {
    const r = rank.get(id) ?? 0;
    byRank.set(r, [...(byRank.get(r) ?? []), id]);
  }
  return allIds.map((id) => {
    const r = rank.get(id) ?? 0;
    const row = byRank.get(r) ?? [id];
    return { id, rank: r, slot: row.indexOf(id), of: row.length };
  });
}

export function draftKeyV2(versionId: string): string {
  return `stratal.builder.v2.${versionId}`;
}

export function loadDraftV2(versionId: string): GraphV2 | null {
  try {
    const raw = sessionStorage.getItem(draftKeyV2(versionId));
    return raw ? normalizeGraphV2(JSON.parse(raw) as GraphV2) : null;
  } catch {
    return null;
  }
}

export function saveDraftV2(versionId: string, graph: GraphV2): void {
  try {
    sessionStorage.setItem(draftKeyV2(versionId), JSON.stringify(graph));
  } catch {
    // Storage may be full or unavailable.
  }
}
