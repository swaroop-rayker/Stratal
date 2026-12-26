// SCR-08 Free-form Builder regions (mockup SCR-08freeform_v1 frames A, C, E, G):
// searchable 13-group palette (Your blocks first), node inspector with Advanced controls,
// keyboard List view with named port selects, outputs table, problems with one-click fixes,
// and summary bar.
import type { RJSFSchema } from "@rjsf/utils";
import { type CSSProperties, useMemo, useRef, useState } from "react";

import type { Optimizer } from "../../api/builder";
import { SchemaForm } from "../../components/SchemaForm";
import { Badge, Button, Icon } from "../../components/ui";
import { bytes, count } from "../../lib/format";
import {
  type CatalogEntryV2,
  DEFAULT_ADVANCED,
  type GraphFixV2,
  type GraphV2,
  type InitKind,
  type LossKind,
  type MetricKind,
  type ModelBlockOut,
  type NodeReportV2,
  type NodeV2,
  type OutputSpecV2,
  type PrecisionKind,
  type ProblemV2,
  renameNodeV2,
  setPortEdgesV2,
  type SpecReportV2,
} from "../../lib/graph_v2";
import { useShortcuts } from "../../shell/hooks";
import type { FreeformNodeView } from "./FreeformCanvas";

// ---------------------------------------------------------------------------- schema helpers

const SKIP_LAYER_FIELDS = new Set(["type"]);

function layerFormSchema(
  defs: Record<string, Record<string, unknown>> | undefined,
  typeName: string,
): { form: RJSFSchema; defaults: Record<string, unknown> } | null {
  if (!defs) return null;
  for (const def of Object.values(defs)) {
    const props = (def.properties ?? {}) as Record<string, Record<string, unknown>>;
    const tProp = props.type;
    if (tProp?.const === typeName || tProp?.default === typeName) {
      const properties: Record<string, RJSFSchema> = {};
      const defaults: Record<string, unknown> = { type: typeName };
      for (const [k, raw] of Object.entries(props)) {
        if (SKIP_LAYER_FIELDS.has(k)) continue;
        properties[k] = raw;
        if (raw.default !== undefined && raw.default !== null) defaults[k] = raw.default;
      }
      return { form: { type: "object", properties }, defaults };
    }
  }
  return null;
}

export function defaultLayerV2(
  defs: Record<string, Record<string, unknown>> | undefined,
  typeName: string,
): Record<string, unknown> {
  return layerFormSchema(defs, typeName)?.defaults ?? { type: typeName };
}

// ---------------------------------------------------------------------------- searchable 13-group palette

const DEFAULT_OPEN = new Set(["Your blocks", "Attention and positions", "Routes and merges"]);

export function FreeformPalette({
  catalog,
  blocks,
  onAddLayer,
  onAddBlock,
  onNewBlock,
  onEditBlock,
}: {
  catalog: CatalogEntryV2[];
  blocks: ModelBlockOut[];
  onAddLayer: (entry: CatalogEntryV2) => void;
  onAddBlock: (block: ModelBlockOut) => void;
  onNewBlock: () => void;
  onEditBlock: (block: ModelBlockOut) => void;
}) {
  const [query, setQuery] = useState("");
  const [openGroups, setOpenGroups] = useState<Set<string>>(() => new Set(DEFAULT_OPEN));
  const searchRef = useRef<HTMLInputElement>(null);

  useShortcuts(
    useMemo(
      () => ({
        "/": () => {
          searchRef.current?.focus();
        },
      }),
      [],
    ),
  );

  const q = query.trim().toLowerCase();
  const filteredBlocks = useMemo(
    () => (q ? blocks.filter((b) => b.name.toLowerCase().includes(q) || b.description.toLowerCase().includes(q)) : blocks),
    [blocks, q],
  );
  const groups = useMemo(() => {
    const order: string[] = [];
    const byGroup = new Map<string, CatalogEntryV2[]>();
    for (const entry of catalog) {
      if (q && !entry.title.toLowerCase().includes(q) && !entry.type.toLowerCase().includes(q) && !entry.group.toLowerCase().includes(q)) {
        continue;
      }
      if (!byGroup.has(entry.group)) {
        order.push(entry.group);
        byGroup.set(entry.group, []);
      }
      byGroup.get(entry.group)?.push(entry);
    }
    return order.map((g) => ({ name: g, items: byGroup.get(g) ?? [] }));
  }, [catalog, q]);

  function toggle(group: string) {
    setOpenGroups((prev) => {
      const next = new Set(prev);
      if (next.has(group)) next.delete(group);
      else next.add(group);
      return next;
    });
  }

  const showBlocks = !q || filteredBlocks.length > 0;
  const blocksOpen = q.length > 0 || openGroups.has("Your blocks");

  return (
    <div className="ff-side">
      <div className="ff-search-wrap">
        <Icon name="search" />
        <input
          ref={searchRef}
          className="input"
          type="search"
          aria-label="Search layers"
          placeholder={`Search ${String(catalog.length)} layers…`}
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
          }}
        />
        <kbd>/</kbd>
      </div>
      {showBlocks ? (
        <div>
          <button
            type="button"
            className={`ff-cat${blocksOpen ? " open" : ""}`}
            aria-expanded={blocksOpen}
            onClick={() => {
              toggle("Your blocks");
            }}
          >
            <Icon name="chevron" />
            <span>Your blocks</span>
            <span className="c">{String(filteredBlocks.length)}</span>
          </button>
          {blocksOpen ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 2, paddingLeft: "var(--sp-1)" }}>
              {filteredBlocks.map((b) => (
                <div key={b.id} style={{ display: "flex", gap: 2, alignItems: "center" }}>
                  <button
                    type="button"
                    className="tile blk"
                    style={{ flex: 1 }}
                    title={`Add block ${b.name}`}
                    onClick={() => {
                      onAddBlock(b);
                    }}
                  >
                    <Icon name="layers" />
                    <span>{b.name}</span>
                  </button>
                  <Button
                    size="sm"
                    variant="ghost"
                    aria-label={`Edit block ${b.name}`}
                    onClick={() => {
                      onEditBlock(b);
                    }}
                  >
                    Edit
                  </Button>
                </div>
              ))}
              <button type="button" className="tile" onClick={onNewBlock}>
                <Icon name="plus" />
                New block…
              </button>
            </div>
          ) : null}
        </div>
      ) : null}
      {groups.map((grp) => {
        const isOpen = q.length > 0 || openGroups.has(grp.name);
        return (
          <div key={grp.name}>
            <button
              type="button"
              className={`ff-cat${isOpen ? " open" : ""}`}
              aria-expanded={isOpen}
              onClick={() => {
                toggle(grp.name);
              }}
            >
              <Icon name="chevron" />
              <span>{grp.name}</span>
              <span className="c">{String(grp.items.length)}</span>
            </button>
            {isOpen ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 2, paddingLeft: "var(--sp-1)" }}>
                {grp.items.map((entry) => {
                  const later = entry.origin === "later";
                  return (
                    <button
                      key={entry.type}
                      type="button"
                      className={`tile${entry.origin === "scratch" ? " own" : ""}`}
                      aria-disabled={later || undefined}
                      tabIndex={later ? -1 : undefined}
                      title={later ? `${entry.title} — planned for a later milestone` : `Add ${entry.title}`}
                      onClick={() => {
                        if (!later) onAddLayer(entry);
                      }}
                    >
                      {later ? null : <Icon name="plus" />}
                      <span>{entry.title}</span>
                      {later ? <span className="edit-blk">later</span> : null}
                    </button>
                  );
                })}
              </div>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------------------- inspector (frame A & G)

const INIT_OPTIONS: InitKind[] = ["default", "xavier_uniform", "xavier_normal", "kaiming_normal", "normal_002", "zeros"];
const PRECISION_OPTIONS: PrecisionKind[] = ["inherit", "fp32", "fp16", "bf16"];
const LOSS_OPTIONS: LossKind[] = ["cross_entropy", "mse", "next_token", "contrastive", "bce", "l1", "huber", "none"];
const METRIC_OPTIONS: MetricKind[] = ["accuracy", "macro_f1", "rmse", "mae", "perplexity", "recall_at_5", "none"];

export function FreeformInspector({
  graph,
  selectedId,
  catalog,
  v2Defs,
  blocks,
  report,
  onChangeGraph,
  onSelectId,
  onRemoveNode,
  onEditBlock,
  onDetachBlock,
}: {
  graph: GraphV2;
  selectedId: string | null;
  catalog: CatalogEntryV2[];
  v2Defs: Record<string, Record<string, unknown>> | undefined;
  blocks: ModelBlockOut[];
  report: SpecReportV2 | null;
  onChangeGraph: (next: GraphV2) => void;
  onSelectId: (id: string | null) => void;
  onRemoveNode: (id: string) => void;
  onEditBlock: (block: ModelBlockOut) => void;
  onDetachBlock: (nodeId: string) => void;
}) {
  if (!selectedId) {
    return (
      <>
        <header>Inspector</header>
        <div className="ff-insp">
          <p className="note">Select a node on the canvas or list to edit its fields, ports, and advanced settings. Press <kbd>/</kbd> to search layers.</p>
        </div>
      </>
    );
  }

  // Input node selected
  if (selectedId in graph.inputs) {
    const inp = graph.inputs[selectedId];
    if (!inp) return null;
    return (
      <>
        <header>
          <span className="mono">{selectedId}</span> · Input
        </header>
        <div className="ff-insp">
          <div className="field">
            <label><span className="mono">kind</span><span className="type">enum</span></label>
            <select
              className="select mono"
              aria-label="Input kind"
              value={inp.kind}
              onChange={(e) => {
                onChangeGraph({
                  ...graph,
                  inputs: { ...graph.inputs, [selectedId]: { ...inp, kind: e.target.value as typeof inp.kind } },
                });
              }}
            >
              <option value="image">image</option>
              <option value="tokens">tokens</option>
              <option value="vector">vector</option>
              <option value="sequence">sequence</option>
              <option value="tensor">tensor</option>
            </select>
          </div>
          <div className="field">
            <label><span className="mono">source</span><span className="type">str</span></label>
            <input
              className="input mono"
              aria-label="Input source"
              value={inp.source ?? ""}
              onChange={(e) => {
                onChangeGraph({
                  ...graph,
                  inputs: { ...graph.inputs, [selectedId]: { ...inp, source: e.target.value || null } },
                });
              }}
            />
          </div>
          {inp.kind === "tokens" ? (
            <div className="field">
              <label><span className="mono">vocab</span><span className="type">int</span></label>
              <input
                className="input mono"
                type="number"
                aria-label="Input vocab"
                value={inp.vocab ?? ""}
                onChange={(e) => {
                  const v = e.target.value ? Number(e.target.value) : null;
                  onChangeGraph({
                    ...graph,
                    inputs: { ...graph.inputs, [selectedId]: { ...inp, vocab: v } },
                  });
                }}
              />
            </div>
          ) : null}
        </div>
      </>
    );
  }

  const node = graph.nodes.find((n) => n.id === selectedId);
  if (!node) return null;
  const nodeRep: NodeReportV2 | undefined = report?.nodes.find((n) => n.id === node.id);
  const adv = { ...DEFAULT_ADVANCED, ...(node.advanced ?? {}) };
  const otherLayerNodes = graph.nodes.filter((n) => n.id !== node.id && n.layer);
  const linkedOutEntry = Object.entries(graph.outputs).find(([, o]) => o.source === node.id);

  function setAdv(patch: Partial<typeof adv>) {
    if (!node) return;
    onChangeGraph({
      ...graph,
      nodes: graph.nodes.map((n) => (n.id === node.id ? { ...n, advanced: { ...adv, ...patch } } : n)),
    });
  }

  if (node.block) {
    const blkCall = node.block;
    const saved = blocks.find((b) => b.id === blkCall.block_id) ?? blocks.find((b) => b.name === blkCall.name);
    const bdef = saved?.spec ?? graph.blocks[blkCall.name];
    return (
      <>
        <header>
          <span className="mono">{node.id}</span> · {blkCall.name}
          <span className="spacer" />
          <Button size="sm" variant="ghost" onClick={() => { onRemoveNode(node.id); }}>
            <Icon name="x" />
            Remove
          </Button>
        </header>
        <div className="ff-insp">
          <div className="field">
            <label htmlFor="ff-node-name"><span className="mono">name</span><span className="type">str</span></label>
            <input
              id="ff-node-name"
              className="input mono"
              defaultValue={node.id}
              key={node.id}
              onBlur={(e) => {
                const next = renameNodeV2(graph, node.id, e.target.value);
                if (next !== graph) {
                  onChangeGraph(next);
                  onSelectId(e.target.value.trim());
                }
              }}
            />
          </div>
          <div className="ff-g2">
            <div className="field">
              <label htmlFor="ff-repeat"><span className="mono">repeat</span><span className="type">int</span></label>
              <input
                id="ff-repeat"
                className="input mono"
                type="number"
                min={1}
                max={96}
                value={blkCall.repeat}
                onChange={(e) => {
                  const rep = Math.max(1, Math.min(96, Number(e.target.value) || 1));
                  onChangeGraph({
                    ...graph,
                    nodes: graph.nodes.map((n) =>
                      n.id === node.id && n.block ? { ...n, block: { ...n.block, repeat: rep } } : n,
                    ),
                  });
                }}
              />
            </div>
            <div className="field">
              <label htmlFor="ff-share-rep"><span className="mono">share_across_repeats</span><span className="type">bool</span></label>
              <select
                id="ff-share-rep"
                className="select mono"
                value={blkCall.share_across_repeats ? "on" : "off"}
                onChange={(e) => {
                  onChangeGraph({
                    ...graph,
                    nodes: graph.nodes.map((n) =>
                      n.id === node.id && n.block
                        ? { ...n, block: { ...n.block, share_across_repeats: e.target.value === "on" } }
                        : n,
                    ),
                  });
                }}
              >
                <option value="off">off</option>
                <option value="on">on</option>
              </select>
            </div>
          </div>
          {bdef?.params.map((p) => {
            const curVal = blkCall.args[p.name] ?? p.default;
            const textVal =
              typeof curVal === "string" || typeof curVal === "number" || typeof curVal === "boolean"
                ? String(curVal)
                : "";
            return (
              <div className="field" key={p.name}>
                <label><span className="mono">{p.name}</span><span className="type">{p.type}</span></label>
                <input
                  className="input mono"
                  value={textVal}
                  onChange={(e) => {
                    const raw = e.target.value;
                    const parsed = p.type === "int" ? Number(raw) : p.type === "float" ? Number(raw) : raw;
                    onChangeGraph({
                      ...graph,
                      nodes: graph.nodes.map((n) =>
                        n.id === node.id && n.block
                          ? { ...n, block: { ...n.block, args: { ...n.block.args, [p.name]: parsed } } }
                          : n,
                      ),
                    });
                  }}
                />
              </div>
            );
          })}
          <div style={{ display: "flex", gap: "var(--sp-2)", flexWrap: "wrap" }}>
            {saved ? (
              <Button size="sm" onClick={() => { onEditBlock(saved); }}>
                <Icon name="layers" />
                Edit block…
              </Button>
            ) : null}
            {blkCall.block_id ? (
              <Button size="sm" variant="ghost" onClick={() => { onDetachBlock(node.id); }}>
                Detach
              </Button>
            ) : (
              <Badge>detached inline</Badge>
            )}
          </div>
          <div className="io">
            <span>out <b>{nodeRep?.shape_text ?? "?"}</b></span>
            <span><b>{nodeRep?.parameters !== null && nodeRep?.parameters !== undefined ? count(nodeRep.parameters) : "–"}</b> parameters</span>
          </div>
        </div>
      </>
    );
  }

  const ltype = node.layer?.type ?? "";
  const meta = catalog.find((c) => c.type === ltype);
  const schemaInfo = layerFormSchema(v2Defs, ltype);
  const values = Object.fromEntries(Object.entries(node.layer ?? {}).filter(([k]) => k !== "type"));

  return (
    <>
      <header>
        <span className="mono">{node.id}</span> · {meta?.title ?? ltype}
        <span className="spacer" />
        <Button size="sm" variant="ghost" onClick={() => { onRemoveNode(node.id); }}>
          <Icon name="x" />
          Remove
        </Button>
      </header>
      <div className="ff-insp">
        <div className="field">
          <label htmlFor="ff-node-name"><span className="mono">name</span><span className="type">str</span></label>
          <input
            id="ff-node-name"
            className="input mono"
            defaultValue={node.id}
            key={node.id}
            onBlur={(e) => {
              const next = renameNodeV2(graph, node.id, e.target.value);
              if (next !== graph) {
                onChangeGraph(next);
                onSelectId(e.target.value.trim());
              }
            }}
          />
          <small>Unique; used in the code and logs.</small>
        </div>

        {schemaInfo && Object.keys(schemaInfo.form.properties ?? {}).length > 0 ? (
          <SchemaForm
            key={`${node.id}:${ltype}`}
            schema={schemaInfo.form}
            values={values}
            onChange={(next) => {
              const updated: Record<string, unknown> = { type: ltype };
              for (const [k, v] of Object.entries(next)) {
                if (v !== undefined && v !== null && v !== "") updated[k] = v;
              }
              onChangeGraph({
                ...graph,
                nodes: graph.nodes.map((n) => (n.id === node.id ? { ...n, layer: updated as NodeV2["layer"] } : n)),
              });
            }}
          />
        ) : null}

        <div className="pal-grp">Advanced</div>
        <div className="ff-g2">
          <div className="field">
            <label htmlFor="ff-adv-init"><span className="mono">init</span><span className="type">enum</span></label>
            <select
              id="ff-adv-init"
              className="select mono"
              value={adv.init}
              onChange={(e) => { setAdv({ init: e.target.value as InitKind }); }}
            >
              {INIT_OPTIONS.map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
          </div>
          <div className="field">
            <label htmlFor="ff-adv-freeze"><span className="mono">freeze</span><span className="type">bool</span></label>
            <select
              id="ff-adv-freeze"
              className="select mono"
              value={adv.freeze ? "on" : "off"}
              onChange={(e) => { setAdv({ freeze: e.target.value === "on" }); }}
            >
              <option value="off">off</option>
              <option value="on">on</option>
            </select>
          </div>
        </div>
        <div className="ff-g2">
          <div className="field">
            <label htmlFor="ff-adv-share"><span className="mono">share_weights_with</span><span className="type">node</span></label>
            <select
              id="ff-adv-share"
              className="select mono"
              value={adv.share_weights_with ?? ""}
              onChange={(e) => { setAdv({ share_weights_with: e.target.value || null }); }}
            >
              <option value="">—</option>
              {otherLayerNodes.map((other) => (
                <option key={other.id} value={other.id}>{other.id}</option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="ff-adv-prec"><span className="mono">precision</span><span className="type">enum</span></label>
            <select
              id="ff-adv-prec"
              className="select mono"
              value={adv.precision}
              onChange={(e) => { setAdv({ precision: e.target.value as PrecisionKind }); }}
            >
              {PRECISION_OPTIONS.map((p) => <option key={p} value={p}>{p}</option>)}
            </select>
          </div>
        </div>

        {linkedOutEntry ? (
          <>
            <div className="pal-grp">Output &amp; loss</div>
            <OutputFields
              outName={linkedOutEntry[0]}
              out={linkedOutEntry[1]}
              onChange={(updated) => {
                onChangeGraph({ ...graph, outputs: { ...graph.outputs, [linkedOutEntry[0]]: updated } });
              }}
            />
          </>
        ) : null}

        <div className="io">
          {Object.entries(nodeRep?.inputs ?? {}).map(([port, srcs]) => (
            <span key={port}>
              {port} from <b>{srcs.join(", ")}</b>
            </span>
          ))}
          <span>out <b>{nodeRep?.shape_text ?? "?"}</b></span>
          <span>
            <b>{nodeRep?.parameters !== null && nodeRep?.parameters !== undefined ? count(nodeRep.parameters) : "–"}</b> trainable
            {nodeRep?.frozen_parameters ? ` · ${count(nodeRep.frozen_parameters)} frozen` : ""}
          </span>
        </div>
      </div>
    </>
  );
}

function OutputFields({ outName, out, onChange }: { outName: string; out: OutputSpecV2; onChange: (next: OutputSpecV2) => void }) {
  return (
    <div className="ff-g2">
      <div className="field">
        <label><span className="mono">loss ({outName})</span></label>
        <select
          className="select mono"
          aria-label={`Loss for ${outName}`}
          value={out.loss}
          onChange={(e) => { onChange({ ...out, loss: e.target.value as LossKind }); }}
        >
          {LOSS_OPTIONS.map((l) => <option key={l} value={l}>{l}</option>)}
        </select>
      </div>
      <div className="field">
        <label><span className="mono">weight</span></label>
        <input
          className="input mono"
          type="number"
          step="0.1"
          min="0.01"
          aria-label={`Weight for ${outName}`}
          value={out.weight}
          onChange={(e) => { onChange({ ...out, weight: Math.max(0.01, Number(e.target.value) || 1.0) }); }}
        />
      </div>
      <div className="field">
        <label><span className="mono">target</span></label>
        <input
          className="input mono"
          aria-label={`Target for ${outName}`}
          value={out.target}
          onChange={(e) => { onChange({ ...out, target: e.target.value || "label" }); }}
        />
      </div>
      <div className="field">
        <label><span className="mono">metric</span></label>
        <select
          className="select mono"
          aria-label={`Metric for ${outName}`}
          value={out.metric}
          onChange={(e) => { onChange({ ...out, metric: e.target.value as MetricKind }); }}
        >
          {METRIC_OPTIONS.map((m) => <option key={m} value={m}>{m}</option>)}
        </select>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------- list view (keyboard path)

export function FreeformListView({
  graph,
  views,
  selected,
  onSelect,
  onChange,
  onRemove,
}: {
  graph: GraphV2;
  views: FreeformNodeView[];
  selected: string | null;
  onSelect: (id: string) => void;
  onChange: (next: GraphV2) => void;
  onRemove: (id: string) => void;
}) {
  const byId = new Map(views.map((v) => [v.id, v]));
  const allSources = useMemo(() => {
    const list: string[] = [...Object.keys(graph.inputs)];
    for (const v of views) {
      if (v.kind === "input") continue;
      if (v.outputPorts.length <= 1) list.push(v.id);
      else for (const p of v.outputPorts) list.push(`${v.id}.${p}`);
    }
    return list;
  }, [graph.inputs, views]);

  return (
    <div className="ff-list-wrap">
      <div className="table-wrap">
        <table className="t" aria-label="Model nodes in order">
          <thead>
            <tr>
              <th>ID</th>
              <th>Type</th>
              <th>Port inputs</th>
              <th>Output</th>
              <th className="r">Parameters</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {Object.keys(graph.inputs).map((inpId) => {
              const v = byId.get(inpId);
              return (
                <tr key={inpId} aria-selected={selected === inpId} tabIndex={0} onClick={() => { onSelect(inpId); }}>
                  <td className="id">{inpId}</td>
                  <td style={{ color: "var(--text-muted)" }}>input · {v?.detail}</td>
                  <td>—</td>
                  <td className="id">{v?.shape}</td>
                  <td className="r">—</td>
                  <td />
                </tr>
              );
            })}
            {graph.nodes.map((node) => {
              const v = byId.get(node.id);
              const ports = v?.inputPorts.length ? v.inputPorts : ["in"];
              const candidates = allSources.filter((s) => s !== node.id && !s.startsWith(`${node.id}.`));
              return (
                <tr
                  key={node.id}
                  aria-selected={selected === node.id}
                  tabIndex={0}
                  onClick={() => { onSelect(node.id); }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") onSelect(node.id);
                    if (e.key === "Delete") onRemove(node.id);
                  }}
                >
                  <td className="id">{node.id}</td>
                  <td>
                    {v?.title ?? ""}
                    {v?.repeat && v.repeat > 1 ? <> <Badge>× {String(v.repeat)}</Badge></> : null}
                    {v?.problem ? <> <Badge tone="err">{v.problem.code}</Badge></> : null}
                  </td>
                  <td>
                    <div className="ff-port-list" onClick={(e) => { e.stopPropagation(); }}>
                      {ports.map((port) => {
                        const current = graph.edges
                          .filter((e) => e.dst === node.id && e.dst_port === port)
                          .map((e) => (e.src_port === "out" ? e.src : `${e.src}.${e.src_port}`));
                        return (
                          <label key={port} className="ff-port-row">
                            <span>{port}</span>
                            <select
                              className="select mono"
                              aria-label={`${node.id} port ${port}`}
                              value={current[0] ?? ""}
                              onChange={(ev) => {
                                onChange(setPortEdgesV2(graph, node.id, port, ev.target.value ? [ev.target.value] : []));
                              }}
                            >
                              <option value="">—</option>
                              {candidates.map((src) => (
                                <option key={src} value={src}>{src}</option>
                              ))}
                            </select>
                          </label>
                        );
                      })}
                    </div>
                  </td>
                  <td className="id">{v?.shape}</td>
                  <td className="r">{v?.parameters || "–"}</td>
                  <td className="acts-cell">
                    <Button
                      size="sm"
                      variant="ghost"
                      aria-label={`Remove ${node.id}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        onRemove(node.id);
                      }}
                    >
                      <Icon name="x" />
                    </Button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <section className="card" aria-label="Outputs and losses">
        <header>
          <span>Outputs and losses</span>
          <Badge>BUILD-2.9</Badge>
          <span className="spacer" />
          <Button
            size="sm"
            disabled={graph.nodes.length === 0}
            onClick={() => {
              const lastNode = graph.nodes[graph.nodes.length - 1]?.id ?? Object.keys(graph.inputs)[0] ?? "";
              let idx = Object.keys(graph.outputs).length + 1;
              while (`out_${String(idx)}` in graph.outputs) idx += 1;
              const name = `out_${String(idx)}`;
              onChange({
                ...graph,
                outputs: {
                  ...graph.outputs,
                  [name]: { source: lastNode, source_port: "out", loss: "mse", target: "target", weight: 1.0, metric: "rmse" },
                },
              });
            }}
          >
            <Icon name="plus" />
            Add output
          </Button>
        </header>
        <div className="table-wrap">
          <table className="t">
            <thead>
              <tr>
                <th>Output</th>
                <th>Source node</th>
                <th>Loss</th>
                <th>Target</th>
                <th className="r">Weight</th>
                <th>Metric</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {Object.entries(graph.outputs).map(([name, out]) => (
                <tr key={name}>
                  <td className="id">{name}</td>
                  <td>
                    <select
                      className="select mono"
                      aria-label={`Source of output ${name}`}
                      value={out.source}
                      onChange={(e) => {
                        onChange({ ...graph, outputs: { ...graph.outputs, [name]: { ...out, source: e.target.value } } });
                      }}
                    >
                      {graph.nodes.map((n) => (
                        <option key={n.id} value={n.id}>{n.id}</option>
                      ))}
                      {!graph.nodes.some((n) => n.id === out.source) ? <option value={out.source}>{out.source}</option> : null}
                    </select>
                  </td>
                  <td>
                    <select
                      className="select mono"
                      aria-label={`Loss of output ${name}`}
                      value={out.loss}
                      onChange={(e) => {
                        onChange({ ...graph, outputs: { ...graph.outputs, [name]: { ...out, loss: e.target.value as LossKind } } });
                      }}
                    >
                      {LOSS_OPTIONS.map((l) => <option key={l} value={l}>{l}</option>)}
                    </select>
                  </td>
                  <td>
                    <input
                      className="input mono"
                      style={{ height: "var(--h-sm)", width: 110 }}
                      aria-label={`Target of output ${name}`}
                      value={out.target}
                      onChange={(e) => {
                        onChange({ ...graph, outputs: { ...graph.outputs, [name]: { ...out, target: e.target.value } } });
                      }}
                    />
                  </td>
                  <td className="r">
                    <input
                      className="input mono"
                      type="number"
                      step="0.1"
                      min="0.01"
                      style={{ height: "var(--h-sm)", width: 72 }}
                      aria-label={`Weight of output ${name}`}
                      value={out.weight}
                      onChange={(e) => {
                        onChange({
                          ...graph,
                          outputs: { ...graph.outputs, [name]: { ...out, weight: Math.max(0.01, Number(e.target.value) || 1.0) } },
                        });
                      }}
                    />
                  </td>
                  <td>
                    <select
                      className="select mono"
                      aria-label={`Metric of output ${name}`}
                      value={out.metric}
                      onChange={(e) => {
                        onChange({ ...graph, outputs: { ...graph.outputs, [name]: { ...out, metric: e.target.value as MetricKind } } });
                      }}
                    >
                      {METRIC_OPTIONS.map((m) => <option key={m} value={m}>{m}</option>)}
                    </select>
                  </td>
                  <td className="acts-cell">
                    {Object.keys(graph.outputs).length > 1 ? (
                      <Button
                        size="sm"
                        variant="ghost"
                        aria-label={`Remove output ${name}`}
                        onClick={() => {
                          const nextOuts = Object.fromEntries(
                            Object.entries(graph.outputs).filter(([k]) => k !== name),
                          );
                          onChange({ ...graph, outputs: nextOuts });
                        }}
                      >
                        <Icon name="x" />
                      </Button>
                    ) : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

// ---------------------------------------------------------------------------- problems with one-click fixes (frame E)

export function FreeformProblemList({
  problems,
  trainProblems,
  onSelect,
  onApplyFix,
  fixing,
}: {
  problems: ProblemV2[];
  trainProblems: ProblemV2[];
  onSelect: (id: string) => void;
  onApplyFix: (fix: GraphFixV2) => void;
  fixing: boolean;
}) {
  const all = [...problems, ...trainProblems];
  if (all.length === 0) return null;
  return (
    <section className="problems" aria-labelledby="ff-problems-head">
      <header id="ff-problems-head">
        <Icon name="alert" />
        {all.length === 1 ? "1 problem" : `${String(all.length)} problems`}
        <span>· training is disabled until they are fixed</span>
      </header>
      {all.map((p, idx) => (
        <div className="prob" key={`${p.node_id ?? ""}:${p.code}:${String(idx)}`}>
          <Icon name="alert" />
          <span>
            {p.node_id ? (
              <>
                <button type="button" className="link" onClick={() => { onSelect(p.node_id ?? ""); }}>
                  {p.node_id}{p.port ? ` · ${p.port}` : ""}
                </button>{" "}
                {p.message.startsWith(`${p.node_id}:`) ? p.message.slice(p.node_id.length + 1).trim() : p.message}
              </>
            ) : (
              p.message
            )}
          </span>
          <span className="code">{p.code}</span>
          {p.fixes.length > 0 ? (
            <span className="ff-fix">
              {p.fixes.map((fix) => (
                <Button
                  key={`${fix.kind}:${fix.label}`}
                  size="sm"
                  disabled={fixing}
                  onClick={() => {
                    onApplyFix(fix);
                  }}
                >
                  {fix.label}
                </Button>
              ))}
            </span>
          ) : null}
        </div>
      ))}
    </section>
  );
}

// ---------------------------------------------------------------------------- summary bar (frame A)

const OPTIMIZERS: { value: Optimizer; label: string }[] = [
  { value: "adam", label: "AdamW" },
  { value: "sgd_momentum", label: "SGD + momentum" },
  { value: "sgd", label: "SGD" },
];

export function FreeformSummaryBar({
  graph,
  report,
  optimizer,
  onOptimizer,
  isFetching,
}: {
  graph: GraphV2;
  report: SpecReportV2 | null;
  optimizer: Optimizer;
  onOptimizer: (o: Optimizer) => void;
  isFetching: boolean;
}) {
  const memory = report?.memory ?? null;
  const total = memory ? memory.total_bytes : 0;
  const part = (n: number): CSSProperties => ({ width: total ? `${String((100 * n) / total)}%` : "0%" });
  const optLabel = OPTIMIZERS.find((o) => o.value === optimizer)?.label ?? optimizer;
  const problemCount = (report?.problems.length ?? 0) + (report?.train_problems.length ?? 0);
  const inputCount = Object.keys(graph.inputs).length;
  const lossCount = Object.values(graph.outputs).filter((o) => o.loss !== "none").length;

  return (
    <div className="sumbar" role="status" aria-live="polite">
      {report?.trainable_parameters !== null && report?.trainable_parameters !== undefined && memory ? (
        <>
          <span><span className="big">{count(report.trainable_parameters)}</span> trainable</span>
          {report.active_parameters !== null && report.active_parameters < report.trainable_parameters ? (
            <span className="key">active a token {count(report.active_parameters)}</span>
          ) : null}
          {report.frozen_parameters > 0 ? (
            <span className="key">{count(report.frozen_parameters)} frozen</span>
          ) : null}
          <span className="key">{String(inputCount)} {inputCount === 1 ? "input" : "inputs"} · {String(lossCount)} {lossCount === 1 ? "loss" : "losses"}</span>
          <span className="sep" />
          <select
            className="select"
            aria-label="Optimizer for the estimate"
            value={optimizer}
            onChange={(e) => { onOptimizer(e.target.value as Optimizer); }}
          >
            {OPTIMIZERS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
          <span className="mem" aria-hidden="true">
            <i className="w" style={part(memory.weights_bytes)} />
            <i className="g" style={part(memory.gradients_bytes)} />
            <i className="o" style={part(memory.optimizer_bytes)} />
          </span>
          <span className="key w">weights {bytes(memory.weights_bytes)}</span>
          <span className="key g">gradients {bytes(memory.gradients_bytes)}</span>
          {memory.optimizer_bytes ? <span className="key o">{optLabel} {bytes(memory.optimizer_bytes)}</span> : null}
          <span className="mono" style={{ color: "var(--text-primary)" }}>= {bytes(memory.total_bytes)}</span>
        </>
      ) : (
        <span style={{ color: "var(--text-muted)" }}>— parameters · memory — until the problems are fixed</span>
      )}
      <span className="spacer" />
      {isFetching ? (
        <span className="ff-checking"><span className="spinner" aria-hidden="true" />Checking…</span>
      ) : null}
      {problemCount === 0 && report?.valid ? (
        <span className="pill completed"><Icon name="check" />No problems</span>
      ) : report?.buildable && !report.trainable ? (
        <span className="pill paused"><Icon name="alert" />Build only · {String(report.train_problems.length)} limit</span>
      ) : (
        <span className="pill failed"><Icon name="alert" />{problemCount === 1 ? "1 problem" : `${String(problemCount)} problems`}</span>
      )}
    </div>
  );
}
