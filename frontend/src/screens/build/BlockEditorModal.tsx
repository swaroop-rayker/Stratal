// Reusable block editor modal (SCR-08freeform_v1 frame B, BUILD-2.7).
import { useState } from "react";

import { useCreateBlock, useDeleteBlock, useUpdateBlock } from "../../api/builder";
import { Modal } from "../../components/Modal";
import { Badge, Button, Icon } from "../../components/ui";
import type { BlockDefV2, BlockParamV2, CatalogEntryV2, ModelBlockOut, NodeV2 } from "../../lib/graph_v2";
import { defaultLayerV2 } from "./FreeformParts";

const EMPTY_BLOCK: BlockDefV2 = {
  params: [{ name: "hidden", type: "int", default: 128, min: 1, max: 4096 }],
  inputs: ["x"],
  outputs: ["y"],
  nodes: [
    { id: "norm", layer: { type: "layer_norm" } },
    { id: "fc", layer: { type: "linear", out_features: { $param: "hidden" } } },
    { id: "act", layer: { type: "gelu" } },
  ],
  edges: [
    { src: "x", src_port: "out", dst: "norm", dst_port: "in" },
    { src: "norm", src_port: "out", dst: "fc", dst_port: "in" },
    { src: "fc", src_port: "out", dst: "act", dst_port: "in" },
    { src: "act", src_port: "out", dst: "y", dst_port: "in" },
  ],
};

export function BlockEditorModal({
  open,
  block,
  initialSpec,
  catalog,
  v2Defs,
  onClose,
  onSaved,
}: {
  open: boolean;
  block: ModelBlockOut | null;
  initialSpec?: BlockDefV2 | null;
  catalog: CatalogEntryV2[];
  v2Defs: Record<string, Record<string, unknown>> | undefined;
  onClose: () => void;
  onSaved?: (saved: ModelBlockOut) => void;
}) {
  const create = useCreateBlock();
  const update = useUpdateBlock();
  const remove = useDeleteBlock();
  const [name, setName] = useState(block?.name ?? "MyBlock");
  const [description, setDescription] = useState(block?.description ?? "");
  const [spec, setSpec] = useState<BlockDefV2>(() => structuredClone(block?.spec ?? initialSpec ?? EMPTY_BLOCK));
  const [newParamName, setNewParamName] = useState("");
  const [newParamDefault, setNewParamDefault] = useState("64");
  const [addLayerType, setAddLayerType] = useState("linear");

  const activeError = create.error ?? update.error ?? remove.error;
  const errDetail =
    activeError && "problem" in activeError
      ? (activeError as { problem: { detail: string } }).problem.detail
      : null;

  function addParam() {
    const trimmed = newParamName.trim().toLowerCase();
    if (!/^[a-z][a-z0-9_]{0,31}$/.test(trimmed)) return;
    if (spec.params.some((p) => p.name === trimmed)) return;
    const param: BlockParamV2 = { name: trimmed, type: "int", default: Number(newParamDefault) || 64 };
    setSpec({ ...spec, params: [...spec.params, param] });
    setNewParamName("");
  }

  function appendLayer() {
    const idBase = addLayerType.slice(0, 8);
    let idx = spec.nodes.length + 1;
    while (spec.nodes.some((n) => n.id === `${idBase}_${String(idx)}`)) idx += 1;
    const id = `${idBase}_${String(idx)}`;
    const prev = spec.nodes[spec.nodes.length - 1]?.id ?? spec.inputs[0] ?? "x";
    const outName = spec.outputs[0] ?? "y";
    const edges = spec.edges.filter((e) => !(e.src === prev && e.dst === outName));
    edges.push({ src: prev, src_port: "out", dst: id, dst_port: "in" });
    edges.push({ src: id, src_port: "out", dst: outName, dst_port: "in" });
    const nextNode: NodeV2 = { id, layer: defaultLayerV2(v2Defs, addLayerType) as NodeV2["layer"] };
    setSpec({ ...spec, nodes: [...spec.nodes, nextNode], edges });
  }

  function removeInner(id: string) {
    const ins = spec.edges.filter((e) => e.dst === id);
    const outs = spec.edges.filter((e) => e.src === id);
    const edges = spec.edges.filter((e) => e.src !== id && e.dst !== id);
    if (ins[0]) {
      for (const o of outs) edges.push({ ...ins[0], dst: o.dst, dst_port: o.dst_port });
    }
    setSpec({ ...spec, nodes: spec.nodes.filter((n) => n.id !== id), edges });
  }

  function save() {
    if (block) {
      update.mutate(
        { id: block.id, name: name.trim(), description, spec },
        { onSuccess: (res) => { onSaved?.(res); onClose(); } },
      );
    } else {
      create.mutate(
        { name: name.trim(), description, spec },
        { onSuccess: (res) => { onSaved?.(res); onClose(); } },
      );
    }
  }

  const activeLayers = catalog.filter((c) => c.origin !== "later");
  const busy = create.isPending || update.isPending || remove.isPending;

  return (
    <Modal
      open={open}
      onOpenChange={(o) => { if (!o) onClose(); }}
      title={block ? `Block: ${block.name}` : "New reusable block"}
      width={720}
      footer={
        <>
          {block ? (
            <Button
              variant="danger"
              disabled={busy}
              onClick={() => {
                remove.mutate({ id: block.id, detach: block.usages.length > 0 }, { onSuccess: onClose });
              }}
            >
              {block.usages.length > 0 ? "Detach & delete" : "Delete"}
            </Button>
          ) : null}
          <span className="spacer" />
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={busy || !name.trim()} onClick={save}>
            {block ? "Save block" : "Create block"}
          </Button>
        </>
      }
    >
      <div style={{ display: "flex", flexDirection: "column", gap: "var(--sp-3)" }}>
        {errDetail ? (
          <div className="callout err" role="alert">
            <Icon name="alert" />
            <span>{errDetail}</span>
          </div>
        ) : null}
        <div className="ff-g2">
          <div className="field">
            <label htmlFor="blk-name"><span className="mono">name</span></label>
            <input id="blk-name" className="input mono" value={name} onChange={(e) => { setName(e.target.value); }} />
          </div>
          <div className="field">
            <label htmlFor="blk-desc"><span className="mono">description</span></label>
            <input id="blk-desc" className="input" value={description} onChange={(e) => { setDescription(e.target.value); }} />
          </div>
        </div>

        <section className="card">
          <header>
            <span>Inside the block</span>
            <span className="spacer" />
            <select
              className="select mono"
              aria-label="Layer to append to block"
              value={addLayerType}
              onChange={(e) => { setAddLayerType(e.target.value); }}
            >
              {activeLayers.map((c) => <option key={c.type} value={c.type}>{c.title}</option>)}
            </select>
            <Button size="sm" onClick={appendLayer}><Icon name="plus" />Add</Button>
          </header>
          <div className="table-wrap">
            <table className="t dense">
              <thead>
                <tr><th>Node</th><th>Layer / Block</th><th /></tr>
              </thead>
              <tbody>
                {spec.nodes.map((n) => (
                  <tr key={n.id}>
                    <td className="id">{n.id}</td>
                    <td className="mono">{n.layer ? JSON.stringify(n.layer) : `${n.block?.name ?? ""} ×${String(n.block?.repeat ?? 1)}`}</td>
                    <td className="acts-cell">
                      <Button size="sm" variant="ghost" aria-label={`Remove ${n.id}`} onClick={() => { removeInner(n.id); }}>
                        <Icon name="x" />
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <header>
            <span>Exposed parameters</span>
            <Badge>BUILD-2.7</Badge>
          </header>
          <div className="table-wrap">
            <table className="t dense">
              <thead>
                <tr><th>Parameter</th><th>Type</th><th>Default</th><th /></tr>
              </thead>
              <tbody>
                {spec.params.map((p) => (
                  <tr key={p.name}>
                    <td className="id">{`{${p.name}}`}</td>
                    <td>{p.type}</td>
                    <td className="mono">{typeof p.default === "string" || typeof p.default === "number" || typeof p.default === "boolean" ? String(p.default) : ""}</td>
                    <td className="acts-cell">
                      <Button
                        size="sm"
                        variant="ghost"
                        aria-label={`Remove parameter ${p.name}`}
                        onClick={() => { setSpec({ ...spec, params: spec.params.filter((x) => x.name !== p.name) }); }}
                      >
                        <Icon name="x" />
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div style={{ display: "flex", gap: "var(--sp-2)", marginTop: "var(--sp-2)" }}>
            <input
              className="input mono"
              placeholder="param name (e.g. heads)"
              aria-label="New parameter name"
              value={newParamName}
              onChange={(e) => { setNewParamName(e.target.value); }}
            />
            <input
              className="input mono"
              style={{ width: 96 }}
              placeholder="default"
              aria-label="New parameter default"
              value={newParamDefault}
              onChange={(e) => { setNewParamDefault(e.target.value); }}
            />
            <Button size="sm" onClick={addParam}><Icon name="plus" />Expose</Button>
          </div>
        </section>

        {block ? (
          <section className="card">
            <header><span>Where it is used</span></header>
            {block.usages.length === 0 ? (
              <span className="note">Not referenced by any saved template or block yet.</span>
            ) : (
              <span className="note">
                Used by{" "}
                {block.usages.map((u) => `${u.name} (${u.node_ids.join(", ")})`).join(", ")}.
                Changing the block updates every linked spec; <b>Detach</b> makes an inline copy.
              </span>
            )}
          </section>
        ) : null}
      </div>
    </Modal>
  );
}
