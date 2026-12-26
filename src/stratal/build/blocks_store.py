"""Reusable model blocks in PostgreSQL and pure-Python block snapshotting (BUILD-2.7, ADR-0029 §4).

Drafts and saved templates may reference blocks live by ``block_id`` so editing a block
propagates to every draft referencing it. Before training (``POST /jobs``) or spec export
(``BUILD-2.10``), :func:`resolve_and_snapshot_blocks` inlines all referenced blocks into
``spec.blocks`` and strips ``block_id`` recursively so trained lineages and exported specs
remain immutable and self-contained (``INV-01``, ``REG-1.1``).
"""

import hashlib
import json
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

from sqlalchemy import select
from sqlalchemy.orm import Session

from stratal.build.spec_v2 import (
    MAX_BLOCK_DEPTH,
    BlockDef,
    BlockNodeV2,
    GraphSpecV2,
    NodeV2,
    canonical_v2,
    strip_block_ids,
    structure_hash_v2,
    topo_v2,
)
from stratal.core.errors import Conflict, NotFound, ValidationFailed
from stratal.db.models import ModelBlock, ModelTemplate
from stratal.mon.events import utc_now

BLOCK_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")


@dataclass(frozen=True)
class BlockUsage:
    kind: Literal["template", "block"]
    id: str
    name: str
    node_ids: tuple[str, ...]


# ---------------------------------------------------------------------------- canonical & hash


def canonical_block(block: BlockDef) -> BlockDef:
    """Canonical form of a ``BlockDef``: nodes topologically sorted, edges sorted, params kept."""
    node_ids = [n.id for n in block.nodes]
    input_names = set(block.inputs)
    order, stuck = topo_v2(node_ids, block.edges, input_names)
    sequence = order + sorted(stuck)
    rank: dict[str, int] = {name: -1 for name in input_names}
    for i, nid in enumerate(sequence):
        rank[nid] = i
    by_id = {n.id: n for n in block.nodes}
    unique_edges = list(dict.fromkeys(block.edges))
    edges = sorted(
        unique_edges,
        key=lambda e: (
            rank.get(e.src, 10**6),
            e.src,
            e.src_port,
            rank.get(e.dst, 10**6),
            e.dst,
            e.dst_port,
        ),
    )
    return block.model_copy(
        update={
            "nodes": [by_id[i] for i in sequence],
            "edges": edges,
            "output_sources": dict(sorted(block.output_sources.items())),
        }
    )


def block_structure_hash(block: BlockDef) -> str:
    """SHA-256 of canonical ``BlockDef`` (excluding live ``block_id`` links)."""
    body = strip_block_ids(canonical_block(block).model_dump(mode="json"))
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


# ---------------------------------------------------------------------------- snapshotting & detach


def _snapshot_block_def(
    bdef: BlockDef,
    resolver: Callable[[str], BlockDef | None] | None,
    collected: dict[str, BlockDef],
    *,
    depth: int,
    stack: frozenset[str],
) -> BlockDef:
    if depth > MAX_BLOCK_DEPTH:
        raise ValidationFailed(
            f"Block nesting exceeds the maximum depth of {MAX_BLOCK_DEPTH}.",
            suggested_action="Flatten nested blocks to depth 4 or less.",
        )
    new_nodes: list[BlockNodeV2] = []
    for n in bdef.nodes:
        if n.block is None:
            new_nodes.append(n)
            continue
        call = n.block
        if call.name in stack:
            raise ValidationFailed(
                f"Block '{call.name}' recursively references itself.",
                suggested_action="Remove the recursive block reference.",
            )
        target_def = _resolve_one(call.name, call.block_id, collected, resolver)
        if target_def is not None:
            collected[call.name] = _snapshot_block_def(
                target_def,
                resolver,
                collected,
                depth=depth + 1,
                stack=stack | {call.name},
            )
        new_nodes.append(n.model_copy(update={"block": call.model_copy(update={"block_id": None})}))
    return canonical_block(bdef.model_copy(update={"nodes": new_nodes}))


def _resolve_one(
    name: str,
    block_id: str | None,
    existing: dict[str, BlockDef],
    resolver: Callable[[str], BlockDef | None] | None,
) -> BlockDef | None:
    if block_id is not None:
        if resolver is not None:
            found = resolver(block_id)
            if found is None:
                raise ValidationFailed(
                    f"Block '{name}' ({block_id}) was not found in the block library.",
                    suggested_action="Detach the block or choose an existing block.",
                )
            return found
        if name not in existing:
            raise ValidationFailed(
                f"Block '{name}' ({block_id}) has no local definition and no library resolver.",
                suggested_action="Inline the block definition in 'blocks'.",
            )
    return existing.get(name)


def resolve_and_snapshot_blocks(
    spec: GraphSpecV2,
    resolver: Callable[[str], BlockDef | None] | None = None,
) -> GraphSpecV2:
    """Resolve all live ``block_id`` references into ``spec.blocks`` and strip ``block_id``
    recursively so trained runs and exports are immutable and self-contained (INV-01)."""
    collected: dict[str, BlockDef] = dict(spec.blocks)
    new_nodes: list[NodeV2] = []
    for n in spec.nodes:
        if n.block is None:
            new_nodes.append(n)
            continue
        call = n.block
        target_def = _resolve_one(call.name, call.block_id, collected, resolver)
        if target_def is None:
            raise ValidationFailed(
                f"Block '{call.name}' is not defined in this spec or block library.",
                suggested_action="Define the block or choose one from your block library.",
            )
        collected[call.name] = _snapshot_block_def(
            target_def,
            resolver,
            collected,
            depth=1,
            stack=frozenset({call.name}),
        )
        new_nodes.append(n.model_copy(update={"block": call.model_copy(update={"block_id": None})}))

    # Also strip any block_id left inside inline blocks not directly referenced at depth 1
    cleaned_blocks: dict[str, BlockDef] = {}
    for bname, bdef in sorted(collected.items()):
        cleaned_blocks[bname] = _snapshot_block_def(
            bdef,
            resolver,
            collected,
            depth=1,
            stack=frozenset({bname}),
        )
    return canonical_v2(spec.model_copy(update={"nodes": new_nodes, "blocks": cleaned_blocks}))


def detach_block_node(
    spec: GraphSpecV2,
    node_id: str,
    resolver: Callable[[str], BlockDef | None] | None = None,
) -> GraphSpecV2:
    """Inline the block referenced by ``node_id`` into ``spec.blocks`` and strip ``block_id``."""
    collected = dict(spec.blocks)
    new_nodes: list[NodeV2] = []
    found = False
    for n in spec.nodes:
        if n.id != node_id or n.block is None:
            new_nodes.append(n)
            continue
        found = True
        call = n.block
        target_def = _resolve_one(call.name, call.block_id, collected, resolver)
        if target_def is None:
            raise ValidationFailed(
                f"Block '{call.name}' could not be detached because it was not found."
            )
        collected[call.name] = _snapshot_block_def(
            target_def,
            resolver,
            collected,
            depth=1,
            stack=frozenset({call.name}),
        )
        new_nodes.append(n.model_copy(update={"block": call.model_copy(update={"block_id": None})}))
    if not found:
        raise NotFound(f"No block node {node_id!r} in this spec.")
    return spec.model_copy(update={"nodes": new_nodes, "blocks": collected})


# ---------------------------------------------------------------------------- database CRUD


def make_block_resolver(session: Session) -> Callable[[str], BlockDef | None]:
    """Return a cached resolver looking up ``model_blocks`` rows by ID."""
    cache: dict[str, BlockDef | None] = {}

    def resolve(block_id: str) -> BlockDef | None:
        if block_id not in cache:
            row = session.get(ModelBlock, block_id)
            cache[block_id] = BlockDef.model_validate(row.spec) if row is not None else None
        return cache[block_id]

    return resolve


def list_blocks(session: Session) -> list[ModelBlock]:
    return list(session.scalars(select(ModelBlock).order_by(ModelBlock.name)))


def get_block(session: Session, block_id: str) -> ModelBlock:
    block = session.get(ModelBlock, block_id)
    if block is None:
        raise NotFound(f"No model block {block_id!r}.")
    return block


def create_block(session: Session, *, name: str, description: str, spec: BlockDef) -> ModelBlock:
    _check_block_name(session, name, None)
    form = canonical_block(spec)
    row = ModelBlock(
        id=_new_id(),
        name=name,
        description=description,
        spec=form.model_dump(mode="json"),
        structure_hash=block_structure_hash(form),
    )
    session.add(row)
    session.flush()
    return row


def update_block(
    session: Session,
    block_id: str,
    *,
    name: str | None,
    description: str | None,
    spec: BlockDef | None,
) -> ModelBlock:
    row = get_block(session, block_id)
    if name is not None and name != row.name:
        _check_block_name(session, name, row.id)
        row.name = name
    if description is not None:
        row.description = description
    if spec is not None:
        form = canonical_block(spec)
        row.spec = form.model_dump(mode="json")
        row.structure_hash = block_structure_hash(form)
    row.updated_at = utc_now()
    session.flush()
    return row


def _nodes_referencing_block(nodes_raw: Any, block_id: str) -> list[str]:
    if not isinstance(nodes_raw, list):
        return []
    hits: list[str] = []
    for raw_item in cast(list[Any], nodes_raw):
        if not isinstance(raw_item, dict):
            continue
        item = cast(dict[str, Any], raw_item)
        raw_blk = item.get("block")
        if isinstance(raw_blk, dict):
            blk = cast(dict[str, Any], raw_blk)
            if blk.get("block_id") == block_id:
                hits.append(str(item.get("id", "")))
    return hits


def block_usages(session: Session, block_id: str) -> list[BlockUsage]:
    """List every saved template and block that holds a live ``block_id`` link to ``block_id``."""
    usages: list[BlockUsage] = []
    for tpl in session.scalars(select(ModelTemplate).order_by(ModelTemplate.name)):
        spec = tpl.spec
        if spec.get("spec_version") != 2:
            continue
        hits = _nodes_referencing_block(spec.get("nodes"), block_id)
        blocks_map = spec.get("blocks")
        if isinstance(blocks_map, dict):
            for raw_bdef in cast(dict[str, Any], blocks_map).values():
                if isinstance(raw_bdef, dict):
                    bdef_dict = cast(dict[str, Any], raw_bdef)
                    hits.extend(_nodes_referencing_block(bdef_dict.get("nodes"), block_id))
        if hits:
            usages.append(BlockUsage("template", tpl.id, tpl.name, tuple(hits)))

    for blk in session.scalars(select(ModelBlock).order_by(ModelBlock.name)):
        if blk.id == block_id:
            continue
        hits = _nodes_referencing_block(blk.spec.get("nodes"), block_id)
        if hits:
            usages.append(BlockUsage("block", blk.id, blk.name, tuple(hits)))
    return usages


def _detach_in_template(tpl: ModelTemplate, block: ModelBlock) -> None:
    spec = GraphSpecV2.model_validate(tpl.spec)
    bdef = BlockDef.model_validate(block.spec)
    collected = dict(spec.blocks)
    changed = False
    new_nodes: list[NodeV2] = []
    for n in spec.nodes:
        if n.block is not None and n.block.block_id == block.id:
            collected[n.block.name] = bdef
            new_nodes.append(
                n.model_copy(update={"block": n.block.model_copy(update={"block_id": None})})
            )
            changed = True
        else:
            new_nodes.append(n)
    new_blocks: dict[str, BlockDef] = {}
    for bname, inner in collected.items():
        inner_nodes: list[BlockNodeV2] = []
        for bn in inner.nodes:
            if bn.block is not None and bn.block.block_id == block.id:
                new_blocks[bn.block.name] = bdef
                inner_nodes.append(
                    bn.model_copy(update={"block": bn.block.model_copy(update={"block_id": None})})
                )
                changed = True
            else:
                inner_nodes.append(bn)
        new_blocks[bname] = inner.model_copy(update={"nodes": inner_nodes})
    if changed:
        updated = canonical_v2(spec.model_copy(update={"nodes": new_nodes, "blocks": new_blocks}))
        tpl.spec = updated.model_dump(mode="json")
        tpl.structure_hash = structure_hash_v2(updated)
        tpl.updated_at = utc_now()


def _detach_in_block(parent: ModelBlock, target: ModelBlock) -> None:
    bdef = BlockDef.model_validate(parent.spec)
    new_nodes: list[BlockNodeV2] = []
    changed = False
    for bn in bdef.nodes:
        if bn.block is not None and bn.block.block_id == target.id:
            new_nodes.append(
                bn.model_copy(update={"block": bn.block.model_copy(update={"block_id": None})})
            )
            changed = True
        else:
            new_nodes.append(bn)
    if changed:
        form = canonical_block(bdef.model_copy(update={"nodes": new_nodes}))
        parent.spec = form.model_dump(mode="json")
        parent.structure_hash = block_structure_hash(form)
        parent.updated_at = utc_now()


def delete_block(session: Session, block_id: str, *, detach: bool = False) -> None:
    row = get_block(session, block_id)
    usages = block_usages(session, block_id)
    if usages and not detach:
        names = ", ".join(f"{u.kind} '{u.name}'" for u in usages)
        raise Conflict(
            f"Block '{row.name}' is still used by {names}.",
            suggested_action="Detach the block in those specs first, or pass ?detach=true.",
        )
    if usages and detach:
        for u in usages:
            if u.kind == "template":
                tpl = session.get(ModelTemplate, u.id)
                if tpl is not None and not tpl.builtin:
                    _detach_in_template(tpl, row)
            elif u.kind == "block":
                parent = session.get(ModelBlock, u.id)
                if parent is not None:
                    _detach_in_block(parent, row)
    session.delete(row)


def block_view(block: ModelBlock, usages: list[BlockUsage] | None = None) -> dict[str, Any]:
    return {
        "id": block.id,
        "name": block.name,
        "description": block.description,
        "spec": block.spec,
        "structure_hash": block.structure_hash,
        "usages": [
            {"kind": u.kind, "id": u.id, "name": u.name, "node_ids": list(u.node_ids)}
            for u in (usages or [])
        ],
        "created_at": block.created_at,
        "updated_at": block.updated_at,
    }


def _new_id() -> str:
    return f"mb_{secrets.token_hex(6)}"


def _check_block_name(session: Session, name: str, own_id: str | None) -> None:
    if not BLOCK_NAME_RE.match(name):
        raise ValidationFailed(
            f"Block name {name!r} must start with a letter and use letters, digits or '_'.",
            suggested_action="Use a name like 'ImgBlock' or 'GatedFusion'.",
        )
    clash = session.scalar(select(ModelBlock).where(ModelBlock.name == name))
    if clash is not None and clash.id != own_id:
        raise Conflict(
            f"A block called {name!r} already exists.",
            suggested_action="Choose another name, or update that block.",
        )
