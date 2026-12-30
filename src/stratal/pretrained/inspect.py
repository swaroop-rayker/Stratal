"""Pure-Python header-only model inspector (REG-1.9, REG-1.10, ADR-0030).

Reads only safetensors JSON headers (<= 100 MiB), JSON configs (<= 10 MiB) and GGUF v2/v3
metadata/tensor tables (<= 100 MiB, skipping giant tokenizer arrays). Never loads weight
tensors, never executes Python code, and refuses pickle formats and symlink escapes (NFR-8).
"""

from __future__ import annotations

import json
import math
import re
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast

from pydantic import BaseModel, ConfigDict, Field

from stratal.build.arch_templates import (
    UNET_MULTS,
    DiagramColumn,
    DiagramGroup,
    DiagramItem,
    DiagramLink,
    DiagramNode,
    TemplateDiagram,
    build_template,
)
from stratal.build.spec_v2 import structure_hash_v2
from stratal.core.errors import (
    HeaderTooLarge,
    MalformedHeader,
    NotFound,
    PathOutsideRoot,
    PickleRefused,
)
from stratal.pretrained.catalog import PretrainedModel

MAX_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB (REG-1.9.AC1)
MAX_CONFIG_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_GGUF_TENSORS = 100_000
MAX_GGUF_KV = 4_096
MAX_GGUF_STR = 65_536
MAX_GGUF_ARRAY_STORE = 4_096

PICKLE_SUFFIXES: frozenset[str] = frozenset({".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"})
PICKLE_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"PK\x03\x04",
    b"\x80\x02",
    b"\x80\x03",
    b"\x80\x04",
    b"\x80\x05",
)
_PICKLE_MAGIC_PREFIXES = PICKLE_MAGIC_PREFIXES

# GGUF value type codes (spec v2/v3)
_GGUF_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),  # UINT8
    1: ("<b", 1),  # INT8
    2: ("<H", 2),  # UINT16
    3: ("<h", 2),  # INT16
    4: ("<I", 4),  # UINT32
    5: ("<i", 4),  # INT32
    6: ("<f", 4),  # FLOAT32
    7: ("<?", 1),  # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_GGUF_STRING = 8
_GGUF_ARRAY = 9

_GGML_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}

_LAYER_INDEX_RE = re.compile(r"\.(\d+)\.")


# ---------------------------------------------------------------------------- Pydantic models


class TensorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    dtype: str
    shape: list[int]
    parameters: int


class TensorGroup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern: str
    count: int
    shape: list[int]
    dtype: str
    parameters: int
    index_range: str | None = None
    tied: bool = False
    note: str = ""


class ParamAdjustment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    delta: int
    reason: str


class ConfigMappingRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    value: Any
    template_field: str


class ModuleTreeNode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    label: str
    depth: int
    parameters: int
    share: float
    tensor_count: int


class ComponentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    class_name: str
    has_weights: bool


class BuilderTemplateRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    template_id: str
    template_name: str
    params: dict[str, Any]
    total_parameters: int
    structure_hash: str | None = None


class InspectReport(BaseModel):
    """Full header-only inspection report for a pulled model or ``.\\inspect\\`` entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_kind: str  # "pretrained" | "inspect_file"
    source_id: str
    display_name: str
    format: str  # "safetensors" | "gguf"
    header_bytes_read: int
    disk_bytes: int
    file_count: int
    shard_count: int
    tensor_count: int
    dtypes: list[str]
    architecture: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    components: list[ComponentSummary] = Field(default_factory=list[ComponentSummary])
    active_component: str | None = None
    headers_total: int
    adjustments: list[ParamAdjustment] = Field(default_factory=list[ParamAdjustment])
    unique_parameters: int
    template_parameters: int | None = None
    template_match: bool | None = None
    template_delta: int | None = None
    config_mapping: list[ConfigMappingRow] = Field(default_factory=list[ConfigMappingRow])
    tensor_groups: list[TensorGroup] = Field(default_factory=list[TensorGroup])
    diagram: dict[str, Any] | None = None
    module_tree: list[ModuleTreeNode] = Field(default_factory=list[ModuleTreeNode])
    builder_template: BuilderTemplateRef | None = None


class InspectFileEntry(BaseModel):
    """One file or model folder discovered in ``.\\inspect\\`` (SCR-11 Frame E3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    rel_path: str
    kind: str  # "file" | "directory"
    format: str  # "safetensors" | "gguf" | "pickle" | "unknown"
    size_bytes: int
    status: str  # "ready" | "refused"
    summary: str
    refusal_code: str | None = None
    refusal_reason: str | None = None


# ---------------------------------------------------------------------------- Containment & checks


def resolve_contained(root: Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` inside ``root``, refusing ``..`` or symlink escapes (ADR-0030)."""
    root_resolved = root.resolve()
    candidate = root / rel_path
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise PathOutsideRoot(f"Invalid path '{rel_path}'.") from exc
    if not resolved.is_relative_to(root_resolved):
        raise PathOutsideRoot(
            f"Path '{rel_path}' resolves outside the allowed directory.",
            suggested_action=(
                "Place the model files directly inside the inspect folder without symlinks."
            ),
        )
    if not resolved.exists():
        raise NotFound(f"Path '{rel_path}' does not exist.")
    return resolved


def _check_not_pickle(path: Path) -> None:
    if path.suffix.lower() in PICKLE_SUFFIXES:
        raise PickleRefused(
            f"'{path.name}' is a pickle file and was refused without opening.",
            suggested_action="Ask for or convert to a safetensors copy (NFR-8).",
        )
    try:
        with path.open("rb") as fh:
            head = fh.read(4)
    except OSError as exc:
        raise MalformedHeader(f"Could not read '{path.name}': {exc}") from exc
    for magic in _PICKLE_MAGIC_PREFIXES:
        if head.startswith(magic):
            raise PickleRefused(
                f"'{path.name}' carries pickle/ZIP magic bytes and was refused without opening.",
                suggested_action="Use a genuine safetensors or GGUF file (NFR-8).",
            )


def _reject_nan(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {constant!r} is not allowed")


# ---------------------------------------------------------------------------- Safetensors reader


@dataclass(frozen=True)
class SafetensorsHeader:
    tensors: list[TensorInfo]
    metadata: dict[str, Any]
    header_bytes_read: int


def parse_safetensors_header_bytes(
    raw_header: bytes, *, file_size: int, name: str
) -> SafetensorsHeader:
    """Parse already-extracted safetensors JSON header bytes with NFR-8 bounds checks."""
    header_len = len(raw_header)
    try:
        parsed = json.loads(raw_header.decode("utf-8"), parse_constant=_reject_nan)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise MalformedHeader(f"'{name}' header is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MalformedHeader(f"'{name}' header root must be a JSON object.")

    parsed_dict = cast(dict[str, Any], parsed)
    body_size = file_size - 8 - header_len
    meta: dict[str, Any] = {}
    tensors: list[TensorInfo] = []
    for tensor_name, entry in parsed_dict.items():
        if tensor_name == "__metadata__":
            if isinstance(entry, dict):
                entry_meta = cast(dict[str, Any], entry)
                meta = {str(k): v for k, v in entry_meta.items()}
            continue
        if not isinstance(entry, dict):
            raise MalformedHeader(f"Tensor entry '{tensor_name}' in '{name}' is not an object.")
        entry_d = cast(dict[str, Any], entry)
        dtype = entry_d.get("dtype")
        shape = entry_d.get("shape")
        offsets = entry_d.get("data_offsets")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            raise MalformedHeader(f"Tensor '{tensor_name}' in '{name}' has invalid dtype or shape.")
        shape_list = cast(list[Any], shape)
        if not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape_list):
            raise MalformedHeader(f"Tensor '{tensor_name}' in '{name}' has invalid dtype or shape.")
        if not isinstance(offsets, list):
            raise MalformedHeader(
                f"Tensor '{tensor_name}' in '{name}' has out-of-range data_offsets."
            )
        off_list = cast(list[Any], offsets)
        if (
            len(off_list) != 2
            or not all(isinstance(o, int) and not isinstance(o, bool) for o in off_list)
            or int(off_list[0]) < 0
            or int(off_list[1]) < int(off_list[0])
            or int(off_list[1]) > body_size
        ):
            raise MalformedHeader(
                f"Tensor '{tensor_name}' in '{name}' has out-of-range data_offsets."
            )
        int_shape = [int(d) for d in shape_list]
        tensors.append(
            TensorInfo(
                name=str(tensor_name),
                dtype=dtype,
                shape=int_shape,
                parameters=int(math.prod(int_shape)) if int_shape else 1,
            )
        )
    return SafetensorsHeader(tensors=tensors, metadata=meta, header_bytes_read=8 + header_len)


def read_safetensors_header(path: Path) -> SafetensorsHeader:
    """Read ONLY the JSON header of a ``.safetensors`` file (capped at 100 MiB, NFR-8)."""
    _check_not_pickle(path)
    file_size = path.stat().st_size
    if file_size < 8:
        raise MalformedHeader(f"'{path.name}' is too small ({file_size} bytes) for safetensors.")
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        header_len = int(struct.unpack("<Q", raw_len)[0])
        if header_len == 0:
            raise MalformedHeader(f"'{path.name}' declares an empty header.")
        if header_len > MAX_HEADER_BYTES:
            raise HeaderTooLarge(
                f"'{path.name}' header is {header_len:,} bytes, over the 100 MiB safety cap.",
                suggested_action="Refuse oversized headers; inspect a valid safetensors file.",
            )
        if 8 + header_len > file_size:
            raise MalformedHeader(
                f"'{path.name}' header length ({header_len:,}) exceeds file size ({file_size:,})."
            )
        raw_header = fh.read(header_len)

    return parse_safetensors_header_bytes(raw_header, file_size=file_size, name=path.name)


def read_json_config(path: Path) -> tuple[dict[str, Any], int]:
    """Read a JSON config file capped at 10 MiB."""
    size = path.stat().st_size
    if size > MAX_CONFIG_BYTES:
        raise HeaderTooLarge(
            f"'{path.name}' is {size:,} bytes, over the 10 MiB config cap.",
            suggested_action="Ensure config.json is a normal metadata file.",
        )
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_nan)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise MalformedHeader(f"Could not parse '{path.name}': {exc}") from exc
    if not isinstance(data, dict):
        raise MalformedHeader(f"'{path.name}' must contain a JSON object.")
    return cast(dict[str, Any], data), len(raw)


# ---------------------------------------------------------------------------- GGUF v2/v3 reader


class _BoundedReader:
    """Binary reader enforcing the 100 MiB GGUF header cap."""

    def __init__(self, fh: BinaryIO, limit: int = MAX_HEADER_BYTES) -> None:
        self._fh = fh
        self._limit = limit
        self.bytes_read = 0

    def read(self, n: int) -> bytes:
        if n < 0 or self.bytes_read + n > self._limit:
            raise HeaderTooLarge(
                f"GGUF header exceeded the {self._limit // (1024 * 1024)} MiB safety cap."
            )
        data = self._fh.read(n)
        if len(data) != n:
            raise MalformedHeader("Unexpected end of file while reading GGUF header.")
        self.bytes_read += n
        return data

    def skip(self, n: int) -> None:
        if n < 0 or self.bytes_read + n > self._limit:
            raise HeaderTooLarge(
                f"GGUF header exceeded the {self._limit // (1024 * 1024)} MiB safety cap."
            )
        self._fh.seek(n, 1)
        self.bytes_read += n

    def read_u64(self) -> int:
        return int(struct.unpack("<Q", self.read(8))[0])

    def read_u32(self) -> int:
        return int(struct.unpack("<I", self.read(4))[0])

    def read_str(self) -> str:
        length = self.read_u64()
        if length > MAX_GGUF_STR:
            raise HeaderTooLarge(
                f"GGUF string length {length:,} exceeds the {MAX_GGUF_STR:,}-byte cap."
            )
        raw = self.read(length)
        try:
            return raw.decode("utf-8", errors="replace")
        except Exception as exc:
            raise MalformedHeader(f"Invalid GGUF string: {exc}") from exc

    def read_value(self, vtype: int, *, depth: int = 0) -> Any:
        if depth > 4:
            raise MalformedHeader("GGUF metadata array nesting too deep.")
        if vtype in _GGUF_SCALAR_FMT:
            fmt, sz = _GGUF_SCALAR_FMT[vtype]
            return struct.unpack(fmt, self.read(sz))[0]
        if vtype == _GGUF_STRING:
            return self.read_str()
        if vtype == _GGUF_ARRAY:
            elem_type = self.read_u32()
            count = self.read_u64()
            if count > MAX_GGUF_ARRAY_STORE:
                # Skip large arrays (e.g. 151,936-token vocabularies) without storing in RAM
                if elem_type in _GGUF_SCALAR_FMT:
                    _, sz = _GGUF_SCALAR_FMT[elem_type]
                    self.skip(count * sz)
                elif elem_type == _GGUF_STRING:
                    for _ in range(count):
                        slen = self.read_u64()
                        if slen > MAX_GGUF_STR:
                            raise HeaderTooLarge("GGUF array string element exceeds cap.")
                        self.skip(slen)
                else:
                    raise MalformedHeader(f"Unsupported large GGUF array element type {elem_type}.")
                return f"<skipped: {count:,} items>"
            return [self.read_value(elem_type, depth=depth + 1) for _ in range(count)]
        raise MalformedHeader(f"Unknown GGUF metadata value type {vtype}.")


@dataclass(frozen=True)
class GGUFHeader:
    version: int
    tensors: list[TensorInfo]
    metadata: dict[str, Any]
    header_bytes_read: int


def read_gguf_header_stream(
    fh: BinaryIO, *, name: str, limit: int = MAX_HEADER_BYTES
) -> GGUFHeader:
    """Read ONLY the metadata and tensor table from a GGUF v2/v3 binary stream."""
    r = _BoundedReader(fh, limit)
    magic = r.read(4)
    if magic != b"GGUF":
        raise MalformedHeader(f"'{name}' does not start with GGUF magic bytes.")
    version = r.read_u32()
    if version not in (2, 3):
        raise MalformedHeader(f"Unsupported GGUF version {version} (expected 2 or 3).")
    tensor_count = r.read_u64()
    kv_count = r.read_u64()
    if tensor_count > MAX_GGUF_TENSORS:
        raise HeaderTooLarge(f"GGUF tensor count {tensor_count:,} exceeds cap.")
    if kv_count > MAX_GGUF_KV:
        raise HeaderTooLarge(f"GGUF metadata key count {kv_count:,} exceeds cap.")

    metadata: dict[str, Any] = {}
    for _ in range(kv_count):
        key = r.read_str()
        vtype = r.read_u32()
        metadata[key] = r.read_value(vtype)

    tensors: list[TensorInfo] = []
    for _ in range(tensor_count):
        tname = r.read_str()
        n_dims = r.read_u32()
        if n_dims > 8:
            raise MalformedHeader(f"GGUF tensor '{tname}' has invalid rank {n_dims}.")
        dims = [r.read_u64() for _ in range(n_dims)]
        ggml_type = r.read_u32()
        _offset = r.read_u64()
        dtype = _GGML_TYPES.get(ggml_type, f"GGML_{ggml_type}")
        tensors.append(
            TensorInfo(
                name=tname,
                dtype=dtype,
                shape=dims,
                parameters=int(math.prod(dims)) if dims else 1,
            )
        )
    return GGUFHeader(
        version=version,
        tensors=tensors,
        metadata=metadata,
        header_bytes_read=r.bytes_read,
    )


def read_gguf_header(path: Path) -> GGUFHeader:
    """Read ONLY the metadata and tensor table of a GGUF v2/v3 file (ADR-0030 rule 2)."""
    with path.open("rb") as fh:
        return read_gguf_header_stream(fh, name=path.name, limit=MAX_HEADER_BYTES)


# ------------------------------------------------------------------ Grouping & tied weights


def group_tensors(
    tensors: list[TensorInfo],
    tied_names: set[str],
) -> list[TensorGroup]:
    """Collapse numeric layer indices (`.0.`, `.1.` -> `.N.`) into repeated rows."""
    buckets: dict[tuple[str, tuple[int, ...], str], list[tuple[int | None, TensorInfo]]] = {}
    order: list[tuple[str, tuple[int, ...], str]] = []
    for t in tensors:
        m = _LAYER_INDEX_RE.search(t.name)
        idx = int(m.group(1)) if m else None
        pattern = _LAYER_INDEX_RE.sub(".N.", t.name, count=1) if m else t.name
        key = (pattern, tuple(t.shape), t.dtype)
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append((idx, t))

    groups: list[TensorGroup] = []
    for key in order:
        pattern, shape, dtype = key
        entries = buckets[key]
        indices = [i for i, _ in entries if i is not None]
        idx_range = f"N = {min(indices)}–{max(indices)}" if len(indices) > 1 else None
        is_tied = all(t.name in tied_names for _, t in entries)
        groups.append(
            TensorGroup(
                pattern=pattern,
                count=len(entries),
                shape=list(shape),
                dtype=dtype,
                parameters=sum(t.parameters for _, t in entries),
                index_range=idx_range,
                tied=is_tied,
                note="tied: not counted" if is_tied else "",
            )
        )
    return groups


def detect_tied_adjustments(
    tensors: list[TensorInfo],
    config: dict[str, Any] | None,
) -> tuple[list[ParamAdjustment], set[str]]:
    """Identify duplicated tied weight tensors so unique_parameters counts them once."""
    by_name = {t.name: t for t in tensors}
    adjustments: list[ParamAdjustment] = []
    tied_names: set[str] = set()
    cfg = config or {}

    # 1. Causal LM / Encoder LM tied lm_head.weight <-> embed_tokens.weight
    if cfg.get("tie_word_embeddings") is True:
        embed = by_name.get("model.embed_tokens.weight") or by_name.get("transformer.wte.weight")
        lm_head = by_name.get("lm_head.weight")
        if embed is not None and lm_head is not None and embed.shape == lm_head.shape:
            adjustments.append(
                ParamAdjustment(
                    name=lm_head.name,
                    delta=-lm_head.parameters,
                    reason="tied to embedding (tie_word_embeddings = true)",
                )
            )
            tied_names.add(lm_head.name)

    # 2. MarianMT / BART / NLLB shared embeddings
    shared = by_name.get("model.shared.weight") or by_name.get("shared.weight")
    if shared is not None:
        for dup_name in (
            "model.encoder.embed_tokens.weight",
            "model.decoder.embed_tokens.weight",
            "encoder.embed_tokens.weight",
            "decoder.embed_tokens.weight",
            "lm_head.weight",
        ):
            dup = by_name.get(dup_name)
            if dup is not None and dup.shape == shared.shape and dup_name not in tied_names:
                adjustments.append(
                    ParamAdjustment(
                        name=dup.name,
                        delta=-dup.parameters,
                        reason=f"tied to {shared.name}",
                    )
                )
                tied_names.add(dup.name)

    return adjustments, tied_names


# ---------------------------------------------------------------------------- Module tree fallback


def build_module_tree(tensors: list[TensorInfo], unique_total: int) -> list[ModuleTreeNode]:
    """Aggregate dotted tensor names into a 3-level module tree (Frame E2 fallback)."""
    denom = max(1, unique_total)
    params_by_prefix: dict[str, int] = defaultdict(int)
    count_by_prefix: dict[str, int] = defaultdict(int)
    order: list[str] = []
    seen: set[str] = set()

    for t in tensors:
        parts = t.name.split(".")
        max_d = min(3, max(1, len(parts) - 1))
        for d in range(1, max_d + 1):
            # Collapse numeric layer indices at depth 2+ so layers aggregate cleanly
            seg = parts[:d]
            if seg[-1].isdigit():
                continue
            prefix = ".".join(seg)
            if prefix not in seen:
                seen.add(prefix)
                order.append(prefix)
            params_by_prefix[prefix] += t.parameters
            count_by_prefix[prefix] += 1

    return [
        ModuleTreeNode(
            path=prefix,
            label=prefix.split(".")[-1],
            depth=prefix.count("."),
            parameters=params_by_prefix[prefix],
            share=round(100.0 * params_by_prefix[prefix] / denom, 1),
            tensor_count=count_by_prefix[prefix],
        )
        for prefix in order
    ]


# ------------------------------------------------------------------ Architecture -> template


def _map_config_to_template(
    config: dict[str, Any],
    tensors: list[TensorInfo],
) -> tuple[str | None, dict[str, Any], list[ConfigMappingRow], str | None]:
    """Map HF ``config.json`` or diffusers config to an ADR-0029 architecture template."""
    archs = config.get("architectures")
    arch_list = cast(list[Any], archs) if isinstance(archs, list) else []
    arch_name: str | None = (
        str(arch_list[0])
        if arch_list
        else str(config.get("_class_name"))
        if isinstance(config.get("_class_name"), str)
        else None
    )
    model_type = str(config.get("model_type") or "").lower()
    tensor_names = {t.name for t in tensors}
    rows: list[ConfigMappingRow] = []

    def _rec(key: str, val: Any, field: str) -> None:
        rows.append(ConfigMappingRow(key=key, value=val, template_field=field))

    # 1. Decoder-only LM (Qwen3, Qwen2, Llama, Mistral, GPT-2, Gemma, Phi)
    if model_type in {"qwen3", "qwen2", "llama", "mistral", "gpt2", "gemma", "phi", "phi3"} or (
        arch_name
        and any(
            k in arch_name
            for k in (
                "Qwen3ForCausalLM",
                "Qwen2ForCausalLM",
                "LlamaForCausalLM",
                "MistralForCausalLM",
                "GPT2",
            )
        )
    ):
        is_gpt2 = model_type == "gpt2" or (arch_name is not None and "GPT2" in arch_name)
        vocab = int(config.get("vocab_size", 32000))
        d = int(config.get("hidden_size", config.get("n_embd", 768)))
        layers = int(config.get("num_hidden_layers", config.get("n_layer", 12)))
        heads = int(config.get("num_attention_heads", config.get("n_head", 12)))
        kv = int(config.get("num_key_value_heads", heads))
        hd = int(config.get("head_dim", 0))
        ff = int(config.get("intermediate_size", config.get("n_inner") or 4 * d))
        ctx = int(config.get("max_position_embeddings", config.get("n_positions", 1024)))
        act_raw = str(config.get("hidden_act", config.get("activation_function", "silu"))).lower()
        mlp = "gelu" if "gelu" in act_raw else "relu" if "relu" in act_raw else "swiglu"
        norm = "layer" if is_gpt2 else "rms"
        pos = "learned" if is_gpt2 else "rope"
        tie = bool(config.get("tie_word_embeddings", True))
        bias = bool(config.get("attention_bias", is_gpt2))
        has_qk = any("q_norm" in n for n in tensor_names)
        if arch_name:
            _rec("architectures", arch_name, "→ Decoder-only LM")
        _rec("vocab_size", vocab, "vocab")
        _rec("hidden_size", d, "d")
        _rec("num_hidden_layers", layers, "layers")
        _rec("num_attention_heads", heads, "heads")
        _rec("num_key_value_heads", kv, "kv")
        if hd:
            _rec("head_dim", hd, "hd")
        _rec("intermediate_size", ff, "ff")
        _rec("hidden_act", act_raw, f"mlp = {mlp}")
        _rec("norm", norm, f"norm = {norm}")
        _rec("pos", pos, f"pos = {pos}")
        _rec("tie_word_embeddings", tie, "tie")
        _rec("max_position_embeddings", ctx, "ctx")
        return (
            "decoder",
            {
                "vocab": vocab,
                "ctx": ctx,
                "d": d,
                "pos": pos,
                "norm": norm,
                "tie": tie,
                "layers": layers,
                "heads": heads,
                "kv": kv,
                "hd": hd,
                "ff": ff,
                "mlp": mlp,
                "bias": bias,
                "qk": has_qk,
            },
            rows,
            arch_name,
        )

    # 2. MoE (Mixtral, Qwen2Moe, Qwen3Moe)
    if model_type in {"mixtral", "qwen2_moe", "qwen3_moe"} or (
        arch_name and "Mixtral" in arch_name
    ):
        vocab = int(config.get("vocab_size", 32000))
        d = int(config.get("hidden_size", 4096))
        layers = int(config.get("num_hidden_layers", 32))
        heads = int(config.get("num_attention_heads", 32))
        kv = int(config.get("num_key_value_heads", 8))
        hd = int(config.get("head_dim", d // max(1, heads)))
        eff = int(config.get("moe_intermediate_size", config.get("intermediate_size", 14336)))
        experts = int(config.get("num_local_experts", config.get("num_experts", 8)))
        topk = int(config.get("num_experts_per_tok", 2))
        ctx = int(config.get("max_position_embeddings", 32768))
        tie = bool(config.get("tie_word_embeddings", False))
        if arch_name:
            _rec("architectures", arch_name, "→ Mixture of experts")
        _rec("vocab_size", vocab, "vocab")
        _rec("hidden_size", d, "d")
        _rec("num_hidden_layers", layers, "layers")
        _rec("num_local_experts", experts, "experts")
        _rec("num_experts_per_tok", topk, "topk")
        return (
            "moe",
            {
                "vocab": vocab,
                "ctx": ctx,
                "d": d,
                "pos": "rope",
                "norm": "rms",
                "tie": tie,
                "layers": layers,
                "heads": heads,
                "kv": kv,
                "hd": hd,
                "ff": eff,
                "mlp": "swiglu",
                "bias": False,
                "qk": False,
                "experts": experts,
                "topk": topk,
                "eff": eff,
                "every": 1,
                "shared": False,
            },
            rows,
            arch_name,
        )

    # 3. Encoder-only (BERT / RoBERTa / BGE)
    if model_type in {"bert", "roberta"} or (arch_name and "Bert" in arch_name):
        vocab = int(config.get("vocab_size", 30522))
        ctx = int(config.get("max_position_embeddings", 512))
        d = int(config.get("hidden_size", 768))
        types = int(config.get("type_vocab_size", 2))
        layers = int(config.get("num_hidden_layers", 12))
        heads = int(config.get("num_attention_heads", 12))
        ff = int(config.get("intermediate_size", 3072))
        has_pooler = any("pooler.dense.weight" in n for n in tensor_names)
        if arch_name:
            _rec("architectures", arch_name, "→ Encoder-only LM")
        _rec("vocab_size", vocab, "vocab")
        _rec("hidden_size", d, "d")
        _rec("num_hidden_layers", layers, "layers")
        _rec("num_attention_heads", heads, "heads")
        _rec("intermediate_size", ff, "ff")
        _rec("type_vocab_size", types, "types")
        return (
            "encoder",
            {
                "vocab": vocab,
                "ctx": ctx,
                "d": d,
                "pos": "learned",
                "norm": "layer",
                "types": types,
                "embnorm": True,
                "layers": layers,
                "heads": heads,
                "ff": ff,
                "mlp": "gelu",
                "bias": True,
                "prenorm": False,
                "pooler": has_pooler,
                "head": "none",
            },
            rows,
            arch_name,
        )

    # 4. CLIP multimodal (dual encoder)
    if model_type == "clip" or arch_name == "CLIPModel":
        vcfg: dict[str, Any] = cast(dict[str, Any], config.get("vision_config") or {})
        tcfg: dict[str, Any] = cast(dict[str, Any], config.get("text_config") or {})
        proj = int(config.get("projection_dim", 512))
        image = int(vcfg.get("image_size", 224))
        patch = int(vcfg.get("patch_size", 32))
        vd = int(vcfg.get("hidden_size", 768))
        vl = int(vcfg.get("num_hidden_layers", 12))
        vh = int(vcfg.get("num_attention_heads", 12))
        vff = int(vcfg.get("intermediate_size", 3072))
        vocab = int(tcfg.get("vocab_size", 49408))
        ctx = int(tcfg.get("max_position_embeddings", 77))
        td = int(tcfg.get("hidden_size", 512))
        tl = int(tcfg.get("num_hidden_layers", 12))
        th = int(tcfg.get("num_attention_heads", 8))
        tff = int(tcfg.get("intermediate_size", 2048))
        if arch_name:
            _rec("architectures", arch_name, "→ Multimodal (dual)")
        _rec("projection_dim", proj, "proj")
        _rec("vision_config.image_size", image, "image")
        _rec("vision_config.patch_size", patch, "patch")
        _rec("vision_config.hidden_size", vd, "vd")
        _rec("text_config.vocab_size", vocab, "vocab")
        _rec("text_config.hidden_size", td, "td")
        return (
            "multimodal",
            {
                "variant": "dual",
                "proj": proj,
                "image": image,
                "patch": patch,
                "vd": vd,
                "vl": vl,
                "vh": vh,
                "vff": vff,
                "vocab": vocab,
                "ctx": ctx,
                "td": td,
                "tl": tl,
                "th": th,
                "tff": tff,
            },
            rows,
            arch_name,
        )

    # 5. UNet2DConditionModel (SD 1.5 UNet)
    if arch_name == "UNet2DConditionModel":
        sample_size = int(config.get("sample_size", 64))
        ch = config.get("block_out_channels") or [320, 640, 1280, 1280]
        base = int(ch[0])
        mult_key = ",".join(str(int(c) // base) for c in ch)
        if mult_key not in UNET_MULTS:
            mult_key = "1,2,4,4"
        lpb = int(config.get("layers_per_block", 2))
        heads_raw = config.get("attention_head_dim", 8)
        if isinstance(heads_raw, list):
            heads_list = cast(list[Any], heads_raw)
            heads = int(heads_list[0]) if heads_list else 8
        else:
            heads = int(heads_raw)
        xdim = int(config.get("cross_attention_dim", 768))
        _rec("_class_name", arch_name, "→ Latent diffusion (UNet)")
        _rec("sample_size", sample_size, f"image = {sample_size * 8}")
        _rec("block_out_channels", ch, f"base = {base}, mults = {mult_key}")
        _rec("layers_per_block", lpb, "lpb")
        _rec("attention_head_dim", heads, "heads")
        _rec("cross_attention_dim", xdim, "xdim")
        return (
            "unet",
            {
                "space": "latent",
                "image": sample_size * 8,
                "base": base,
                "mults": mult_key,
                "lpb": lpb,
                "attn": "all but the last",
                "heads": heads,
                "cond": "text",
                "xdim": xdim,
            },
            rows,
            arch_name,
        )

    # 6. ViT
    if model_type == "vit" or (arch_name and "ViT" in arch_name):
        image = int(config.get("image_size", 224))
        patch = int(config.get("patch_size", 16))
        d = int(config.get("hidden_size", 768))
        layers = int(config.get("num_hidden_layers", 12))
        heads = int(config.get("num_attention_heads", 12))
        ff = int(config.get("intermediate_size", 3072))
        classes = int(config.get("num_labels", 1000))
        if arch_name:
            _rec("architectures", arch_name, "→ Vision Transformer (ViT)")
        _rec("image_size", image, "image")
        _rec("patch_size", patch, "patch")
        _rec("hidden_size", d, "d")
        _rec("num_hidden_layers", layers, "layers")
        return (
            "vit",
            {
                "image": image,
                "patch": patch,
                "pool": "cls",
                "vpos": "learned",
                "d": d,
                "layers": layers,
                "heads": heads,
                "ff": ff,
                "classes": classes,
            },
            rows,
            arch_name,
        )

    # 7. MarianMT / BART / M2M100 / NLLB -> encdec
    if model_type in {"marian", "m2m_100", "bart"} or (
        arch_name and any(k in arch_name for k in ("MarianMT", "M2M100", "Bart"))
    ):
        vocab = int(config.get("vocab_size", 61950))
        ctx = int(config.get("max_position_embeddings", 512))
        d = int(config.get("d_model", 512))
        enc = int(config.get("encoder_layers", 6))
        dec = int(config.get("decoder_layers", 6))
        heads = int(config.get("encoder_attention_heads", 8))
        ff = int(config.get("encoder_ffn_dim", 2048))
        act_raw = str(config.get("activation_function", "relu")).lower()
        mlp = "gelu" if "gelu" in act_raw else "relu"
        pos = "sinusoidal" if config.get("static_position_embeddings") else "learned"
        if arch_name:
            _rec("architectures", arch_name, "→ Encoder–decoder")
        _rec("vocab_size", vocab, "vocab")
        _rec("d_model", d, "d")
        _rec("encoder_layers", enc, "enc")
        _rec("decoder_layers", dec, "dec")
        _rec("encoder_attention_heads", heads, "heads")
        _rec("encoder_ffn_dim", ff, "ff")
        return (
            "encdec",
            {
                "vocab": vocab,
                "ctx": ctx,
                "d": d,
                "pos": pos,
                "norm": "layer",
                "tie": True,
                "enc": enc,
                "dec": dec,
                "heads": heads,
                "ff": ff,
                "mlp": mlp,
                "bias": True,
            },
            rows,
            arch_name,
        )

    return None, {}, rows, arch_name


def _map_gguf_to_template(
    meta: dict[str, Any],
    tensors: list[TensorInfo],
) -> tuple[str | None, dict[str, Any], list[ConfigMappingRow], str | None]:
    """Map GGUF metadata keys (e.g. ``general.architecture = qwen3``) to a template."""
    arch = str(meta.get("general.architecture") or "").lower()
    if not arch:
        return None, {}, [], None
    rows: list[ConfigMappingRow] = []
    if arch in {"qwen3", "qwen2", "llama", "mistral", "gemma", "phi3"}:
        embed = next(
            (t for t in tensors if t.name in {"token_embd.weight", "model.embed_tokens.weight"}),
            None,
        )
        vocab = int(
            embed.shape[-1]
            if embed and len(embed.shape) >= 2
            else meta.get(f"{arch}.vocab_size", 32000)
        )
        d = int(meta.get(f"{arch}.embedding_length", embed.shape[0] if embed else 2048))
        layers = int(meta.get(f"{arch}.block_count", 28))
        heads = int(meta.get(f"{arch}.attention.head_count", 16))
        kv = int(meta.get(f"{arch}.attention.head_count_kv", heads))
        hd = int(meta.get(f"{arch}.attention.key_length", d // max(1, heads)))
        ff = int(meta.get(f"{arch}.feed_forward_length", 4 * d))
        ctx = int(meta.get(f"{arch}.context_length", 4096))
        has_output = any(t.name == "output.weight" for t in tensors)
        has_qk = any("attn_q_norm" in t.name for t in tensors)
        tie = not has_output
        rows.extend(
            [
                ConfigMappingRow(
                    key="general.architecture", value=arch, template_field="→ Decoder-only LM"
                ),
                ConfigMappingRow(key=f"{arch}.block_count", value=layers, template_field="layers"),
                ConfigMappingRow(key=f"{arch}.embedding_length", value=d, template_field="d"),
                ConfigMappingRow(
                    key=f"{arch}.attention.head_count", value=heads, template_field="heads"
                ),
                ConfigMappingRow(
                    key=f"{arch}.attention.head_count_kv", value=kv, template_field="kv"
                ),
                ConfigMappingRow(key=f"{arch}.feed_forward_length", value=ff, template_field="ff"),
                ConfigMappingRow(key=f"{arch}.context_length", value=ctx, template_field="ctx"),
            ]
        )
        return (
            "decoder",
            {
                "vocab": vocab,
                "ctx": ctx,
                "d": d,
                "pos": "rope",
                "norm": "rms",
                "tie": tie,
                "layers": layers,
                "heads": heads,
                "kv": kv,
                "hd": hd,
                "ff": ff,
                "mlp": "swiglu",
                "bias": False,
                "qk": has_qk,
            },
            rows,
            arch,
        )
    return None, {}, rows, arch


# ------------------------------------------------------------------ Universal diagram synthesis

_PARAM_ATTRS = frozenset(
    {
        "weight",
        "bias",
        "running_mean",
        "running_var",
        "num_batches_tracked",
        "scale",
        "shift",
        "gamma",
        "beta",
        "inv_freq",
        "alpha",
        "log_scale",
        "logit_scale",
        "final_logits_bias",
    }
)

_INPUT_HINTS = (
    "embed",
    "wte",
    "wpe",
    "token_embd",
    "shared",
    "patch",
    "stem",
    "conv_in",
    "time_emb",
    "class_emb",
    "pos_emb",
    "position",
    "input",
)
_PRE_NORM_HINTS = ("layernorm_embedding", "pre_norm", "pre_layernorm", "emb_norm")
_POST_NORM_HINTS = ("final_layer_norm", "ln_f", "output_norm", "post_layernorm", "norm_out")
_HEAD_HINTS = (
    "lm_head",
    "output",
    "head",
    "classifier",
    "conv_out",
    "proj_out",
    "logit_scale",
    "final_logits_bias",
    "pooler",
    "projection",
    "visual_projection",
    "text_projection",
)


@dataclass(frozen=True)
class _TensorEntry:
    parts: tuple[str, ...]
    info: TensorInfo
    eff_params: int
    tied: bool


def _pretty_title(key: str) -> str:
    return key.replace("_", " ").replace("-", " ").strip().title() or "Model"


def _strip_common_wrapper(entries: list[_TensorEntry]) -> list[_TensorEntry]:
    """Strip outer singleton prefixes shared by 100% of tensors (e.g. ``model.``, ``module.``)."""
    cur = entries
    for _ in range(2):
        if not cur or any(len(e.parts) < 3 for e in cur):
            break
        firsts = {e.parts[0] for e in cur}
        if len(firsts) != 1:
            break
        only = next(iter(firsts))
        if only.isdigit():
            break
        cur = [_TensorEntry(e.parts[1:], e.info, e.eff_params, e.tied) for e in cur]
    return cur


def _module_key(parts: tuple[str, ...]) -> tuple[str, ...]:
    """Strip a trailing parameter leaf attribute (``weight``, ``bias``, ...) when depth >= 2."""
    if len(parts) >= 2 and parts[-1] in _PARAM_ATTRS:
        return parts[:-1]
    return parts


def _infer_leaf_meta(name: str, items: list[_TensorEntry]) -> tuple[str, str, str]:
    """Infer ``(ty, kv, out)`` purely from tensor shapes and local leaf name."""
    if all(e.tied for e in items):
        primary = items[0].info
        sh = "×".join(str(d) for d in primary.shape)
        return "Tied", f"{sh} · tied (not counted)", "tied"

    low = name.lower()
    # Pick the primary weight tensor (highest rank, then largest param count)
    weight_like = [
        e.info for e in items if e.info.name.endswith(".weight") or e.info.name == "weight"
    ]
    prim = max(
        weight_like or [e.info for e in items],
        key=lambda t: (len(t.shape), t.parameters),
    )
    sh = prim.shape
    n_tensors = len(items)

    # Check if this groups multiple distinct sub-modules (e.g. self_attn = q/k/v/out)
    distinct_mods = {_module_key(e.parts) for e in items}
    if len(distinct_mods) >= 2:
        dims_2d = [e.info.shape for e in items if len(e.info.shape) == 2]
        dims_4d = [e.info.shape for e in items if len(e.info.shape) == 4]
        if any(k in low for k in ("expert", "moe", "router")):
            ty = "MoE"
        elif any(k in low for k in ("cross", "encoder_attn", "attn2")):
            ty = "Cross-Attn"
        elif any(k in low for k in ("attn", "attention")):
            ty = "Attention"
        elif any(k in low for k in ("mlp", "ffn", "feed_forward", "fc")):
            ty = "FFN / MLP"
        elif dims_4d:
            ty = "Conv block"
        elif any(k in low for k in ("norm", "ln", "bn", "gn")):
            ty = "Norm"
        elif any(k in low for k in ("embed", "patch", "pos")):
            ty = "Embedding"
        else:
            ty = "Sub-module"
        if dims_4d:
            ch = dims_4d[0][0]
            kh, kw = dims_4d[0][2], dims_4d[0][3]
            kv = f"{len(distinct_mods)} ops · {ch}ch · {kh}×{kw}"
            out = f"{ch} ch"
        elif dims_2d:
            widths = sorted({d for s in dims_2d for d in s})
            kv = f"{len(distinct_mods)} ops · d={widths[0]}" + (
                f"→{widths[-1]}" if len(widths) > 1 else ""
            )
            out = f"d={widths[0]}"
        else:
            kv = f"{n_tensors} tensors"
            out = f"{len(distinct_mods)} ops"
        return ty, kv, out

    if len(sh) == 5:
        return "Conv3d", f"{sh[1]}→{sh[0]} · {sh[2]}×{sh[3]}×{sh[4]}", f"{sh[0]} ch"
    if len(sh) == 4:
        return "Conv2d", f"{sh[1]}→{sh[0]} · {sh[2]}×{sh[3]}", f"{sh[0]} ch"
    if len(sh) == 3:
        return "Conv1d", f"{sh[1]}→{sh[0]} · k={sh[2]}", f"{sh[0]} ch"
    if len(sh) == 2:
        r, c = sh
        if any(k in low for k in ("embed", "wte", "wpe", "token", "shared", "pos")):
            return "Embedding", f"{r:,} × {c}", f"d={c}"
        return "Linear", f"{c} → {r}", f"d={r}"
    if len(sh) == 1:
        if any(k in low for k in ("norm", "ln", "bn", "gn")):
            return "Norm", f"d={sh[0]}", f"d={sh[0]}"
        return "Param", f"({sh[0]},)", f"{sh[0]}"
    return "Scalar", "scalar", "1"


def _order_bucket(name: str, is_group: bool) -> int:
    low = name.lower()
    if any(k in low for k in _HEAD_HINTS):
        return 4
    if any(k in low for k in _POST_NORM_HINTS) or low == "norm":
        return 3
    if is_group:
        return 2
    if any(k in low for k in _PRE_NORM_HINTS):
        return 1
    if any(k in low for k in _INPUT_HINTS):
        return 0
    return 2


def _build_block_subnodes(
    block_entries: list[_TensorEntry],
    *,
    section_key: str,
) -> list[DiagramNode]:
    """Turn one indexed block's tensors into <= 8 clean sub-nodes preserving exact params."""
    by_mod: dict[tuple[str, ...], list[_TensorEntry]] = {}
    for e in block_entries:
        mk = _module_key(e.parts)
        by_mod.setdefault(mk, []).append(e)

    # If a block has more than 8 distinct leaves, group by its first segment inside the block
    grouped: dict[str, list[_TensorEntry]] = {}
    if len(by_mod) > 8:
        for mk, items in by_mod.items():
            top = mk[0] if mk else "block"
            grouped.setdefault(top, []).extend(items)
    else:
        for mk, items in by_mod.items():
            label = ".".join(mk) if mk else "op"
            grouped.setdefault(label, []).extend(items)

    # Stable ordering: norm/attn/cross-attn/mlp/ffn/out
    def _sub_rank(k: str) -> tuple[int, str]:
        lk = k.lower()
        if any(x in lk for x in ("input_layernorm", "norm1", "ln_1", "self_attn_layer_norm")):
            return (0, lk)
        if any(x in lk for x in ("self_attn", "attn1", "attn", "attention", "conv", "mixer")):
            if any(x in lk for x in ("cross", "encoder_attn", "attn2")):
                return (3, lk)
            return (1, lk)
        if any(x in lk for x in ("norm2", "ln_2", "post_attention")):
            return (2, lk)
        if any(x in lk for x in ("cross", "encoder_attn", "attn2")):
            return (3, lk)
        if any(x in lk for x in ("mlp", "ffn", "fc", "gate", "up", "down", "expert", "moe")):
            return (4, lk)
        return (5, lk)

    nodes: list[DiagramNode] = []
    for sub_name in sorted(grouped.keys(), key=_sub_rank):
        items = grouped[sub_name]
        ty, kv, out = _infer_leaf_meta(sub_name, items)
        params = sum(e.eff_params for e in items)
        nodes.append(
            DiagramNode(
                id=sub_name,
                ty=ty,
                kv=kv,
                out=out,
                parameters=params,
                section=section_key,
                res=ty in ("Attention", "Cross-Attn", "FFN / MLP", "MoE", "Conv block"),
            )
        )
    return nodes


def _build_column_items(
    col_key: str,
    entries: list[_TensorEntry],
) -> list[DiagramItem]:
    """Convert one column's tensors into ordered DiagramNodes and ×N DiagramGroups."""
    # Separate entries that pass through an integer index from standalone leaf modules.
    indexed_containers: dict[tuple[str, ...], dict[int, list[_TensorEntry]]] = {}
    standalone: dict[tuple[str, ...], list[_TensorEntry]] = {}

    for e in entries:
        idx_pos = next((i for i, seg in enumerate(e.parts) if seg.isdigit()), None)
        if idx_pos is not None:
            container_prefix = e.parts[:idx_pos]
            idx_val = int(e.parts[idx_pos])
            inner_parts = e.parts[idx_pos + 1 :] or (e.parts[idx_pos],)
            indexed_containers.setdefault(container_prefix, {}).setdefault(idx_val, []).append(
                _TensorEntry(inner_parts, e.info, e.eff_params, e.tied)
            )
        else:
            mk = _module_key(e.parts)
            standalone.setdefault(mk, []).append(e)

    # Collapse standalone leaves if there are too many small siblings (> 10)
    if len(standalone) > 10:
        collapsed: dict[tuple[str, ...], list[_TensorEntry]] = {}
        for mk, items in standalone.items():
            key = (mk[0],) if mk else ("params",)
            collapsed.setdefault(key, []).extend(items)
        standalone = collapsed

    raw_items: list[tuple[int, str, DiagramItem]] = []
    used_ids: set[str] = set()

    def _unique_id(base: str) -> str:
        clean = base or "block"
        if clean not in used_ids:
            used_ids.add(clean)
            return clean
        n = 2
        while f"{clean}_{n}" in used_ids:
            n += 1
        cand = f"{clean}_{n}"
        used_ids.add(cand)
        return cand

    # 1. Standalone leaf modules
    for mk, items in standalone.items():
        name = ".".join(mk) if mk else col_key
        ty, kv, out = _infer_leaf_meta(name, items)
        params = sum(e.eff_params for e in items)
        node = DiagramNode(
            id=_unique_id(name),
            ty=ty,
            kv=kv,
            out=out,
            parameters=params,
            section=col_key,
        )
        raw_items.append((_order_bucket(name, is_group=False), name, node))

    # 2. Indexed block containers with heterogeneous-safe run-length grouping
    for prefix, by_idx in indexed_containers.items():
        prefix_name = ".".join(prefix) if prefix else "blocks"
        prefix_title = _pretty_title(prefix[-1]) if prefix else "Blocks"
        indices = sorted(by_idx.keys())

        block_infos: list[
            tuple[int, list[DiagramNode], int, tuple[tuple[str, str, str, int], ...]]
        ] = []
        for idx in indices:
            b_entries = by_idx[idx]
            sub_nodes = _build_block_subnodes(b_entries, section_key=col_key)
            b_total = sum(e.eff_params for e in b_entries)
            sig = tuple((n.id, n.ty, n.kv, n.parameters) for n in sub_nodes)
            block_infos.append((idx, sub_nodes, b_total, sig))

        # Run-length encode consecutive identical signatures
        runs: list[
            list[tuple[int, list[DiagramNode], int, tuple[tuple[str, str, str, int], ...]]]
        ] = []
        for bi in block_infos:
            if runs and runs[-1][-1][3] == bi[3]:
                runs[-1].append(bi)
            else:
                runs.append([bi])

        for run_i, run in enumerate(runs):
            first_idx, last_idx = run[0][0], run[-1][0]
            sub_nodes = run[0][1]
            run_total = sum(b[2] for b in run)
            count = len(run)
            if len(runs) == 1:
                label = prefix_title
            elif count == 1:
                label = f"{prefix_title} {first_idx}"
            else:
                label = f"{prefix_title} {first_idx}–{last_idx}"

            if count == 1 and len(sub_nodes) == 1:
                only = sub_nodes[0]
                node = DiagramNode(
                    id=_unique_id(f"{prefix_name}.{first_idx}.{only.id}"),
                    ty=only.ty,
                    kv=only.kv,
                    out=only.out,
                    parameters=run_total,
                    section=col_key,
                )
                raw_items.append((2, f"{prefix_name}_{run_i:03d}", node))
            else:
                grp = DiagramGroup(
                    id=_unique_id(f"{prefix_name}_{run_i}"),
                    label=label,
                    count=count,
                    nodes=sub_nodes,
                    section=col_key,
                    ptotal=run_total,
                )
                raw_items.append((2, f"{prefix_name}_{run_i:03d}", grp))

    raw_items.sort(key=lambda t: (t[0], t[1]))
    return [item for _, _, item in raw_items]


_NON_COLUMN_SUBS = ("embed", "pooler", "norm", "cls", "head", "time_emb", "logit")


def _is_branch_candidate(key: str, items: list[_TensorEntry]) -> bool:
    """True if ``key`` is a real structural branch (not an embedding/norm/head leaf group)."""
    if key.isdigit():
        return False
    lk = key.lower()
    if any(x in lk for x in _NON_COLUMN_SUBS) and not any(
        x in lk
        for x in ("fusion", "encoder", "decoder", "vision", "text", "audio", "branch", "tower")
    ):
        return False
    return any(len(e.parts) >= 3 for e in items)


def _partition_into_columns(entries: list[_TensorEntry]) -> list[tuple[str, list[_TensorEntry]]]:
    """Partition tensors into logical vertical columns without hardcoded pattern matching."""
    by_top: dict[str, list[_TensorEntry]] = {}
    for e in entries:
        by_top.setdefault(e.parts[0], []).append(e)

    # Identify major container branches: non-digit top segments that contain deeper sub-modules
    # (and are NOT merely a single flat indexed layer stack like `layers.0..N` or `blk.0..N`).
    major_branches: list[str] = []
    standalone_keys: list[str] = []
    for k, items in by_top.items():
        second_segs = {e.parts[1] for e in items if len(e.parts) >= 2}
        has_deep = _is_branch_candidate(k, items)
        all_indexed_children = bool(second_segs) and all(s.isdigit() for s in second_segs)
        # A container like `encoder` (children: embed_tokens, layers, norm) is a branch;
        # a single flat `layers` or `blk` stack is NOT a separate column unless paired with
        # other multi-stage indexed stacks (like `down_blocks` + `mid_block` + `up_blocks`).
        if has_deep and (not all_indexed_children or len(by_top) >= 3):
            major_branches.append(k)
        else:
            standalone_keys.append(k)

    # Check if we really have 2+ distinct branches (e.g. encoder + decoder, vision + text,
    # down_blocks + mid_block + up_blocks). If <= 1, keep one clean single-column diagram.
    deep_indexed = [
        k
        for k in major_branches
        if all(e.parts[1].isdigit() for e in by_top[k] if len(e.parts) >= 2)
    ]
    non_indexed_branches = [k for k in major_branches if k not in deep_indexed]
    # Single flat `layers.0..N` plus `embed_tokens` / `norm` / `lm_head` -> 1 column
    if len(non_indexed_branches) == 0 and len(deep_indexed) <= 1:
        return [("model", entries)]

    # Expand 1 wrapper branch if it internally splits into 2+ clean sub-branches
    # (e.g. Florence-2's `language_model` containing `model.encoder` + `model.decoder`)
    expanded: list[tuple[str, list[_TensorEntry]]] = []
    for k in major_branches:
        sub = [
            _TensorEntry(e.parts[1:] or e.parts, e.info, e.eff_params, e.tied) for e in by_top[k]
        ]
        sub_stripped = _strip_common_wrapper(sub)
        sub_top: dict[str, list[_TensorEntry]] = {}
        for e in sub_stripped:
            sub_top.setdefault(e.parts[0], []).append(e)
        sub_major = [
            sk
            for sk, sitems in sub_top.items()
            if _is_branch_candidate(sk, sitems)
            and not all(e.parts[1].isdigit() for e in sitems if len(e.parts) >= 2)
        ]
        if len(sub_major) >= 2 and len(major_branches) + len(sub_major) - 1 <= 6:
            # Attach sub-standalone items to the first/last sub-branch
            sub_standalone = [sk for sk in sub_top if sk not in sub_major]
            sub_cols: dict[str, list[_TensorEntry]] = {
                sk: [
                    _TensorEntry(e.parts[1:] or e.parts, e.info, e.eff_params, e.tied)
                    for e in sub_top[sk]
                ]
                for sk in sub_major
            }
            for sk in sub_standalone:
                target_sk = (
                    sub_major[-1] if any(h in sk.lower() for h in _HEAD_HINTS) else sub_major[0]
                )
                sub_cols[target_sk].extend(sub_top[sk])
            for sk in sub_major:
                expanded.append((sk, sub_cols[sk]))
        else:
            expanded.append((k, sub))

    if len(expanded) <= 1:
        return [("model", entries)]

    # Order columns naturally: vision/down/encoder first, mid/projector middle, up/decoder/head last
    def _col_rank(item: tuple[str, list[_TensorEntry]]) -> tuple[int, str]:
        lk = item[0].lower()
        if any(x in lk for x in ("vision", "image", "visual", "down", "audio")):
            return (0, lk)
        if "encoder" in lk:
            return (1, lk)
        if any(x in lk for x in ("mid", "project", "connector", "bridge", "fusion")):
            return (2, lk)
        if any(x in lk for x in ("text", "up", "decoder", "language")):
            return (3, lk)
        if any(x in lk for x in _HEAD_HINTS):
            return (4, lk)
        return (2, lk)

    expanded.sort(key=_col_rank)

    # Cap at 6 columns by merging any tail overflow into the last column
    if len(expanded) > 6:
        kept = expanded[:5]
        overflow_entries: list[_TensorEntry] = []
        for k, items in expanded[5:]:
            for e in items:
                overflow_entries.append(_TensorEntry((k, *e.parts), e.info, e.eff_params, e.tied))
        kept.append(("other", overflow_entries))
        expanded = kept

    # Attach root standalone keys (shared/embed -> first col, head/out -> last col)
    for sk in standalone_keys:
        if any(h in sk.lower() for h in _HEAD_HINTS) or any(
            h in sk.lower() for h in _POST_NORM_HINTS
        ):
            expanded[-1][1].extend(by_top[sk])
        else:
            expanded[0][1].extend(by_top[sk])

    return expanded


def _infer_column_links(cols: list[DiagramColumn]) -> list[DiagramLink]:
    """Infer cross-column flow links from column structure and names."""
    if len(cols) < 2:
        return []
    links: list[DiagramLink] = []
    by_key = {c.key.lower(): c for c in cols}

    def _first_group_or_first(c: DiagramColumn) -> str:
        for it in c.items:
            if isinstance(it, DiagramGroup):
                return it.id
        return c.items[0].id

    # Encoder -> Decoder memory link
    enc = next((c for k, c in by_key.items() if "encoder" in k and c.items), None)
    dec = next((c for k, c in by_key.items() if "decoder" in k and c.items), None)
    if enc is not None and dec is not None and enc.key != dec.key:
        links.append(
            DiagramLink(
                from_ref=(enc.key, enc.items[-1].id),
                to_ref=(dec.key, _first_group_or_first(dec)),
                label="memory",
            )
        )

    # UNet-like down -> mid -> up + skip link
    down = next((c for k, c in by_key.items() if "down" in k and c.items), None)
    mid = next((c for k, c in by_key.items() if "mid" in k and c.items), None)
    up = next((c for k, c in by_key.items() if "up" in k and c.items), None)
    if down is not None and mid is not None and up is not None:
        links.append(
            DiagramLink(
                from_ref=(down.key, down.items[-1].id),
                to_ref=(mid.key, mid.items[0].id),
                label="bottleneck",
            )
        )
        links.append(
            DiagramLink(
                from_ref=(mid.key, mid.items[-1].id),
                to_ref=(up.key, up.items[0].id),
                label="upsample",
            )
        )
        links.append(
            DiagramLink(
                from_ref=(down.key, _first_group_or_first(down)),
                to_ref=(up.key, _first_group_or_first(up)),
                label="skips",
                skip=True,
            )
        )

    # Multi-branch -> fusion / head / merge sink (e.g. audio + vision -> fusion_head)
    last = cols[-1]
    if (
        not links
        and len(cols) >= 3
        and last.items
        and any(x in last.key.lower() for x in ("fusion", "head", "merge", "output", "joint"))
    ):
        for prev in cols[:-1]:
            if prev.items:
                links.append(
                    DiagramLink(
                        from_ref=(prev.key, prev.items[-1].id),
                        to_ref=(last.key, last.items[0].id),
                        label="flow",
                    )
                )

    # Vision -> Projector / Language / Encoder feature link (e.g. Florence-2)
    vis = next(
        (
            c
            for k, c in by_key.items()
            if any(x in k for x in ("vision", "image", "visual")) and c.items
        ),
        None,
    )
    if vis is not None and not any(lk.from_ref[0] == vis.key for lk in links):
        nxt = next(
            (
                c
                for c in cols
                if c.key != vis.key
                and c.items
                and any(x in c.key.lower() for x in ("project", "encoder", "language", "fusion"))
                and "audio" not in c.key.lower()
            ),
            None,
        )
        if nxt is not None:
            links.append(
                DiagramLink(
                    from_ref=(vis.key, vis.items[-1].id),
                    to_ref=(nxt.key, nxt.items[0].id),
                    label="features",
                )
            )
    return links


def synthesize_diagram_from_tensors(
    tensors: list[TensorInfo],
    tied_names: set[str],
) -> TemplateDiagram:
    """Generate a structural :class:`TemplateDiagram` directly from any model's tensor headers.

    Never relies on hardcoded architecture-pattern matching (REG-1.11): splits multi-branch
    hierarchies into columns, folds consecutive identical indexed blocks into ``×N`` groups,
    keeps heterogeneous stages distinct, and preserves exact ``unique_parameters`` totals.
    """
    if not tensors:
        return TemplateDiagram(cols=[])

    raw_entries = [
        _TensorEntry(
            parts=tuple(t.name.split(".")),
            info=t,
            eff_params=0 if t.name in tied_names else t.parameters,
            tied=t.name in tied_names,
        )
        for t in tensors
    ]
    entries = _strip_common_wrapper(raw_entries)
    col_specs = _partition_into_columns(entries)

    cols: list[DiagramColumn] = []
    used_col_keys: set[str] = set()
    for raw_key, col_entries in col_specs:
        ck = raw_key
        n = 2
        while ck in used_col_keys:
            ck = f"{raw_key}_{n}"
            n += 1
        used_col_keys.add(ck)
        items = _build_column_items(ck, col_entries)
        if items:
            cols.append(DiagramColumn(key=ck, title=_pretty_title(raw_key), items=items))

    links = _infer_column_links(cols)
    return TemplateDiagram(cols=cols, links=links)


# ---------------------------------------------------------------------------- Core inspection


def inspect_path(
    target: Path,
    *,
    source_kind: str,
    source_id: str,
    display_name: str,
    component: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> InspectReport:
    """Inspect a file (``.safetensors`` / ``.gguf``) or model directory without loading weights."""
    if target.is_file():
        return _inspect_single_file(
            target,
            source_kind=source_kind,
            source_id=source_id,
            display_name=display_name,
            extra_metadata=extra_metadata,
        )

    # Directory: check for multi-component diffusers model_index.json
    components: list[ComponentSummary] = []
    active_component: str | None = None
    work_dir = target
    index_path = target / "model_index.json"
    if index_path.is_file():
        idx_data, _ = read_json_config(index_path)
        for comp_name, comp_val in idx_data.items():
            if comp_name.startswith("_") or not isinstance(comp_val, list):
                continue
            comp_list = cast(list[Any], comp_val)
            if len(comp_list) < 2:
                continue
            comp_dir = target / comp_name
            if not comp_dir.is_dir():
                continue
            has_w = any(comp_dir.glob("*.safetensors"))
            components.append(
                ComponentSummary(name=comp_name, class_name=str(comp_list[1]), has_weights=has_w)
            )
        weight_comps = [c.name for c in components if c.has_weights]
        if component:
            if component not in {c.name for c in components}:
                raise NotFound(f"Component '{component}' not found in '{display_name}'.")
            active_component = component
        elif "unet" in weight_comps:
            active_component = "unet"
        elif weight_comps:
            active_component = weight_comps[0]
        if active_component:
            work_dir = target / active_component

    # Check for pickle-only directory
    safetensors_files = sorted(work_dir.glob("*.safetensors"))
    gguf_files = sorted(work_dir.glob("*.gguf"))
    if not safetensors_files and not gguf_files:
        pickles = [
            p for p in work_dir.iterdir() if p.is_file() and p.suffix.lower() in PICKLE_SUFFIXES
        ]
        if pickles:
            _check_not_pickle(pickles[0])
        raise MalformedHeader(
            f"No safetensors or GGUF weight files found in '{display_name}'.",
            suggested_action="Place .safetensors or .gguf files in the folder.",
        )

    if gguf_files and not safetensors_files:
        return _inspect_single_file(
            gguf_files[0],
            source_kind=source_kind,
            source_id=source_id,
            display_name=display_name,
            extra_metadata=extra_metadata,
        )

    return _inspect_safetensors_dir(
        work_dir,
        root_dir=target,
        shards=safetensors_files,
        source_kind=source_kind,
        source_id=source_id,
        display_name=display_name,
        components=components,
        active_component=active_component,
        extra_metadata=extra_metadata,
    )


def _finalize_report(
    *,
    source_kind: str,
    source_id: str,
    display_name: str,
    fmt: str,
    header_bytes_read: int,
    disk_bytes: int,
    file_count: int,
    shard_count: int,
    tensors: list[TensorInfo],
    config: dict[str, Any] | None,
    gguf_meta: dict[str, Any] | None,
    components: list[ComponentSummary],
    active_component: str | None,
    extra_metadata: dict[str, Any] | None,
) -> InspectReport:
    headers_total = sum(t.parameters for t in tensors)
    adjustments, tied_names = detect_tied_adjustments(tensors, config)
    unique_params = headers_total + sum(a.delta for a in adjustments)
    groups = group_tensors(tensors, tied_names)
    dtypes = sorted({t.dtype for t in tensors})

    if gguf_meta is not None:
        tid, mapped_params, mapping_rows, arch = _map_gguf_to_template(gguf_meta, tensors)
    elif config is not None:
        tid, mapped_params, mapping_rows, arch = _map_config_to_template(config, tensors)
    else:
        tid, mapped_params, mapping_rows, arch = None, {}, [], None

    tpl_params: int | None = None
    tpl_match: bool | None = None
    tpl_delta: int | None = None
    builder_ref: BuilderTemplateRef | None = None
    if tid is not None:
        from stratal.build.arch_templates import TEMPLATES

        built = build_template(tid, mapped_params)
        tpl_params = built.trainable_parameters
        tpl_delta = unique_params - tpl_params
        tpl_match = tpl_delta == 0
        shash = structure_hash_v2(built.spec) if built.spec is not None else None
        builder_ref = BuilderTemplateRef(
            template_id=tid,
            template_name=TEMPLATES[tid].name,
            params=built.config,
            total_parameters=built.trainable_parameters,
            structure_hash=shash,
        )

    # REG-1.11: always generate the diagram directly from the model's tensor headers & shapes
    diagram_dict: dict[str, Any] | None = synthesize_diagram_from_tensors(
        tensors, tied_names
    ).model_dump(mode="json")
    tree = build_module_tree(tensors, unique_params)
    meta_out = dict(extra_metadata or {})
    if gguf_meta:
        meta_out["gguf_keys"] = len(gguf_meta)
    if config is not None and "raw_config" not in meta_out:
        # Expose a bounded summary of config.json keys so models without a matching template
        # still show their complete architecture config on SCR-11 Inspect.
        safe_cfg: dict[str, Any] = {}
        for k, v in list(config.items())[:120]:
            if (
                v is None
                or isinstance(v, (str, int, float, bool))
                or (isinstance(v, list) and len(cast(list[Any], v)) <= 16)
                or (isinstance(v, dict) and len(cast(dict[str, Any], v)) <= 12)
            ):
                safe_cfg[str(k)] = v
        if safe_cfg:
            meta_out["raw_config"] = safe_cfg
    return InspectReport(
        source_kind=source_kind,
        source_id=source_id,
        display_name=display_name,
        format=fmt,
        header_bytes_read=header_bytes_read,
        disk_bytes=disk_bytes,
        file_count=file_count,
        shard_count=shard_count,
        tensor_count=len(tensors),
        dtypes=dtypes,
        architecture=arch,
        metadata=meta_out,
        components=components,
        active_component=active_component,
        headers_total=headers_total,
        adjustments=adjustments,
        unique_parameters=unique_params,
        template_parameters=tpl_params,
        template_match=tpl_match,
        template_delta=tpl_delta,
        config_mapping=mapping_rows,
        tensor_groups=groups,
        diagram=diagram_dict,
        module_tree=tree,
        builder_template=builder_ref,
    )


def _inspect_single_file(
    path: Path,
    *,
    source_kind: str,
    source_id: str,
    display_name: str,
    extra_metadata: dict[str, Any] | None,
) -> InspectReport:
    _check_not_pickle(path)
    disk_bytes = path.stat().st_size
    if path.suffix.lower() == ".gguf":
        gh = read_gguf_header(path)
        return _finalize_report(
            source_kind=source_kind,
            source_id=source_id,
            display_name=display_name,
            fmt=f"GGUF v{gh.version}",
            header_bytes_read=gh.header_bytes_read,
            disk_bytes=disk_bytes,
            file_count=1,
            shard_count=1,
            tensors=gh.tensors,
            config=None,
            gguf_meta=gh.metadata,
            components=[],
            active_component=None,
            extra_metadata=extra_metadata,
        )
    if path.suffix.lower() == ".safetensors":
        sh = read_safetensors_header(path)
        cfg: dict[str, Any] | None = None
        cfg_bytes = 0
        sibling_cfg = path.parent / "config.json"
        if sibling_cfg.is_file():
            cfg, cfg_bytes = read_json_config(sibling_cfg)
        return _finalize_report(
            source_kind=source_kind,
            source_id=source_id,
            display_name=display_name,
            fmt="safetensors",
            header_bytes_read=sh.header_bytes_read + cfg_bytes,
            disk_bytes=disk_bytes,
            file_count=1,
            shard_count=1,
            tensors=sh.tensors,
            config=cfg,
            gguf_meta=None,
            components=[],
            active_component=None,
            extra_metadata=extra_metadata,
        )
    raise MalformedHeader(
        f"Unsupported model file format '{path.suffix or path.name}'.",
        suggested_action="Provide a .safetensors or .gguf file.",
    )


def _inspect_safetensors_dir(
    work_dir: Path,
    *,
    root_dir: Path,
    shards: list[Path],
    source_kind: str,
    source_id: str,
    display_name: str,
    components: list[ComponentSummary],
    active_component: str | None,
    extra_metadata: dict[str, Any] | None,
) -> InspectReport:
    header_bytes = 0
    seen: dict[str, TensorInfo] = {}
    tensors: list[TensorInfo] = []
    for shard in shards:
        sh = read_safetensors_header(shard)
        header_bytes += sh.header_bytes_read
        for t in sh.tensors:
            prev = seen.get(t.name)
            if prev is not None:
                if prev.shape != t.shape:
                    raise MalformedHeader(
                        f"Conflicting shapes for tensor '{t.name}' across shards."
                    )
                continue
            seen[t.name] = t
            tensors.append(t)

    cfg: dict[str, Any] | None = None
    cfg_path = work_dir / "config.json"
    if cfg_path.is_file():
        cfg, cfg_b = read_json_config(cfg_path)
        header_bytes += cfg_b

    all_files = [p for p in root_dir.rglob("*") if p.is_file()]
    disk_bytes = sum(p.stat().st_size for p in all_files)
    return _finalize_report(
        source_kind=source_kind,
        source_id=source_id,
        display_name=display_name,
        fmt="safetensors",
        header_bytes_read=header_bytes,
        disk_bytes=disk_bytes,
        file_count=len(all_files),
        shard_count=len(shards),
        tensors=tensors,
        config=cfg,
        gguf_meta=None,
        components=components,
        active_component=active_component,
        extra_metadata=extra_metadata,
    )


# ------------------------------------------------------------------ High-level entry points


def inspect_pretrained_model(
    data_dir: Path,
    name: str,
    *,
    component: str | None = None,
) -> InspectReport:
    """Inspect a pulled allow-list model under ``models_dir(data_dir)`` (REG-1.9)."""
    from stratal.core.errors import ModelNotPulled
    from stratal.pretrained.catalog import STAMP, all_models, local_path
    from stratal.pretrained.status import models_dir

    model: PretrainedModel | None = all_models(models_dir(data_dir)).get(name)
    if model is None:
        raise NotFound(f"Unknown pretrained model '{name}'.")
    folder = local_path(models_dir(data_dir), name)
    if not (folder / STAMP).is_file():
        raise ModelNotPulled(
            f"Model '{name}' has not been pulled yet.",
            suggested_action=(
                f"Run: docker compose run --rm dev python -m stratal.cli models pull {name}"
            ),
        )
    extra = {
        "repo_id": model.repo_id,
        "revision": model.revision[:7],
        "licence": model.licence,
        "role": model.role,
    }
    return inspect_path(
        folder,
        source_kind="pretrained",
        source_id=name,
        display_name=model.display,
        component=component,
        extra_metadata=extra,
    )


def list_inspect_files(inspect_dir: Path) -> list[InspectFileEntry]:
    """List top-level files and folders in ``.\\inspect\\`` with safety pre-checks (Frame E3)."""
    if not inspect_dir.is_dir():
        return []
    root_res = inspect_dir.resolve()
    entries: list[InspectFileEntry] = []
    for child in sorted(inspect_dir.iterdir(), key=lambda p: p.name.lower()):
        if child.name.startswith("."):
            continue
        rel = child.name
        try:
            resolved = child.resolve(strict=False)
            if not resolved.is_relative_to(root_res):
                entries.append(
                    InspectFileEntry(
                        name=child.name,
                        rel_path=rel,
                        kind="file" if child.is_file() else "directory",
                        format="unknown",
                        size_bytes=0,
                        status="refused",
                        summary="symlink points outside the inspect folder",
                        refusal_code="path_outside_root",
                        refusal_reason="Symlinks escaping the inspect folder are refused.",
                    )
                )
                continue
        except OSError:
            continue

        if child.is_file():
            size = child.stat().st_size
            suffix = child.suffix.lower()
            if suffix in PICKLE_SUFFIXES:
                entries.append(
                    InspectFileEntry(
                        name=child.name,
                        rel_path=rel,
                        kind="file",
                        format="pickle",
                        size_bytes=size,
                        status="refused",
                        summary="nothing read: a pickle can run code when opened",
                        refusal_code="pickle_refused",
                        refusal_reason="Ask for its safetensors copy.",
                    )
                )
                continue
            if suffix not in {".safetensors", ".gguf"}:
                continue
            try:
                rep = _inspect_single_file(
                    child,
                    source_kind="inspect_file",
                    source_id=rel,
                    display_name=child.name,
                    extra_metadata=None,
                )
                summary = (
                    f"{rep.tensor_count:,} tensors · maps to {rep.builder_template.template_name}"
                    if rep.builder_template
                    else f"{rep.tensor_count:,} tensors · {rep.unique_parameters:,} parameters"
                )
                entries.append(
                    InspectFileEntry(
                        name=child.name,
                        rel_path=rel,
                        kind="file",
                        format=rep.format,
                        size_bytes=size,
                        status="ready",
                        summary=summary,
                    )
                )
            except (PickleRefused, HeaderTooLarge, MalformedHeader, PathOutsideRoot) as exc:
                entries.append(
                    InspectFileEntry(
                        name=child.name,
                        rel_path=rel,
                        kind="file",
                        format="safetensors" if suffix == ".safetensors" else "gguf",
                        size_bytes=size,
                        status="refused",
                        summary=exc.detail,
                        refusal_code=exc.code,
                        refusal_reason=exc.suggested_action or exc.detail,
                    )
                )
        elif child.is_dir():
            all_f = [p for p in child.rglob("*") if p.is_file()]
            size = sum(p.stat().st_size for p in all_f)
            try:
                rep = inspect_path(
                    child,
                    source_kind="inspect_file",
                    source_id=rel,
                    display_name=child.name,
                )
                summary = (
                    f"{rep.tensor_count:,} tensors · maps to {rep.builder_template.template_name}"
                    if rep.builder_template
                    else f"{rep.tensor_count:,} tensors · {rep.unique_parameters:,} parameters"
                )
                entries.append(
                    InspectFileEntry(
                        name=child.name,
                        rel_path=rel,
                        kind="directory",
                        format=rep.format,
                        size_bytes=size,
                        status="ready",
                        summary=summary,
                    )
                )
            except (PickleRefused, HeaderTooLarge, MalformedHeader, PathOutsideRoot) as exc:
                entries.append(
                    InspectFileEntry(
                        name=child.name,
                        rel_path=rel,
                        kind="directory",
                        format="pickle" if isinstance(exc, PickleRefused) else "unknown",
                        size_bytes=size,
                        status="refused",
                        summary=exc.detail,
                        refusal_code=exc.code,
                        refusal_reason=exc.suggested_action or exc.detail,
                    )
                )
    return entries


finalize_report = _finalize_report

__all__ = [
    "MAX_CONFIG_BYTES",
    "MAX_HEADER_BYTES",
    "PICKLE_MAGIC_PREFIXES",
    "BuilderTemplateRef",
    "ComponentSummary",
    "ConfigMappingRow",
    "GGUFHeader",
    "InspectFileEntry",
    "InspectReport",
    "ModuleTreeNode",
    "ParamAdjustment",
    "SafetensorsHeader",
    "TensorGroup",
    "TensorInfo",
    "build_module_tree",
    "detect_tied_adjustments",
    "finalize_report",
    "group_tensors",
    "inspect_path",
    "inspect_pretrained_model",
    "list_inspect_files",
    "parse_safetensors_header_bytes",
    "read_gguf_header",
    "read_gguf_header_stream",
    "read_json_config",
    "read_safetensors_header",
    "resolve_contained",
]
